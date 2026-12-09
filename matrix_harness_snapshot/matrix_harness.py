"""Reference-free delivery for one Matrix arm, with evidence provenance."""

import re

from ._json import canon, need, parse, sha

from .evaluate import TERMINAL, citation_matches, filter_inventory, identity, native_inventory, property_id, repair_document


def field_token_cited(item, blocks):
    """Prefer a literal citation with the complete, case-sensitive field token."""
    pattern = re.compile(r"(?<!\w)" + re.escape(item["field"]) + r"(?!\w)")
    return citation_matches(item, blocks) and any(pattern.search(row["quote"]) for row in item["evidence"])


def take_evidence(existing_mentions_field, challenger_mentions_field, prefer_literal_field):
    return existing_mentions_field is None or (prefer_literal_field and challenger_mentions_field and not existing_mentions_field)


def observations(member, validator, blocks, *, repair_field_citation=None):
    status = member["status"]
    need(status in TERMINAL, "Use a terminal member result")
    output = member["native_output"]
    if status != "ok":
        need(output is None, "A failed request has no eligible native output")
        return {"raw_failure": status, "filtered_failure": status}, (), ()
    inventory, failure, *_ = native_inventory(output, validator, member["stop_ids"], member["max_new_tokens"])
    output_pin = sha(canon(output))
    original = output_pin, "native", inventory, {i: range(len(item.get("property_claims", ())))
                                                for i, item in enumerate(inventory)}
    repaired = repair_document(output, failure, blocks, validator)
    filtered_failure = failure
    filtered_pin = output_pin
    version = "native"
    if repaired is not None:
        inventory = repaired["inventory"]
        filtered_pin = sha(canon(repaired))
        filtered_failure = None
        version = "literal_merge"
    citation_derivative = None
    if failure is None and repair_field_citation is not None:
        amended = [repair_field_citation(item) or item for item in inventory]
        if amended != inventory:
            document = parse(output["generated_text_without_only_final_stop"])
            citation_derivative = {**document, "inventory": amended}
            need(validator.is_valid(citation_derivative) and all(
                identity(before) == identity(after)
                and before.get("property_claims") == after.get("property_claims")
                and (before == after or citation_matches(after, blocks))
                for before, after in zip(inventory, amended, strict=True)),
                "Field citation repairs must keep field identities and properties and cite literal source")
            inventory = amended
            filtered_pin = sha(canon(citation_derivative))
            version = "citation_repair"
    kept, removed = filter_inventory(inventory, blocks)
    filtered = filtered_pin, version, inventory, kept
    diagnostics = {"raw_failure": failure, "filtered_failure": filtered_failure, "filtered_removed": removed,
                   "native_output_sha256": output_pin, "literal_merge": repaired}
    if citation_derivative is not None:
        diagnostics["citation_repair"] = citation_derivative
    return diagnostics, original, filtered


def merge_members(members, validator, blocks, *, prefer_literal_field):
    """Preserve evidence from any eligible member and choose deterministic duplicates."""
    fields, properties = {}, {}
    for name, (pin, version, items, selected) in members.items():
        for index, prop_indices in selected.items():
            item = items[index]
            key = identity(item)
            origin = {"member": name, "document_sha256": pin, "version": version, "field_index": index}
            mentions = field_token_cited(item, blocks)
            row = fields.setdefault(key, {"selected": None, "options": []})
            prior = row["selected"]
            if take_evidence(prior[2] if prior else None, mentions, prefer_literal_field):
                row["selected"] = item, origin, mentions
            row["options"].append(origin)
            claims = properties.setdefault(key, {})
            for prop_index in sorted(prop_indices):
                prop = item["property_claims"][prop_index]
                try:
                    prop_key = property_id(key, prop)
                except ValueError:
                    prop_key = (prop["path"], prop["value_json"])
                claims.setdefault(prop_key, (prop, {**origin, "property_index": prop_index}))
    inventory, provenance = [], []
    for key, row in fields.items():
        item, field_origin, _ = row["selected"]
        claims = list(properties[key].values())
        merged = {name: value for name, value in item.items() if name != "property_claims"}
        if claims:
            merged["property_claims"] = [prop for prop, _ in claims]
        inventory.append(merged)
        provenance.append({"field": field_origin, "field_options": row["options"], "properties": [origin for _, origin in claims]})
    document = {"inventory": inventory, "findings": []} if members else None
    need(document is None or validator.is_valid(document), "Combined inventory failed the production schema")
    return {"document": document, "eligible_members": list(members), "provenance": provenance}


def deliver(members, validator, blocks, *, prefer_literal_field, repair_field_citation=None):
    """Run both stages without references, retaining each member's format outcome."""
    need(type(prefer_literal_field) is bool and members, "Require a nonempty, ordered arm and explicit evidence policy")
    raw, filtered, diagnostics = {}, {}, {}
    for member in members:
        name = member["name"]
        need(isinstance(name, str) and name and name not in diagnostics, "Each member needs a unique identity")
        diagnostics[name], original, prepared = observations(member, validator, blocks,
                                                               repair_field_citation=repair_field_citation)
        if diagnostics[name]["raw_failure"] is None:
            raw[name] = original
        if diagnostics[name]["filtered_failure"] is None:
            filtered[name] = prepared
    return {"members": diagnostics,
            "raw": merge_members(raw, validator, blocks, prefer_literal_field=prefer_literal_field),
            "filtered": merge_members(filtered, validator, blocks, prefer_literal_field=prefer_literal_field)}

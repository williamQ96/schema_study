"""Output validation and evidence filtering for the Matrix harness."""

from copy import deepcopy

from ._json import canon, need, parse, sha

TERMINAL = {"ok", "timeout", "failed", "unknown"}


def identity(item):
    return item["table"], item["field"]

def property_id(field, claim):
    return *field, claim["path"], canon(parse(claim["value_json"])).decode()

def citation_matches(item, blocks):
    return bool(item["evidence"]) and all(
        quote["block_id"] in blocks and bool(quote["quote"]) and quote["quote"] in blocks[quote["block_id"]]
        for quote in item["evidence"]
    )

def option_spans(body, block_id, lines):
    """Keep the first of three consecutive quotes and join the remaining two."""
    need(len(lines) == 3 and all(text and "\n" not in text for text in lines) and
         body.count("\n".join(lines)) == 1, "The three consecutive unique option lines must exist verbatim")
    return [{"block_id": block_id, "quote": lines[0]}, {"block_id": block_id, "quote": "\n".join(lines[1:])}]

def merge_literal_enum_quotes(document, blocks, validator):
    """Join adjacent spans already emitted for a complete three-value enum."""
    errors = list(validator.iter_errors(document))
    if len(errors) != 1 or errors[0].validator != "maxItems" or errors[0].validator_value != 2:
        return None
    path = list(errors[0].absolute_path)
    if len(path) != 5 or (path[0], path[2], path[4]) != ("inventory", "property_claims", "evidence"):
        return None
    changed = deepcopy(document)
    claim = changed["inventory"][path[1]]["property_claims"][path[3]]
    if claim.get("path") != "value.enum":
        return None
    try:
        values = parse(claim["value_json"])
        quotes = claim["evidence"]
        source_ids = {row["block_id"] for row in quotes}
        lines = [row["quote"] for row in quotes]
        if (not isinstance(values, list) or len(values) != len(lines) or len(lines) != 3 or
                not all(isinstance(value, str) and value for value in values) or len(set(values)) != 3 or
                len(source_ids) != 1 or not source_ids <= blocks.keys() or
                any(line.strip() != f"-- {value}" for line, value in zip(lines, values, strict=True))):
            return None
        block_id, = source_ids
        claim["evidence"] = option_spans(blocks[block_id], block_id, lines)
    except (KeyError, TypeError, ValueError):
        return None
    if not validator.is_valid(changed) or not citation_matches(claim, blocks):
        return None
    return changed

def filter_inventory(inventory, blocks):
    """Return original claim indices and reasons, without adding any claim."""
    kept, removed = {}, []
    for index, item in enumerate(inventory):
        if not citation_matches(item, blocks):
            removed.append({"field_index": index, "reason": "field_citation_missing_or_not_exact"})
            continue
        kept[index] = set()
        for prop_index, prop in enumerate(item.get("property_claims", [])):
            if citation_matches(prop, blocks):
                kept[index].add(prop_index)
            else:
                removed.append({"field_index": index, "property_index": prop_index,
                                "reason": "property_citation_missing_or_not_exact"})
    return kept, removed

def native_inventory(output, validator, stop_ids, max_new_tokens):
    """Apply the same raw production checks in an evaluator or a timed request."""
    ids = output["output_ids"]
    need(0 < len(ids) <= max_new_tokens and all(type(x) is int and x >= 0 for x in ids), "Invalid native output IDs")
    ended = ids[-1] in stop_ids
    truncated = output["budget_truncated"]
    need(truncated is (not ended and len(ids) == max_new_tokens) and output["native_end"] is ended and
         not any(token in stop_ids for token in ids[:-1]), "Inconsistent stop evidence")
    try:
        value = parse(output["generated_text_without_only_final_stop"])
        json_valid = True
    except ValueError:
        value, json_valid = None, False
    schema_valid = json_valid and validator.is_valid(value)
    inventory = []
    failure = None
    if truncated:
        failure = "truncated"
    elif not ended:
        failure = "no_native_end"
    elif not json_valid:
        failure = "invalid_json"
    elif not schema_valid:
        failure = "invalid_schema"
    elif len({identity(item) for item in value["inventory"]}) != len(value["inventory"]):
        failure = "duplicate_inventory"
    else:
        inventory = value["inventory"]
    return inventory, failure, ended, truncated, json_valid, schema_valid

def repair_document(output, failure, blocks, validator):
    """Apply the literal enum repair only to a completed schema failure."""
    if failure != "invalid_schema":
        return None
    derivative = merge_literal_enum_quotes(parse(output["generated_text_without_only_final_stop"]), blocks, validator)
    if derivative is not None:
        proposed = derivative["inventory"]
        if len({identity(item) for item in proposed}) == len(proposed):
            return derivative
    return None

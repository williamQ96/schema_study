"""Supplement a delivered field only when its own citation declares a type."""

import re

from ._json import canon, need, parse

from .matrix_table_citations import SOURCE_ROLES


KNOWN_TYPES = {"integer", "decimal", "number", "text", "string", "float", "calendar_date"}


def declared_type(field, quote):
    """Recognize the two publisher declaration shapes verified in development."""
    match = re.fullmatch(re.escape(field) + r":\s*([A-Za-z_]+)", quote)
    if match:
        value = match[1].casefold()
        return value if value in KNOWN_TYPES else None
    if not quote.startswith("{"):
        return None
    try:
        entry = parse(quote)
    except ValueError:
        return None
    if not isinstance(entry, dict) or set(entry) != {"fieldName", "dataTypeName"} or entry["fieldName"] != field:
        return None
    value = entry["dataTypeName"]
    return value if isinstance(value, str) and value in KNOWN_TYPES else None


def supplement(document, blocks, validator):
    """Keep all delivered identities and add only individually cited datatype claims."""
    if document is None:
        return None, []
    by_id = {block["block_id"]: block for block in blocks}
    need(len(by_id) == len(blocks), "Reject ambiguous source blocks")
    updates, inventory = [], []
    for field in document["inventory"]:
        props = field.get("property_claims", [])
        eligible = field["table"] is None and all(claim["path"] != "value.datatype" for claim in props)
        matches = []
        for evidence in field["evidence"] if eligible else ():
            block = by_id.get(evidence["block_id"])
            quote = evidence["quote"]
            if block is not None and block["source_role"] in SOURCE_ROLES and block["text"].splitlines().count(quote) == 1:
                value = declared_type(field["field"], quote)
                if value is not None:
                    matches.append((value, evidence))
        if len(matches) == 1:
            value, evidence = matches[0]
            claim = {"path": "value.datatype", "value_json": canon(value).decode("ascii"), "evidence": [evidence]}
            updates.append({"table": field["table"], "field": field["field"], **claim})
            field = {**field, "property_claims": [*props, claim]}
        inventory.append(field)
    result = {**document, "inventory": inventory}
    need(validator.is_valid(result), "A literal datatype supplement must preserve the production response schema")
    return result, updates

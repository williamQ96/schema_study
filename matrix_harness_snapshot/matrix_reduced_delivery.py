"""Shared source-only citation helpers for the Matrix member comparison."""

import re

from ._json import need, parse

from .matrix_table_citations import NAME, SOURCE_ROLES


HEADER_ORIGIN = "source_header_preserved_in_sample"


def expand_header_citation(item, blocks):
    """Use a source object's exact provenance only for the identity already extracted."""
    if item["table"] is not None or not re.fullmatch(NAME, item["field"]) or len(item["evidence"]) != 1:
        return None
    citation = item["evidence"][0]
    block = blocks.get(citation["block_id"])
    if block is None or block["source_role"] not in SOURCE_ROLES or citation["quote"] != item["field"]:
        return None
    text = block["text"].strip()
    if len(text) > 160 or not text.startswith("{") or citation["quote"] not in text:
        return None
    try:
        origin = parse(text)
    except ValueError:
        return None
    if origin != {"column_name": item["field"], "name_origin": HEADER_ORIGIN} or item.get("property_claims"):
        return None
    return {**item, "evidence": [{**citation, "quote": text}]}


def expand_header_evidence(filtered, blocks, validator):
    doc = filtered["document"]
    changes = []
    if doc is None:
        return changes
    for index, item in enumerate(doc["inventory"]):
        origin = filtered["provenance"][index]
        if origin["field"]["version"] != "native":
            continue
        derivative = expand_header_citation(item, blocks)
        if derivative is not None:
            doc["inventory"][index] = derivative
            changes.append({"field_index": index, "origin": origin, "before": item, "after": derivative})
    need(validator.is_valid(doc), "Header evidence must preserve the production schema")
    return changes

"""Source-only gating and literal evidence expansion for explicit table declarations."""

import re


NAME = r"[A-Za-z_][A-Za-z_0-9]*"
DECLARATION = re.compile(rf"(?<!\w)table\s*=\s*(?P<table>{NAME})\s*;\s*columns\s*=\s*"
                         rf"\[(?P<columns>{NAME}(?:\s*;\s*{NAME})*)\]")
SOURCE_ROLES = {"original_dataset_observation", "original_dataset_observation_or_publisher_context"}


def declarations(block):
    if block["source_role"] in SOURCE_ROLES:
        for match in DECLARATION.finditer(block["text"]):
            yield match["table"], [col.strip() for col in match["columns"].split(";")], match[0]


def route_specialist(blocks):
    """Require exactly one unambiguous declaration before any member executes."""
    found = [entry for block in blocks for entry in declarations(block)]
    if len(found) != 1:
        return False
    _, columns, span = found[0]
    return len(span) <= 160 and len(columns) == len(set(columns))


def expand_citation(item, blocks):
    """Extend a bare column citation to the unique literal table declaration."""
    table, field = item["table"], item["field"]
    evidence = item["evidence"]
    if table is None or len(evidence) != 1 or evidence[0]["quote"] != field:
        return None
    citation = evidence[0]
    block = blocks.get(citation["block_id"])
    if block is None:
        return None
    occurrences = [(name, span) for name, columns, span in declarations(block) if field in columns]
    if len(occurrences) != 1 or occurrences[0][0] != table or len(occurrences[0][1]) > 160:
        return None
    return {**item, "evidence": [{**citation, "quote": occurrences[0][1]}]}

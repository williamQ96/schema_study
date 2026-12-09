"""Keep the literal record and its scope in the evidence for unnamed JSON keys."""

import re

from .matrix_literal_citations import OBJECT, UNNAMED_OBJECT, repair_field_citation


SENTENCE_END = re.compile(r"[.!?]\s+|\n")


def repair_contextual_citation(item, blocks, rules):
    """After confirming the key and number, cite the record and its no-table declaration."""
    derivative = repair_field_citation(item, blocks, rules)
    if derivative is None or item["table"] is not None:
        return derivative

    citation = derivative["evidence"][0]
    text = blocks[citation["block_id"]]["text"]
    obj = OBJECT.search(text)
    scope = UNNAMED_OBJECT.match(text, obj.end())
    prefix = text[:obj.start()]
    prior_end = max((match.end() for match in SENTENCE_END.finditer(prefix)), default=0)
    first = text[prior_end:obj.end() + 1].strip()
    second = scope[0][1:].strip()
    if not first or not second or len(first) > 160 or len(second) > 160:
        return None
    return {**derivative, "evidence": [{**citation, "quote": span} for span in (first, second)]}

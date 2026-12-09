"""Apply the Matrix citation policy to ordered model responses."""

from functools import partial

from ._json import need
from .matrix_harness import deliver
from .matrix_json_context import repair_contextual_citation
from .matrix_literal_citations import JSON_KEY, SENTENCE_CASE
from .matrix_reduced_delivery import expand_header_evidence
from .matrix_table_citations import expand_citation


def deliver_matrix(members, blocks, validator):
    """Apply the same cite/merge rules to each arm, with model-native stop IDs."""
    by_id = {block["block_id"]: block for block in blocks}
    need(len(by_id) == len(blocks), "A source block must have a unique identity")
    repair = partial(repair_contextual_citation, blocks=by_id, rules=(SENTENCE_CASE, JSON_KEY))
    result = deliver(members, validator, {key: v["text"] for key, v in by_id.items()},
                     prefer_literal_field=True, repair_field_citation=repair)
    filtered = result["filtered"]
    doc = filtered["document"]
    changes = []
    if doc is not None:
        for index, item in enumerate(doc["inventory"]):
            expanded = expand_citation(item, by_id)
            if expanded is not None:
                doc["inventory"][index] = expanded
                changes.append({"field_index": index, "before": item["evidence"], "after": expanded["evidence"]})
        need(validator.is_valid(doc), "Expanded table evidence must preserve the production schema")
    filtered["table_citation_expansions"] = changes
    filtered["header_citation_expansions"] = expand_header_evidence(filtered, by_id, validator)
    return result

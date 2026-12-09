# Matrix harness source snapshot

This snapshot exports the model-independent delivery rules from the current Matrix research workspace. It takes an ordered list of captured model responses and validates, repairs, filters and merges their schema claims while retaining evidence provenance. It also exposes the source-only specialist routing predicate and a separate, optional datatype supplement.

- `route_specialist(blocks)`: tell the caller whether the source has a qualifying explicit table declaration.
- `deliver_matrix(members, blocks, validator)`: return raw and evidence-filtered deliveries and per-member diagnostics.
- `supplement(filtered_document, blocks, validator)`: add an explicit datatype only when the same field's own source evidence supports it.

## Use

From the repository root, use Python 3.10+ and install `python -m pip install -r matrix_harness_snapshot/requirements.txt`. Pass a `jsonschema.Draft202012Validator` constructed from `matrix_harness_snapshot/output.schema.json`. Example with an invented source and a captured-response fixture:

~~~python
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from matrix_harness_snapshot import deliver_matrix, supplement

validator = Draft202012Validator(
    json.loads(Path("matrix_harness_snapshot/output.schema.json").read_text(encoding="utf-8"))
)
blocks = [{"block_id": "example", "source_role": "original_dataset_observation",
           "text": "station_id: integer"}]
payload = {"inventory": [{"table": None, "field": "station_id",
                          "evidence": [{"block_id": "example", "quote": "station_id: integer"}]}],
           "findings": []}
member = {
    "name": "example-model", "status": "ok", "stop_ids": [2], "max_new_tokens": 16,
    "native_output": {"output_ids": [10, 2], "native_end": True, "budget_truncated": False,
                      "generated_text_without_only_final_stop": json.dumps(payload)},
}
delivery = deliver_matrix([member], blocks, validator)
enriched, changes = supplement(delivery["filtered"]["document"], blocks, validator)
print(enriched)
~~~

Scope: the core delivery code and output schema, not a full Mercury deployment. The packaging relocates imports and isolates the shared JSON validation helpers and delivery entry from the research ledger, comparison runner and worker. No model is invoked and no GPU setup, model checkpoints, experimental inputs or results are included.

"""Deterministic JSON helpers used by the Matrix harness."""

import hashlib
import json


class Denied(ValueError):
    pass

def need(ok, why):
    if not ok:
        raise Denied(why)

def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def parse(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            need(key not in value, "Duplicate key")
            value[key] = item
        return value
    def invalid(_):
        raise Denied("Nonfinite JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)

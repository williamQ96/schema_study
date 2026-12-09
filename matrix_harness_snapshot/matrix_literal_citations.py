"""Restore a literal field quote from its original block in two narrow cases."""

import re

from .matrix_table_citations import NAME, SOURCE_ROLES


SENTENCE_CASE = "sentence_case"
JSON_KEY = "json_key"

NUMBER = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
WHITESPACE = r"[ \t\r\n]*"
MEMBER = re.compile(rf'"(?P<key>{NAME})"(?P<separator>{WHITESPACE}:{WHITESPACE})(?P<number>{NUMBER})')
MEMBER_TEXT = rf'"{NAME}"{WHITESPACE}:{WHITESPACE}{NUMBER}'
OBJECT = re.compile(rf"\{{{WHITESPACE}{MEMBER_TEXT}(?:{WHITESPACE},{WHITESPACE}{MEMBER_TEXT})*{WHITESPACE}\}}")
UNNAMED_OBJECT = re.compile(
    r"\.\s+(?:The (?:data )?record schema consists (?:solely|only) of (?:those|these) "
    r"(?:[A-Za-z0-9]+ )?keys\.\s+)?There is no named table\.(?=\s|$)"
)
SENTENCE_PREFIX = re.compile(r"(?:\A|[.!?]\s|\n)[ \t\r\n]*\Z")


def identifier_in_quote(name, quote):
    return re.fullmatch(NAME, name) and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", quote)


def restore_sentence_case(item, quote, text):
    table, field = item["table"], item["field"]
    if (table is None or table == field or not "a" <= quote[0] <= "z"
            or not identifier_in_quote(table, quote) or not identifier_in_quote(field, quote)):
        return None
    restored = quote[0].upper() + quote[1:]
    start = text.find(restored)
    if start >= 0 and text.find(restored, start + 1) == -1 and SENTENCE_PREFIX.search(text[:start]):
        return restored
    return None


def restore_numeric_key(item, quote, text):
    if item["table"] is not None or text.count("{") != 1 or text.count("}") != 1:
        return None
    obj = OBJECT.search(text)
    if obj is None or UNNAMED_OBJECT.match(text, obj.end()) is None:
        return None
    if any(character in text[:obj.start()] for character in "\"'‘’“”\x60"):
        return None
    members = list(MEMBER.finditer(obj[0]))
    if len(members) != len({match["key"] for match in members}):
        return None
    for member in members:
        if member["key"] == item["field"] and quote == member["key"] + member["separator"] + member["number"]:
            return member[0]
    return None


def repair_field_citation(item, blocks, rules):
    """Return the field with one same-block citation repaired, or leave it alone."""
    if item.get("property_claims") or len(item["evidence"]) != 1:
        return None
    citation = item["evidence"][0]
    block = blocks.get(citation["block_id"])
    if block is None or block["source_role"] not in SOURCE_ROLES:
        return None
    quote, text = citation["quote"], block["text"]
    if not quote or quote in text:
        return None
    if item["table"] is None and JSON_KEY in rules:
        restored = restore_numeric_key(item, quote, text)
    elif item["table"] is not None and SENTENCE_CASE in rules:
        restored = restore_sentence_case(item, quote, text)
    else:
        return None
    if restored is None or len(restored) > 160:
        return None
    return {**item, "evidence": [{**citation, "quote": restored}]}

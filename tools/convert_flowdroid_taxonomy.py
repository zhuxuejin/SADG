"""Strictly convert FlowDroid text source/sink methods to Dalvik signatures.

Source, sink and both classifications are merged into seed APIs;
permission suffixes are metadata, not part of the method signature. Unknown
active syntax is an error so an upstream format change cannot silently drop APIs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


PRIMITIVES = {
    "boolean": "Z", "byte": "B", "short": "S", "char": "C", "int": "I",
    "long": "J", "float": "F", "double": "D", "void": "V",
}
IDENTIFIER = r"(?:[^\W\d]|[$_])[\w$]*"
CLASS = re.compile(rf"{IDENTIFIER}(?:\.{IDENTIFIER})*", re.UNICODE)
METHOD = re.compile(
    r"<(?P<owner>[^:<>]+):\s*(?P<result>[^\s]+)\s+"
    r"(?P<name><init>|<clinit>|[^\s<>()]+)\((?P<params>[^()]*)\)>"
    r"\s*(?P<permissions>.*?)\s*->\s*(?P<kind>_SOURCE_|_SINK_|_BOTH_)"
)


def type_descriptor(java_type: str, *, allow_void: bool = False) -> str:
    """Convert a Java/Soot type, retaining array depth and inner-class names."""
    value = java_type.strip()
    dimensions = 0
    while value.endswith("[]"):
        dimensions += 1
        value = value[:-2]
    if value == "void" and (dimensions or not allow_void):
        raise ValueError("void is only valid as a non-array return type")
    if value in PRIMITIVES:
        result = PRIMITIVES[value]
    elif CLASS.fullmatch(value):
        result = "L" + value.replace(".", "/") + ";"
    else:
        raise ValueError(f"unsupported Java type {java_type!r}")
    return "[" * dimensions + result


def parse_line(line: str) -> tuple[str, str, list[str]] | None:
    """Return (signature, classification, permissions), or None for comments."""
    line = line.strip()
    if not line or line.startswith(("%", "#", "//")):
        return None
    match = METHOD.fullmatch(line)
    if not match:
        raise ValueError("unsupported active source/sink definition")
    owner, name = match["owner"].strip(), match["name"]
    if not CLASS.fullmatch(owner) or owner in PRIMITIVES:
        raise ValueError(f"invalid declaring class {owner!r}")
    if name not in ("<init>", "<clinit>") and not re.fullmatch(IDENTIFIER, name):
        raise ValueError(f"invalid method name {name!r}")
    params = match["params"].strip()
    args = [] if not params else [item.strip() for item in params.split(",")]
    result = type_descriptor(match["result"], allow_void=True)
    if name in ("<init>", "<clinit>") and result != "V":
        raise ValueError("constructors and class initializers must return void")
    if name == "<clinit>" and args:
        raise ValueError("class initializers cannot have arguments")
    permissions = match["permissions"].split()
    if any(not CLASS.fullmatch(item) or "." not in item for item in permissions):
        raise ValueError("unsupported permission suffix")
    signature = (
        "L" + owner.replace(".", "/") + ";->" + name + "("
        + "".join(type_descriptor(item) for item in args) + ")" + result
    )
    return signature, match["kind"], permissions


def convert_text(text: str) -> tuple[list[str], dict]:
    signatures: set[str] = set()
    kinds: Counter = Counter()
    records = []
    ignored = 0
    for number, line in enumerate(text.splitlines(), 1):
        try:
            parsed = parse_line(line)
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}: {line.strip()}") from exc
        if parsed is None:
            ignored += 1
            continue
        signature, kind, permissions = parsed
        signatures.add(signature)
        kinds[kind] += 1
        records.append({"line": number, "signature": signature,
                        "classification": kind, "permissions": permissions})
    if not signatures:
        raise ValueError("no active source/sink methods found")
    return sorted(signatures), {
        "unique_signature_count": len(signatures),
        "active_definition_count": len(records),
        "duplicate_signature_count": len(records) - len(signatures),
        "classification_counts": dict(sorted(kinds.items())),
        "blank_or_comment_line_count": ignored,
        "definitions": records,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full lowercase Git commit SHA")
    raw = args.source.read_bytes()
    signatures, report = convert_text(raw.decode("utf-8-sig"))
    output = ("\n".join(signatures) + "\n").encode("utf-8")
    report.update({
        "source_file": args.source.name,
        "source_url": args.source_url,
        "source_commit": args.commit,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "output_file": args.output.name,
        "output_sha256": hashlib.sha256(output).hexdigest(),
        "conversion": "All active SOURCE/SINK/BOTH methods; Java types to Dalvik "
                      "descriptors; permissions retained only in report; comments "
                      "excluded; exact-signature deduplication; sorted UTF-8 LF output.",
        "purpose": "source_sink_signature_conversion",
        "limitation": "Public FlowDroid source/sink definitions provide a candidate "
                      "seed API set, not an exhaustive Android malware sensitive-API list.",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    report_path = args.report or args.output.with_suffix(".provenance.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "unique_signature_count", "active_definition_count", "source_sha256",
        "output_sha256")}, indent=2))


if __name__ == "__main__":
    main()

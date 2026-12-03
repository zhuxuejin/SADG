"""Deterministic typed Smali features.

Every instruction is a *set/list of feature IDs*, averaged by the neural model.
There is no vocabulary fitted on validation or test data. ID 0 is padding.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping

TOKENIZER_VERSION = "sadg-typed-smali-v2"
_REGISTER = re.compile(r"\b[vp]\d+\b")
_REGISTER_RANGE = re.compile(r"\{\s*([vp])(\d+)\s*\.\.\s*([vp])(\d+)\s*\}")
_REFERENCE = re.compile(r"(\[*L[^;\s]+;|\[+[ZBSCIJFD])->([^\s,]+)")
_DESCRIPTOR = re.compile(r"\[*L[^;\s]+;|\[*[ZBSCIJFDV]")
_TYPE = re.compile(r"(?<![\w/$])(?:\[*L[^;\s,]+;|\[*[ZBSCIJFDV])(?![\w/$])")
_LABEL = re.compile(r":[^\s,{}]+")
_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
_INTEGER = re.compile(r"(?<![\w/])[-+]?(?:0[xX][0-9a-fA-F]+|\d+)(?:[tTsSlL])?(?![\w/])")
_PLATFORM = ("Landroid/", "Ljava/", "Ljavax/", "Ldalvik/", "Lorg/xml/", "Lorg/w3c/", "Lkotlin/")


def stable_feature_id(feature: str, feature_buckets: int = 32768) -> int:
    if feature_buckets < 2:
        raise ValueError("feature_buckets must be >= 2 (ID 0 is padding)")
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, person=b"SADGv1").digest()
    return 1 + int.from_bytes(digest, "little") % (feature_buckets - 1)


def strip_comment(text: str) -> str:
    """Remove a Smali # comment while retaining # inside a quoted string."""
    quoted = escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "#" and not quoted:
            return text[:index].strip()
    return text.strip()


def _type_features(descriptor: str) -> list[str]:
    dimensions = len(descriptor) - len(descriptor.lstrip("["))
    base = descriptor.lstrip("[")
    result = [f"array-rank:{dimensions}"] if dimensions else []
    if base.startswith(_PLATFORM):
        # Preserve the platform package/API family, not application symbols.
        result.extend(["type:platform", "api-family:" + base.rsplit("/", 1)[0] + "/"])
    elif base.startswith("L"):
        result.append("type:application-object")
    else:
        result.append("type:" + base)
    return result


def _canonical_register(register: str, aliases: Mapping[str, str]) -> str:
    canonical = aliases.get(register, register)
    if not isinstance(canonical, str) or not _REGISTER.fullmatch(canonical):
        raise ValueError("Register alias target must be a Smali register")
    return canonical


def _expand_register_range(match: re.Match, aliases: Mapping[str, str]) -> str:
    first_kind, first, last_kind, last = match.groups()
    first = _canonical_register(first_kind + first, aliases)
    last = _canonical_register(last_kind + last, aliases)
    first_kind, last_kind = first[0], last[0]
    first, last = int(first[1:]), int(last[1:])
    if first_kind != last_kind:
        raise ValueError("Mixed v/p register range requires method register-layout normalization")
    if first > last or last > 65535 or last - first >= 255:
        raise ValueError("Invalid Smali register range")
    # Every occupied argument slot participates in first-use renaming, including
    # the registers that are implicit in invoke-*/range syntax.
    return "{" + ", ".join(f"{first_kind}{index}" for index in range(first, last + 1)) + "}"


def instruction_features(instruction: str, registers: dict[str, int] | None = None,
                         register_aliases: Mapping[str, str] | None = None) -> list[str]:
    """First-use register renaming is shared across a function by the caller."""
    registers = {} if registers is None else registers
    register_aliases = {} if register_aliases is None else register_aliases
    instruction = strip_comment(instruction)
    if not instruction or instruction.startswith((".", ":")):
        raise ValueError(f"Expected executable Smali instruction: {instruction!r}")
    parts = instruction.split(None, 1)
    opcode, operands = parts[0], parts[1] if len(parts) > 1 else ""
    features = ["opcode:" + opcode]
    for match in _STRING.finditer(operands):
        text = match.group()[1:-1]
        features.extend(["operand:string", f"string-length-log2:{int(math.log2(len(text) + 1))}"])
        # Bound work per literal while preserving a deterministic head/tail view.
        text = text if len(text) <= 128 else text[:64] + text[-64:]
        features.extend("str2:" + text[i:i + 2] for i in range(max(1, len(text) - 1)))
    remainder = _STRING.sub(" STRING ", operands)
    for match in _REFERENCE.finditer(remainder):
        owner, member = match.groups()
        kind = "method" if "(" in member else "field"
        features.append("reference:" + kind)
        features.extend(_type_features(owner))
        # Only known platform API names are retained; app-defined names removed.
        if owner.lstrip("[").startswith(_PLATFORM):
            features.append("api:" + owner + "->" + re.split(r"[(:]", member)[0])
        else:
            features.append("application-member:" + kind)
        signature = member[member.find("("):] if "(" in member else member.partition(":")[2]
        for descriptor in _DESCRIPTOR.findall(signature):
            features.extend(_type_features(descriptor))
    remainder = _REFERENCE.sub(" REFERENCE ", remainder)
    # A label such as :v9 or :123 is an identifier, not a register or literal.
    # Mask labels before extracting any typed operands.
    has_label = bool(_LABEL.search(remainder))
    remainder = _LABEL.sub(" LABEL ", remainder)
    for descriptor in _TYPE.findall(remainder):
        features.extend(_type_features(descriptor))
    remainder = _TYPE.sub(" TYPE ", remainder)
    remainder = _REGISTER_RANGE.sub(lambda match: _expand_register_range(match, register_aliases), remainder)
    for register in _REGISTER.findall(remainder):
        register = _canonical_register(register, register_aliases)
        if register not in registers:
            registers[register] = len(registers)
        features.append(f"register:{registers[register]}")
    remainder = _REGISTER.sub(" REG ", remainder)
    for literal in _INTEGER.findall(remainder):
        literal = literal.rstrip("tTsSlL")
        try:
            value = int(literal, 16 if "x" in literal.lower() else 10)
        except ValueError:
            continue
        magnitude = 0 if value == 0 else abs(value).bit_length()
        features.append(f"integer:{'negative' if value < 0 else 'nonnegative'}:log2:{magnitude}")
    if has_label:
        features.append("operand:branch-target")
    return features


def tokenize_blocks(blocks: list[list[str]], feature_buckets: int = 32768,
                    register_aliases: Mapping[str, str] | None = None) -> list[list[list[int]]]:
    registers: dict[str, int] = {}
    return [[[stable_feature_id(item, feature_buckets)
              for item in instruction_features(line, registers, register_aliases)]
             for line in block] for block in blocks]

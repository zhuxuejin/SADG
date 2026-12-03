"""Static Smali CFGs and auditable hierarchy/framework call resolution."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .data import APKGraph, graph_from_dict, save_graph
from .callgraph import (CALL_RESOLUTION_PROFILE, EXTRACTOR_VERSION, ClassInfo,
                        MethodInfo, parameter_types, resolve_calls)
from .tokenize import strip_comment

_INVOKE = re.compile(r"\b(L[^;\s]+;->[^\s,]+\([^\s]*\)[^\s,]+)")
_LABEL = re.compile(r":[A-Za-z0-9_$.-]+")
_CATCH = re.compile(r"\.catch(?:all)?(?:\s+\S+)?\s+\{(:[^\s]+)\s+\.\.\s+(:[^\s}]+)\}\s+(:\S+)")
_DECODE_FAILURE = re.compile(r"^\s*#\s*(?:unknown opcode|invalid reference|invalid payload reference|disallowed odex opcode)\b", re.IGNORECASE)


def load_sensitive_apis(path: str | Path) -> set[str]:
    """One full Dalvik signature per line, or JSON list. No guessed taxonomy."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    values = json.loads(text) if path.suffix.lower() == ".json" else [
        line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not isinstance(values, list) or any(not isinstance(item, str) or not _INVOKE.fullmatch(item) for item in values):
        raise ValueError("Sensitive API list must contain complete Dalvik signatures, e.g. Landroid/...;->name(...)V")
    if not values:
        raise ValueError("Sensitive API taxonomy is empty; provide the frozen study taxonomy")
    return set(values)


def _parse_method(function_id: str, lines: list[str]) -> dict | None:
    instructions: list[str] = []
    labels: dict[str, int] = {}
    payloads: dict[str, list[str]] = {}
    catches: list[tuple[str, str, str]] = []
    payload_kind = None
    payload_label = None
    annotation_depth = 0
    last_labels: list[str] = []
    for source_line in lines:
        # Baksmali can return success after replacing undecodable bytecode with
        # nop. Do not silently treat those placeholders as recovered code.
        if _DECODE_FAILURE.match(source_line):
            raise ValueError(f"{function_id}: decoder reported unrecoverable bytecode: {source_line.strip()}")
        line = strip_comment(source_line)
        if not line:
            continue
        if line.startswith((".annotation", ".subannotation")):
            annotation_depth += 1
            continue
        if line.startswith((".end annotation", ".end subannotation")):
            annotation_depth -= 1
            continue
        if annotation_depth:
            continue
        if payload_kind is not None:
            if line.startswith(".end " + payload_kind):
                payload_kind = payload_label = None
                last_labels = []
            elif payload_kind in ("packed-switch", "sparse-switch"):
                payloads[payload_label].extend(_LABEL.findall(line))
            continue
        if line.startswith(":"):
            name = line.split()[0]
            if name in labels:
                raise ValueError(f"{function_id}: duplicate label {name}")
            labels[name] = len(instructions)
            last_labels.append(name)
            continue
        if line.startswith((".packed-switch", ".sparse-switch", ".array-data")):
            payload_kind = line.split()[0][1:]
            if not last_labels:
                raise ValueError(f"{function_id}: unlabeled data payload")
            payload_label = last_labels[-1]
            payloads[payload_label] = []
            # All aliases point to the same payload target list.
            for alias in last_labels[:-1]:
                payloads[alias] = payloads[payload_label]
            continue
        if line.startswith((".catch ", ".catchall ")):
            match = _CATCH.fullmatch(line)
            if not match:
                raise ValueError(f"{function_id}: unsupported exception directive {line}")
            catches.append(match.groups())
            continue
        if line.startswith("."):
            continue
        if not re.match(r"^[a-z][a-z0-9/-]*(?:\s|$)", line):
            raise ValueError(f"{function_id}: unrecognized Smali content {line}")
        instructions.append(line)
        last_labels = []
    if payload_kind is not None or annotation_depth:
        raise ValueError(f"{function_id}: unterminated Smali payload/annotation")
    if not instructions:
        return None

    def target(name: str, allow_end: bool = False) -> int:
        if name not in labels:
            raise ValueError(f"{function_id}: unresolved control-flow label {name}")
        position = labels[name]
        if position >= len(instructions) and not (allow_end and position == len(instructions)):
            raise ValueError(f"{function_id}: control-flow target is outside executable instructions: {name}")
        return position

    successors: list[set[int]] = []
    leaders = {0}
    for index, instruction in enumerate(instructions):
        opcode = instruction.split()[0]
        next_index = index + 1
        outgoing: set[int] = set()
        control = False
        branch_labels = _LABEL.findall(instruction)
        if opcode.startswith("goto"):
            if not branch_labels:
                raise ValueError(f"{function_id}: goto missing target")
            outgoing.add(target(branch_labels[-1]))
            control = True
        elif opcode.startswith("if-"):
            if not branch_labels:
                raise ValueError(f"{function_id}: conditional missing target")
            outgoing.add(target(branch_labels[-1]))
            if next_index < len(instructions):
                outgoing.add(next_index)
            control = True
        elif opcode in ("packed-switch", "sparse-switch"):
            if not branch_labels or branch_labels[-1] not in payloads:
                raise ValueError(f"{function_id}: unresolved switch payload")
            outgoing.update(target(name) for name in payloads[branch_labels[-1]])
            if next_index < len(instructions):
                outgoing.add(next_index)
            control = True
        elif opcode.startswith("return") or opcode == "throw":
            control = True
        elif next_index < len(instructions):
            outgoing.add(next_index)
        successors.append(outgoing)
        if control:
            leaders.update(outgoing)
            if next_index < len(instructions):
                leaders.add(next_index)
    resolved_catches = []
    for start, end, handler in catches:
        first, last, destination = target(start), target(end, True), target(handler)
        if first >= last:
            raise ValueError(f"{function_id}: empty/reversed exception range")
        leaders.update((first, destination))
        if last < len(instructions):
            leaders.add(last)
        resolved_catches.append((first, last, destination))
    starts = sorted(leaders)
    bounds = starts + [len(instructions)]
    blocks = [instructions[bounds[i]:bounds[i + 1]] for i in range(len(starts))]
    instruction_block = {}
    for block, (first, last) in enumerate(zip(bounds, bounds[1:])):
        instruction_block.update((position, block) for position in range(first, last))
    edges = set()
    for block, last in enumerate(bounds[1:]):
        edges.update((block, instruction_block[destination]) for destination in successors[last - 1])
    for first, last, destination in resolved_catches:
        # Conservative exceptional edge from each protected block, not a
        # claimed opcode-specific or type-sensitive exception resolver.
        for block, (begin, end) in enumerate(zip(bounds, bounds[1:])):
            if begin < last and end > first:
                edges.add((block, instruction_block[destination]))
    call_sites = []
    for index, instruction in enumerate(instructions):
        if instruction.startswith("invoke-"):
            match = _INVOKE.search(instruction)
            if match:
                call_sites.append((index, match.group(1)))
    return {"function_id": function_id, "blocks": blocks, "edges": [list(x) for x in sorted(edges)],
            "call_sites": call_sites}


def _parse_smali_class(path: str | Path) -> ClassInfo:
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    owner = None
    superclass = None
    interfaces = []
    class_flags = frozenset()
    method_flags = frozenset()
    function_id = None
    body: list[str] = []
    result = {}
    for source_line in lines:
        line = strip_comment(source_line)
        if line.startswith(".class "):
            if owner is not None:
                raise ValueError(f"{path}: multiple .class declarations")
            owner = line.split()[-1]
            class_flags = frozenset(line.split()[1:-1])
        elif line.startswith(".super ") and function_id is None:
            superclass = line.split()[-1]
        elif line.startswith(".implements ") and function_id is None:
            interfaces.append(line.split()[-1])
        elif line.startswith(".method "):
            if function_id is not None or owner is None:
                raise ValueError(f"{path}: nested method or missing .class")
            function_id = owner + "->" + line.split()[-1]
            method_flags = frozenset(line.split()[1:-1])
            body = []
        elif line == ".end method":
            if function_id is None:
                raise ValueError(f"{path}: unexpected .end method")
            parsed = _parse_method(function_id, body)
            if parsed is not None and {"native", "abstract"} & method_flags:
                raise ValueError(f"{function_id}: abstract/native declaration has executable instructions")
            counts = {}
            for source in body:
                directive = strip_comment(source)
                if directive.startswith((".locals ", ".registers ")):
                    key, value = directive.split()
                    if counts or int(value, 0) < 0:
                        raise ValueError(f"{function_id}: duplicate/invalid register declaration")
                    counts[key] = int(value, 0)
            member = function_id.split("->", 1)[1]
            if member in result:
                raise ValueError(f"{path}: duplicate function signature {function_id}")
            info = MethodInfo(owner, member, method_flags, parsed, counts.get(".locals"), counts.get(".registers"))
            if parsed is not None and counts:
                words = (0 if "static" in method_flags else 1) + sum(
                    2 if descriptor in {"J", "D"} else 1 for descriptor in parameter_types(member))
                local_count = info.locals_count if info.locals_count is not None else info.registers_count - words
                if local_count < 0:
                    raise ValueError(f"{function_id}: register count is smaller than parameter words")
                parsed["register_aliases"] = {"p" + str(i): "v" + str(local_count + i) for i in range(words)}
            result[member] = info
            function_id = None
        elif function_id is not None:
            body.append(source_line)
    if function_id is not None:
        raise ValueError(f"{path}: unterminated method")
    if owner is None:
        raise ValueError(f"{path}: missing .class declaration")
    return ClassInfo(owner, superclass, tuple(interfaces), class_flags, result)


def parse_smali_file(path: str | Path) -> list[dict]:
    """Return body-bearing CFG dictionaries; retain the existing public API."""
    return [method.body for method in _parse_smali_class(path).methods.values() if method.body is not None]


def extract_smali(smali_root: str | Path, apk_id: str, label: int,
                  sensitive_apis: set[str], metadata: dict | None = None) -> dict:
    root = Path(smali_root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if not sensitive_apis:
        raise ValueError("Provide a nonempty frozen sensitive API taxonomy explicitly")
    methods = []
    classes = {}
    for path in sorted(root.rglob("*.smali")):
        info = _parse_smali_class(path)
        if info.name in classes:
            raise ValueError(f"Duplicate class signature across input Smali files: {info.name}")
        classes[info.name] = info
        methods.extend(method.body for method in info.methods.values() if method.body is not None)
    methods.sort(key=lambda item: item["function_id"])
    identifiers = {item["function_id"] for item in methods}
    if len(identifiers) != len(methods):
        raise ValueError("Duplicate function signatures across input Smali files")
    if not methods:
        raise ValueError("Extraction failed: no recoverable function bodies")
    counts: Counter = Counter()
    records = resolve_calls(classes)
    by_source = {}
    for record in records:
        by_source.setdefault(record["source"], []).append(record)
        for target in {item["target"] for item in record["resolutions"]}:
            counts[(record["source"], target)] += 1
    for method in methods:
        method.pop("call_sites")
        method["sensitive"] = any(
            target in sensitive_apis
            for record in by_source.get(method["function_id"], ())
            for target in [*(item["target"] for item in record["resolutions"]), *record["external_targets"]])
    metadata = dict(metadata or {})
    if "synthetic" in metadata and type(metadata["synthetic"]) is not bool:
        raise ValueError("metadata.synthetic must be a boolean")
    metadata.update({"extractor": EXTRACTOR_VERSION, "synthetic": bool(metadata.get("synthetic", False)),
                     "call_resolution": CALL_RESOLUTION_PROFILE,
                     "call_resolution_profile": CALL_RESOLUTION_PROFILE,
                     "call_site_identity": "source plus executable instruction ordinal (not byte offset)",
                     "local_type_analysis": "method-local flow-insensitive may-types and allocation aliases",
                     "exception_edges": "conservative protected-block to handler",
                     "taxonomy_sha256": hashlib.sha256("\n".join(sorted(sensitive_apis)).encode()).hexdigest()})
    obj = {"schema_version": 1, "apk_id": apk_id, "label": label, "metadata": metadata,
           "functions": methods, "call_sites": records,
           "calls": [{"source": source, "target": target, "count": count}
                     for (source, target), count in sorted(counts.items())]}
    graph_from_dict(obj)
    return obj


def extract_apk(apk_path: str | Path, output_path: str | Path, *, label: int,
                sensitive_apis: set[str], apktool: str = "apktool", metadata: dict | None = None,
                timeout: int = 600) -> APKGraph:
    """Decode using a supplied apktool executable or JAR, parse and save JSON."""
    apk_path = Path(apk_path).resolve()
    if not apk_path.is_file():
        raise FileNotFoundError(apk_path)
    digest = hashlib.sha256()
    with apk_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = dict(metadata or {})
    if metadata.get("sha256") and metadata["sha256"].lower() != digest.hexdigest():
        raise ValueError("Provided SHA-256 does not match the APK bytes")
    metadata["sha256"] = digest.hexdigest()
    prefix = ["java", "-jar", apktool] if apktool.lower().endswith(".jar") else [apktool]
    with tempfile.TemporaryDirectory(prefix="sadg_static_decode_") as temporary:
        decoded = Path(temporary) / "decoded"
        result = subprocess.run(prefix + ["d", "-o", str(decoded), str(apk_path)],
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout, check=False, shell=False)
        if result.returncode != 0:
            raise RuntimeError(f"apktool failed ({result.returncode}): {result.stderr[-4000:]}")
        manifest = decoded / "AndroidManifest.xml"
        if manifest.is_file():
            try:
                package = ET.parse(manifest).getroot().attrib.get("package")
                if metadata.get("package") and package and metadata["package"] != package:
                    raise ValueError("Provided package disagrees with decoded manifest")
                if package:
                    metadata["package"] = package
            except ET.ParseError as error:
                raise ValueError("apktool did not produce a readable XML manifest") from error
        obj = extract_smali(decoded, metadata["sha256"], label, sensitive_apis, metadata)
        graph = graph_from_dict(obj)
        save_graph(graph, output_path)
        return graph

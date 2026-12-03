"""Raw DEX analysis shared by external baselines; no APK execution.

The interface uses Androguard 4.1.x public MethodAnalysis and DAD APIs. DAD
performs actual control-flow reconstruction; an opcode list is never called an
AST. Imports are delayed until extraction is explicitly requested.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from importlib.metadata import version
from pathlib import Path
import re

from ..io import sha256


EXTRACTOR_PROFILE = "androguard-4.1-dex-xrefs-dad-ast-v1"


def method_identity(method):
    return (str(method.get_class_name()) + "->" + str(method.get_name())
            + str(method.get_descriptor()).replace(" ", ""))


def api_name(identity):
    """Class/method identity used by CamoDroid (all overloads share a slot)."""
    owner, method = identity.split("->", 1)
    return owner.removeprefix("L").removesuffix(";").replace("/", ".") + "." + method.split("(", 1)[0]


def sensitive_ancestors(methods, calls, sensitive_apis):
    """Algorithm 1: all caller ancestors, with full-FCG fallback when empty."""
    identities = {method["id"] for method in methods}
    roots = {identity for identity in identities if api_name(identity) in sensitive_apis}
    if not roots:
        return identities
    incoming = defaultdict(set)
    for call in calls:
        incoming[call["target"]].add(call["source"])
    selected = set(roots)
    queue = deque(sorted(roots))
    while queue:
        for caller in sorted(incoming[queue.popleft()]):
            if caller not in selected:
                selected.add(caller)
                queue.append(caller)
    return selected


def _dependencies():
    try:
        from androguard.misc import AnalyzeAPK
        from androguard.decompiler.decompile import DvMethod
    except ImportError as error:
        raise ImportError("Install the external baseline dependencies, including androguard==4.1.3") from error
    installed = version("androguard")
    if not installed.startswith("4.1."):
        raise ValueError(f"Extraction requires Androguard 4.1.x; found {installed}")
    return AnalyzeAPK, DvMethod, installed


def extract_android_apk(path, *, expected_sha256, include_ast=False, ast_sensitive_apis=None):
    """Return the complete API FCG, Dalvik opcodes and optional authentic ASTs.

    ``ast_sensitive_apis`` limits AST decompilation to sensitive ancestors; the
    returned graph remains complete. Errors propagate: failed ASTs are not
    replaced with zero vectors. Instruction payload pseudo-opcodes (>255) are
    omitted from opcode streams and their count is recorded. ``component_classes``
    describes manifest components, not proven lifecycle/callback reachability.
    """
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None:
        raise ValueError("A valid expected APK SHA-256 is required")
    path = Path(path).resolve()
    actual = sha256(path)
    if actual != expected_sha256.lower():
        raise ValueError("APK bytes do not match the dataset SHA-256")
    analyze, dv_method, installed = _dependencies()
    apk, dex_files, analysis = analyze(str(path))
    analyses = list(analysis.get_methods())
    by_id = {}
    methods = {}
    for item in analyses:
        method = item.get_method()
        identity = method_identity(method)
        if identity in by_id:
            raise ValueError(f"Ambiguous duplicate DEX method identity: {identity}")
        by_id[identity] = item
        external = bool(item.is_external())
        methods[identity] = {"id": identity, "external": external,
                             "access_flags": 0 if external else int(method.get_access_flags()),
                             "has_code": False if external else method.get_code() is not None,
                             "opcodes": [], "opcodes_values": [], "ast": None,
                             "ast_text": None}
    counts = Counter()
    for identity, item in by_id.items():
        seen_sites = set()
        for _, target_analysis, offset in item.get_xref_to():
            target = method_identity(target_analysis.get_method())
            if target not in methods:
                raise ValueError(f"Xref target missing from analysis: {target}")
            site = (target, int(offset))
            if site not in seen_sites:
                seen_sites.add(site)
                counts[(identity, target)] += 1
    calls = [{"source": source, "target": target, "count": count}
             for (source, target), count in sorted(counts.items())]
    opcode_sequence, opcode_values = [], []
    payloads = 0
    bytecode_seen = set()
    for dex in dex_files:
        for cls in dex.get_classes():
            for method in cls.get_methods():
                identity = method_identity(method)
                if identity in bytecode_seen or identity not in methods:
                    raise ValueError(f"Duplicate or unanalysed DEX method: {identity}")
                bytecode_seen.add(identity)
                if method.get_code() is None:
                    continue
                for instruction in method.get_instructions():
                    value = int(instruction.get_op_value())
                    if value > 255:
                        payloads += 1
                        continue
                    if value < 0:
                        raise ValueError("Invalid negative Dalvik opcode")
                    name = str(instruction.get_name())
                    methods[identity]["opcodes"].append(name)
                    methods[identity]["opcodes_values"].append(value)
                    opcode_sequence.append(name)
                    opcode_values.append(value)
    if not methods:
        raise ValueError("No analysed DEX methods")
    selected = set(methods)
    if ast_sensitive_apis is not None:
        selected = sensitive_ancestors(list(methods.values()), calls, set(ast_sensitive_apis))
    ast_count = 0
    if include_ast:
        for identity in sorted(selected):
            if methods[identity]["external"]:
                continue
            try:
                decompiled = dv_method(by_id[identity])
                decompiled.process(doAST=True)
                ast = decompiled.get_ast()
                if not isinstance(ast, dict) or not {"body", "comments", "flags", "params", "ret", "triple"} <= ast.keys():
                    raise ValueError("DAD did not produce the six-field method AST")
                methods[identity]["ast"] = ast
                # Preserve tuple/list distinctions lost by JSON round-tripping.
                methods[identity]["ast_text"] = repr(ast)
                ast_count += 1
            except Exception as error:
                raise ValueError(f"DAD AST extraction failed for {identity}: {error}") from error
    component_classes = {}
    for kind in ("activities", "services", "receivers", "providers"):
        component_classes[kind] = sorted({"L" + name.replace(".", "/") + ";"
                                          for name in getattr(apk, "get_" + kind)()})
    return {"schema_version": 1, "apk_id": actual, "sha256": actual,
            "methods": [methods[key] for key in sorted(methods)], "calls": calls,
            "opcode_sequence": opcode_sequence, "opcode_values": opcode_values,
            "component_classes": component_classes,
            "metadata": {"extractor_profile": EXTRACTOR_PROFILE, "androguard_version": installed,
                         "opcode_order": "DEX order, class order, declared method order, instruction offset",
                         "omitted_instruction_payloads": payloads, "ast_methods": ast_count,
                         "ast_requested": bool(include_ast), "apk_sha256_verified": True,
                         "call_graph": "Androguard DEX xrefs, directed, external methods included",
                         "component_scope": "manifest declarations; no generated Android lifecycle dummy main"}}

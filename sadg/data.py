"""Validated on-disk graph dataset. Dataset construction is metadata-only."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .tokenize import TOKENIZER_VERSION, tokenize_blocks


@dataclass
class FunctionGraph:
    function_id: str
    blocks: list[list[list[int]]]
    edges: np.ndarray
    raw_blocks: list[list[str]] | None = None
    register_aliases: dict[str, str] | None = None


@dataclass
class APKGraph:
    apk_id: str
    label: int
    functions: list[FunctionGraph]
    edges: np.ndarray
    call_counts: np.ndarray
    seed_mask: np.ndarray
    metadata: dict = field(default_factory=dict)
    # None distinguishes legacy/imported graphs without a call-site audit from
    # a complete audit containing no invoke instructions.
    call_sites: list[dict] | None = None


def _edges(value, node_count: int, context: str) -> np.ndarray:
    if not isinstance(value, list):
        raise ValueError(f"{context}: edges must be a list")
    if not value:
        return np.empty((0, 2), dtype=np.int64)
    for edge in value:
        if (not isinstance(edge, list) or len(edge) != 2 or
                any(isinstance(x, bool) or not isinstance(x, int) for x in edge)):
            raise ValueError(f"{context}: each edge must contain two integer indices")
    array = np.asarray(value, dtype=np.int64)
    if np.any(array < 0) or np.any(array >= node_count):
        raise ValueError(f"{context}: edge endpoint outside 0..{node_count - 1}")
    if len(set(map(tuple, value))) != len(value):
        raise ValueError(f"{context}: duplicate edges; aggregate call sites first")
    return array


def _call_site_audit(value, functions, ids, calls):
    """Validate optional call-site evidence against distinct-site edge counts."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("call_sites must be a list")
    seen_ids, seen_instructions, counts = set(), set(), Counter()
    instruction_lengths = {f.function_id: sum(map(len, f.blocks)) for f in functions}
    raw_instructions = {}
    for site in value:
        if not isinstance(site, dict) or site.get("source") not in ids:
            raise ValueError("call_sites source must identify a recovered function")
        source, site_id, position = site["source"], site.get("site_id"), site.get("instruction_index")
        if not isinstance(site_id, str) or not site_id or (source, site_id) in seen_ids:
            raise ValueError("call_sites site_id must be nonempty and unique within its source")
        function = functions[ids[source]]
        if (type(position) is not int or not 0 <= position < instruction_lengths[source]
                or (source, position) in seen_instructions):
            raise ValueError("call_sites instruction_index must be valid and unique within its source")
        seen_ids.add((source, site_id))
        seen_instructions.add((source, position))
        opcode = site.get("opcode")
        if not isinstance(opcode, str) or not opcode.startswith("invoke-"):
            raise ValueError("call_sites opcode must be an invoke instruction")
        if function.raw_blocks is not None:
            if source not in raw_instructions:
                raw_instructions[source] = [line for block in function.raw_blocks for line in block]
            raw = raw_instructions[source]
            if raw[position].split()[0] != opcode:
                raise ValueError("call_sites opcode disagrees with the recorded instruction")
        if not isinstance(site.get("declared_target"), str) or not site["declared_target"]:
            raise ValueError("call_sites declared_target must be recorded")
        resolutions = site.get("resolutions")
        if not isinstance(resolutions, list):
            raise ValueError("call_sites resolutions must be a list")
        targets = set()
        for resolution in resolutions:
            if (not isinstance(resolution, dict) or resolution.get("target") not in ids
                    or not isinstance(resolution.get("rule"), str) or not resolution["rule"]):
                raise ValueError("call_sites resolutions need an internal body target and rule")
            targets.add(resolution["target"])
        for field_name in ("registers", "external_targets", "unresolved_reasons"):
            items = site.get(field_name, [])
            if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
                raise ValueError(f"call_sites {field_name} must be a list of strings")
        counts.update((source, target) for target in targets)
    expected = {(call["source"], call["target"]): call["count"] for call in calls}
    if dict(counts) != expected:
        raise ValueError("call_sites distinct-site counts disagree with calls")
    return value


def graph_from_dict(obj: dict, feature_buckets: int = 32768) -> APKGraph:
    if not isinstance(obj, dict) or obj.get("schema_version", 1) != 1:
        raise ValueError("Expected SADG schema_version 1 object")
    apk_id = obj.get("apk_id")
    label = obj.get("label")
    if not isinstance(apk_id, str) or not apk_id:
        raise ValueError("apk_id must be a nonempty string")
    if type(label) is not int or label not in (0, 1):
        raise ValueError(f"{apk_id}: label must be integer 0 or 1")
    metadata = obj.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if "synthetic" in metadata and type(metadata["synthetic"]) is not bool:
        raise ValueError("metadata.synthetic must be a JSON boolean, not text")
    cache_marker = metadata.get("token_cache_feature_buckets")
    if cache_marker is not None:
        if type(cache_marker) is not int or cache_marker != feature_buckets:
            raise ValueError("token_cache_feature_buckets does not match configured feature_buckets")
        if metadata.get("tokenization_version") != TOKENIZER_VERSION:
            raise ValueError("Unsupported tokenization_version in token cache")
        tokenization = obj.get("tokenization", {})
        if tokenization.get("version") != TOKENIZER_VERSION or tokenization.get("feature_buckets") != cache_marker:
            raise ValueError("Token cache metadata and tokenization header disagree")
    elif "tokenization_version" in metadata:
        raise ValueError("tokenization_version requires token_cache_feature_buckets")
    values = obj.get("functions")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{apk_id}: no recoverable nonempty function bodies")
    functions, seeds, ids = [], [], {}
    for item in values:
        if not isinstance(item, dict):
            raise ValueError("Each function must be a JSON object")
        fid = item.get("function_id")
        if not isinstance(fid, str) or not fid or fid in ids:
            raise ValueError(f"{apk_id}: duplicate or invalid function_id {fid!r}")
        blocks = item.get("blocks")
        if not isinstance(blocks, list) or not blocks or not all(isinstance(x, list) for x in blocks):
            raise ValueError(f"{fid}: blocks must be a nonempty list of instruction lists")
        flat = [instruction for block in blocks for instruction in block]
        if not flat:
            raise ValueError(f"{fid}: empty function body")
        aliases = item.get("register_aliases")
        if aliases is not None:
            if (not isinstance(aliases, dict) or any(
                    not isinstance(key, str) or not re.fullmatch(r"p\d+", key)
                    or not isinstance(value, str) or not re.fullmatch(r"v\d+", value)
                    for key, value in aliases.items()) or len(set(aliases.values())) != len(aliases)):
                raise ValueError(f"{fid}: register_aliases must map distinct p registers to distinct v registers")
            offsets = {int(value[1:]) - int(key[1:]) for key, value in aliases.items()}
            if len(offsets) > 1 or any(offset < 0 for offset in offsets):
                raise ValueError(f"{fid}: register_aliases must use one nonnegative parameter-register offset")
        if all(isinstance(x, str) for x in flat):
            if cache_marker is not None:
                raise ValueError("Graph marked as token cache contains raw instruction strings")
            raw_blocks = blocks
            encoded = tokenize_blocks(blocks, feature_buckets, register_aliases=aliases)
        elif all(isinstance(x, list) for x in flat):
            tokenization = obj.get("tokenization", {})
            if tokenization.get("feature_buckets") != feature_buckets:
                raise ValueError("Pre-tokenized graph feature_buckets does not match configured value")
            if tokenization.get("version") != TOKENIZER_VERSION:
                raise ValueError("Pre-tokenized graph requires the current tokenization version; rebuild features from raw instructions")
            for instruction in flat:
                if not instruction or any(type(t) is not int or t <= 0 or t >= feature_buckets for t in instruction):
                    raise ValueError(f"{fid}: feature IDs must lie in [1, feature_buckets)")
            encoded = blocks
            raw_blocks = item.get("raw_blocks")
            if raw_blocks is not None and (len(raw_blocks) != len(blocks) or any(
                    not isinstance(block, list) or len(block) != len(encoded_block) or
                    any(not isinstance(line, str) for line in block)
                    for block, encoded_block in zip(raw_blocks, blocks))):
                raise ValueError(f"{fid}: raw_blocks must match encoded instruction structure")
        else:
            raise ValueError(f"{fid}: mixed or invalid instruction representations")
        sensitive = item.get("sensitive", False)
        if type(sensitive) is not bool:
            raise ValueError(f"{fid}: sensitive must be boolean")
        ids[fid] = len(functions)
        functions.append(FunctionGraph(fid, encoded, _edges(item.get("edges", []), len(blocks), fid), raw_blocks, aliases))
        seeds.append(sensitive)
    call_edges, counts = [], []
    calls = obj.get("calls", [])
    if not isinstance(calls, list):
        raise ValueError("calls must be a list")
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("Each call must be a JSON object")
        if call.get("source") not in ids or call.get("target") not in ids:
            raise ValueError(f"{apk_id}: call references missing/internal-bodyless function")
        count = call.get("count")
        if type(count) is not int or count < 1:
            raise ValueError(f"{apk_id}: call count must be a positive integer of distinct sites")
        call_edges.append([ids[call["source"]], ids[call["target"]]])
        counts.append(count)
    edge_array = _edges(call_edges, len(functions), apk_id)
    call_sites = _call_site_audit(obj.get("call_sites"), functions, ids, calls)
    return APKGraph(apk_id, label, functions, edge_array,
                    np.asarray(counts, dtype=np.float64), np.asarray(seeds, dtype=bool), dict(metadata), call_sites)


def load_graph(path: str | Path, feature_buckets: int = 32768, expected_sha256: str | None = None) -> APKGraph:
    content = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"Graph content SHA-256 mismatch: {path}; regenerate the index after an intentional edit")
    return graph_from_dict(json.loads(content.decode("utf-8-sig")), feature_buckets)


def graph_to_dict(graph: APKGraph, feature_buckets: int = 32768, *, tokenized: bool = False) -> dict:
    raw_available = not tokenized and all(function.raw_blocks is not None for function in graph.functions)
    metadata = {key: value for key, value in graph.metadata.items()
                if key not in {"path", "graph_sha256", "apk_id", "label", "token_cache_feature_buckets", "tokenization_version"}}
    if not raw_available:
        metadata.update({"token_cache_feature_buckets": feature_buckets, "tokenization_version": TOKENIZER_VERSION})
    return {
        "schema_version": 1, "apk_id": graph.apk_id, "label": graph.label,
        "metadata": metadata,
        "tokenization": {"version": TOKENIZER_VERSION, "feature_buckets": feature_buckets},
        "functions": [{"function_id": function.function_id,
                       "blocks": function.raw_blocks if raw_available else function.blocks,
                       "edges": function.edges.tolist(), "sensitive": bool(graph.seed_mask[i]),
                       **({"register_aliases": function.register_aliases} if function.register_aliases is not None else {}),
                       **({"raw_blocks": function.raw_blocks} if tokenized and function.raw_blocks is not None else {})}
                      for i, function in enumerate(graph.functions)],
        "calls": [{"source": graph.functions[int(source)].function_id,
                   "target": graph.functions[int(target)].function_id, "count": int(count)}
                  for (source, target), count in zip(graph.edges, graph.call_counts)],
        **({"call_sites": graph.call_sites} if graph.call_sites is not None else {}),
    }


def save_graph(graph: APKGraph, path: str | Path, feature_buckets: int = 32768, *, tokenized: bool = False) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    obj = graph_to_dict(graph, feature_buckets, tokenized=tokenized)
    graph_from_dict(obj, feature_buckets)
    output.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class GraphDataset(Sequence):
    """Only index metadata stays in memory; a graph is read for each __getitem__."""
    def __init__(self, path: str | Path, feature_buckets: int = 32768):
        self.path = Path(path).resolve()
        self.feature_buckets = feature_buckets
        index = self.path / "index.jsonl"
        self.entries = []
        self.id_to_index = {}
        with index.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                apk_id, label = entry.get("apk_id"), entry.get("label")
                if not isinstance(apk_id, str) or not apk_id or apk_id in self.id_to_index:
                    raise ValueError(f"Index line {line_number}: duplicate/invalid apk_id")
                if type(label) is not int or label not in (0, 1):
                    raise ValueError(f"Index line {line_number}: label must be integer 0 or 1")
                if "synthetic" in entry and type(entry["synthetic"]) is not bool:
                    raise ValueError(f"Index line {line_number}: synthetic must be a JSON boolean")
                if "token_cache_feature_buckets" in entry:
                    if type(entry["token_cache_feature_buckets"]) is not int or entry["token_cache_feature_buckets"] != feature_buckets:
                        raise ValueError("Index token_cache_feature_buckets does not match configured feature_buckets")
                    if entry.get("tokenization_version") != TOKENIZER_VERSION:
                        raise ValueError("Unsupported tokenization_version in dataset index")
                elif "tokenization_version" in entry:
                    raise ValueError("Index tokenization_version requires token_cache_feature_buckets")
                relative = Path(entry.get("path", ""))
                resolved = (self.path / relative).resolve()
                if not entry.get("path") or relative.is_absolute() or not resolved.is_relative_to(self.path):
                    raise ValueError(f"Index line {line_number}: graph path must stay inside dataset")
                if not resolved.is_file():
                    raise FileNotFoundError(resolved)
                self.id_to_index[apk_id] = len(self.entries)
                self.entries.append(entry)
        if not self.entries:
            raise ValueError("Dataset index is empty")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        entry = self.entries[index]
        graph = load_graph(self.path / entry["path"], self.feature_buckets, entry.get("graph_sha256"))
        if graph.apk_id != entry["apk_id"] or graph.label != entry["label"]:
            raise ValueError("Index and graph identity/label disagree")
        for key in ("sha256", "package", "certificate", "family", "timestamp", "synthetic"):
            if key in entry and key in graph.metadata and entry[key] != graph.metadata[key]:
                raise ValueError(f"Index and graph metadata disagree: {key}")
        for key in ("token_cache_feature_buckets", "tokenization_version"):
            if entry.get(key) != graph.metadata.get(key):
                raise ValueError(f"Index and graph token-cache marker disagree: {key}")
        graph.metadata = {**entry, **graph.metadata}
        return graph


def build_index(dataset_dir: str | Path, graph_paths: list[str | Path], feature_buckets: int = 32768) -> list[dict]:
    root = Path(dataset_dir).resolve()
    entries = []
    seen = set()
    for path in graph_paths:
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Graph paths must be inside dataset_dir")
        graph = load_graph(path, feature_buckets)
        if graph.apk_id in seen:
            raise ValueError(f"Duplicate apk_id: {graph.apk_id}")
        seen.add(graph.apk_id)
        entries.append({**graph.metadata, "apk_id": graph.apk_id, "label": graph.label,
                        "path": path.relative_to(root).as_posix(),
                        "graph_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "index.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in entries), encoding="utf-8")
    return entries


def fit_chunk_length(dataset: GraphDataset, training_ids: list[str], cap: int = 256) -> int:
    """Ceiling of linear 99th percentile, using only supplied training IDs."""
    if cap < 1 or not training_ids or len(training_ids) != len(set(training_ids)):
        raise ValueError("Provide nonempty, unique training IDs and positive cap")
    lengths = []
    for apk_id in training_ids:
        graph = dataset[dataset.id_to_index[apk_id]]
        lengths.extend(len(block) for function in graph.functions for block in function.blocks if block)
    return max(1, min(cap, int(math.ceil(float(np.percentile(lengths, 99))))))


def cache_tokenized_dataset(source: str | Path, output: str | Path, feature_buckets: int = 32768) -> Path:
    """Stream once through raw JSON and save fixed hashed features plus raw text.

    No fitted vocabulary, trained embedding, or held-out statistic is cached.
    """
    dataset = GraphDataset(source, feature_buckets)
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Token cache output must be a new or empty directory")
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(len(dataset)):
        graph = dataset[index]
        # File names are independent of untrusted APK identifiers.
        path = root / "graphs" / f"{index:08d}.json"
        save_graph(graph, path, feature_buckets, tokenized=True)
        paths.append(path)
    build_index(root, paths, feature_buckets)
    return root

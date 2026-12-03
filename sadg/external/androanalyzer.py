"""AndroAnalyzer: real DAD AST -> train-only Doc2Vec -> SFCG -> SAGPool.

Reference: Gong et al., TIFS 2024, DOI 10.1109/TIFS.2024.3468891.
Published operations and implementation choices are recorded separately. The
public CamoDroid resource has 400 names, whereas the paper reports 401; the
default 630-vector therefore has one explicitly unused sensitive-API slot.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..io import read_json, sha256, write_json
from .android_extract import api_name, extract_android_apk, sensitive_ancestors


FEATURE_DIM = 630
AST_DIM = 200
API_SLOTS = 401
AST_FIELDS = ("body", "comments", "flags", "params", "ret", "triple")
METHOD_FLAG_BITS = (0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100,
                    0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000, 0x10000, 0x20000)
STRUCTURAL_FEATURES = ("degree_centrality", "in_degree_centrality", "out_degree_centrality",
                       "katz_centrality", "closeness_centrality", "betweenness_centrality",
                       "harmonic_centrality", "clustering", "square_clustering", "pagerank")
DOC2VEC_DEFAULTS = {"vector_size": 200, "epochs": 50, "workers": 8, "dm": 1,
                    "window": 5, "min_count": 5, "negative": 5, "hs": 0,
                    "sample": .001, "alpha": .025, "min_alpha": .0001,
                    "infer_epochs": 50}
STRUCTURAL_DEFAULTS = {"katz_alpha": None, "katz_max_iter": 10000, "katz_tol": 1e-6,
                       "pagerank_alpha": .85, "pagerank_max_iter": 1000,
                       "pagerank_tol": 1e-6}


def load_taxonomy(path=None, *, require_401=False):
    path = (Path(path) if path else Path(__file__).parent / "androanalyzer_assets" / "camodroid_apis.json")
    # PowerShell-authored UTF-8 resources can contain a BOM.
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    names = content.get("apis") if isinstance(content, dict) else content
    if (not isinstance(names, list) or any(not isinstance(name, str) or not name.strip()
            or "." not in name or "->" in name or "(" in name for name in names)):
        raise ValueError("Taxonomy must be a JSON list of dotted class.method API names")
    if len(names) != len(set(names)) or len(names) not in (400, 401):
        raise ValueError("AndroAnalyzer requires 400 verified CamoDroid names or an explicit 401-name taxonomy")
    if require_401 and len(names) != 401:
        raise ValueError("Exact 401-API mode requires the paper's 401-name taxonomy; bundled source contains 400")
    return list(names), {"path": str(path.resolve()), "sha256": sha256(path),
                         "actual_api_count": len(names), "paper_api_count": 401,
                         "reserved_unused_slots": API_SLOTS - len(names), "unknown_api_slot": API_SLOTS,
                         "ordering": "JSON list order", "source": content if isinstance(content, dict) else None,
                         "resource_difference": None if len(names) == 401 else
                         "The cited public CamoDroid array has 400 names; one sensitive slot remains unused."}


def ast_tokens(method):
    ast = method.get("ast")
    if not isinstance(ast, dict) or not set(AST_FIELDS) <= ast.keys():
        raise ValueError(f"A genuine six-field DAD AST is required for {method.get('id')}")
    text = method.get("ast_text")
    if not isinstance(text, str) or not text:
        raise ValueError("Extracted DAD AST text is required; opcode tokens are not ASTs")
    # The paper removes separator quotes/commas and preserves [ ] nesting.
    # Other lexical punctuation is retained; this precise tokenizer is recorded.
    tokens = re.findall(r"\[|\]|[^\s\[\]\"',]+", text)
    if not tokens:
        raise ValueError("Empty DAD AST token sequence")
    return tokens


def sfcg(record, names):
    methods = record["methods"]
    identities = [method["id"] for method in methods]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate method identities")
    selected = sensitive_ancestors(methods, record["calls"], set(names))
    kept = sorted((method for method in methods if method["id"] in selected), key=lambda method: method["id"])
    if not kept:
        raise ValueError("Cannot classify an empty FCG")
    indices = {method["id"]: index for index, method in enumerate(kept)}
    edge_pairs = sorted({(indices[call["source"]], indices[call["target"]])
                         for call in record["calls"]
                         if call["source"] in indices and call["target"] in indices})
    edges = np.asarray(edge_pairs, dtype=np.int64).reshape(-1, 2).T
    return kept, edges


def structural_features(node_count, edges, options=None):
    import networkx as nx
    settings = {**STRUCTURAL_DEFAULTS, **(options or {})}
    if set(settings) != set(STRUCTURAL_DEFAULTS):
        raise ValueError("Unknown AndroAnalyzer structural option")
    graph = nx.DiGraph()
    graph.add_nodes_from(range(node_count))
    graph.add_edges_from(np.asarray(edges).T.tolist())
    # The paper does not give Katz alpha. A conservative degree bound keeps the
    # iteration convergent even for dense real APK call graphs; record it per APK.
    alpha = settings["katz_alpha"]
    if alpha is None:
        alpha = .9 / (max((degree for _, degree in graph.in_degree()), default=0) + 1)
    if not math.isfinite(float(alpha)) or alpha <= 0:
        raise ValueError("katz_alpha must be finite and positive")
    values = [nx.degree_centrality(graph), nx.in_degree_centrality(graph),
              nx.out_degree_centrality(graph),
              nx.katz_centrality(graph, alpha=alpha, max_iter=settings["katz_max_iter"], tol=settings["katz_tol"]),
              nx.closeness_centrality(graph), nx.betweenness_centrality(graph),
              nx.harmonic_centrality(graph), nx.clustering(graph),
              nx.square_clustering(graph.to_undirected()),
              nx.pagerank(graph, alpha=settings["pagerank_alpha"],
                          max_iter=settings["pagerank_max_iter"], tol=settings["pagerank_tol"])]
    result = np.asarray([[mapping[index] for mapping in values] for index in range(node_count)], dtype=np.float32)
    if result.shape != (node_count, 10) or not np.isfinite(result).all():
        raise ValueError("Non-finite or malformed structural features")
    return result, {"katz_alpha_used": float(alpha), "square_clustering_graph": "undirected projection",
                    "other_structural_graph": "directed SFCG", "betweenness": "exact, not sampled"}


def _stable_hash(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:4], "little")


class ASTCorpus:
    """Re-iterable corpus that can only see explicitly supplied training files."""
    def __init__(self, training_paths, names):
        self.paths = tuple(Path(path) for path in training_paths)
        self.names = tuple(names)

    def __iter__(self):
        from gensim.models.doc2vec import TaggedDocument
        for path in self.paths:
            record = read_json(path)
            methods, _ = sfcg(record, self.names)
            for method in methods:
                if not method["external"]:
                    tag = hashlib.sha256((record["apk_id"] + "\0" + method["id"]).encode()).hexdigest()
                    yield TaggedDocument(ast_tokens(method), [tag])


def fit_ast2vec(training_paths, names, output, *, options=None, seed=42):
    from gensim.models.doc2vec import Doc2Vec
    settings = {**DOC2VEC_DEFAULTS, **(options or {})}
    if set(settings) != set(DOC2VEC_DEFAULTS):
        raise ValueError("Unknown Doc2Vec option")
    if settings["vector_size"] != AST_DIM:
        raise ValueError("AndroAnalyzer AST2Vec is 200-dimensional")
    for key in ("epochs", "workers", "window", "min_count", "infer_epochs"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"Doc2Vec {key} must be a positive integer")
    corpus = ASTCorpus(training_paths, names)
    constructor = {key: value for key, value in settings.items() if key != "infer_epochs"}
    model = Doc2Vec(**constructor, seed=seed, hashfxn=_stable_hash)
    model.build_vocab(corpus)
    if model.corpus_count == 0 or len(model.wv) == 0:
        raise ValueError("Training AST corpus/vocabulary is empty; adjust min_count using training data only")
    model.train(corpus, total_examples=model.corpus_count, epochs=settings["epochs"])
    model.save(str(output))
    return model, {"settings": settings, "fit_scope": "training APKs only",
                    "training_documents": int(model.corpus_count), "vocabulary_size": len(model.wv),
                    "gensim_version": version("gensim"), "deterministic_workers": settings["workers"] == 1,
                    "tokenizer": "DAD repr; discard quote/comma separators, preserve square brackets",
                    "training_paths": [str(Path(path)) for path in training_paths]}


def feature_graph(record, names, doc2vec, *, structural=None, infer_epochs=50, seed=42):
    methods, edges = sfcg(record, names)
    topology, topology_metadata = structural_features(len(methods), edges, structural)
    api_slots = {name: index for index, name in enumerate(names)}
    x = np.zeros((len(methods), FEATURE_DIM), dtype=np.float32)
    for index, method in enumerate(methods):
        if method["external"]:
            x[index, 0] = 1.
            slot = api_slots.get(api_name(method["id"]), API_SLOTS)
            x[index, 1 + 17 + AST_DIM + slot] = 1.
        else:
            flags = int(method["access_flags"])
            x[index, 1:18] = [bool(flags & bit) for bit in METHOD_FLAG_BITS]
            doc2vec.random.seed(_stable_hash(f"{seed}\0{record['apk_id']}\0{method['id']}"))
            vector = np.asarray(doc2vec.infer_vector(ast_tokens(method), epochs=infer_epochs), dtype=np.float32)
            if vector.shape != (AST_DIM,) or not np.isfinite(vector).all():
                raise ValueError("Malformed AST2Vec function vector")
            x[index, 18:218] = vector
    x[:, 620:630] = topology
    return {"x": x, "edge_index": edges}, {**topology_metadata,
            "nodes": len(methods), "edges": edges.shape[1],
            "function_ids": [method["id"] for method in methods]}


class GCN(nn.Module):
    """GCN normalization with directed source->target edges and self loops."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Linear(input_dim, output_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x, edge_index):
        n = x.shape[0]
        edge_index = edge_index[:, edge_index[0] != edge_index[1]]
        loops = torch.arange(n, device=x.device)
        source = torch.cat((edge_index[0], loops))
        target = torch.cat((edge_index[1], loops))
        degree = torch.bincount(target, minlength=n).to(x.dtype)
        inverse = degree.clamp_min(1).rsqrt()
        values = self.weight(x)
        output = values.new_zeros((n, values.shape[1]))
        output.index_add_(0, target, values[source] * (inverse[source] * inverse[target])[:, None])
        return output + self.bias


class AndroAnalyzer(nn.Module):
    """Three GCNs, concatenation, one SAGPool, mean/max readout, MLP."""
    def __init__(self, hidden_dim=256, pooling_ratio=.5, dropout=.5):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim < 2:
            raise ValueError("hidden_dim must be an integer >=2")
        if not math.isfinite(pooling_ratio) or not 0 < pooling_ratio <= 1:
            raise ValueError("pooling_ratio must lie in (0,1]")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0,1)")
        self.pooling_ratio = pooling_ratio
        self.convolutions = nn.ModuleList([GCN(FEATURE_DIM, hidden_dim),
                                           GCN(hidden_dim, hidden_dim), GCN(hidden_dim, hidden_dim)])
        self.score = GCN(3 * hidden_dim, 1)
        self.classifier = nn.Sequential(nn.Linear(6 * hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                         nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                                         nn.Linear(hidden_dim // 2, 2))

    def forward(self, batch):
        device = next(self.parameters()).device
        logits = []
        for graph in batch:
            x = torch.as_tensor(graph["x"], dtype=torch.float32, device=device)
            edges = torch.as_tensor(graph["edge_index"], dtype=torch.long, device=device)
            if x.ndim != 2 or x.shape[1] != FEATURE_DIM or x.shape[0] == 0:
                raise ValueError("Expected a nonempty N x 630 feature matrix")
            states = []
            for convolution in self.convolutions:
                x = F.relu(convolution(x, edges))
                states.append(x)
            merged = torch.cat(states, dim=1)
            scores = self.score(merged, edges).squeeze(-1)
            # Stable node-ID order makes equal-score ties reproducible.
            keep = torch.argsort(scores, descending=True, stable=True)[:max(1, math.ceil(len(scores) * self.pooling_ratio))]
            pooled = merged[keep] * scores[keep].tanh()[:, None]
            readout = torch.cat((pooled.mean(dim=0), pooled.max(dim=0).values))
            logits.append(self.classifier(readout))
        if not logits:
            raise ValueError("Empty AndroAnalyzer minibatch")
        return {"logits": torch.stack(logits)}


def train(dataset_path, split_path, output, config=None, inputs=None, seed=42):
    from .common import Experiment, fit_neural
    config = read_json(config) if isinstance(config, (str, Path)) else dict(config or {})
    if set(config) - {"representation", "model", "training"}:
        raise ValueError("AndroAnalyzer config sections are representation/model/training")
    representation = dict(config.get("representation", {}))
    if set(representation) - {"doc2vec", "structural", "require_401_apis"}:
        raise ValueError("Unknown AndroAnalyzer representation setting")
    context = Experiment(dataset_path, split_path, output, seed, inputs=inputs)
    names, taxonomy_metadata = load_taxonomy(context.inputs.get("taxonomy_path"),
                                            require_401=representation.get("require_401_apis", False))
    output = Path(output)
    raw_dir, features_dir = output / "androanalyzer_raw", output / "androanalyzer_features"
    raw_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    used = set(index for indices in context.groups.values() for index in indices)
    raw_paths, feature_paths, extraction_rows, feature_metadata = {}, {}, [], []
    preparation_started = time.perf_counter()

    def extract_record(index):
        if index not in used:
            raise ValueError("Feature request lies outside the fixed split")
        if index in raw_paths:
            return read_json(raw_paths[index])
        entry = context.dataset.entries[index]
        path = raw_dir / f"{index:08d}.json"
        try:
            record = extract_android_apk(context.load_apk(entry["apk_id"]), expected_sha256=entry["sha256"],
                                         include_ast=True, ast_sensitive_apis=names)
            record["dataset_apk_id"] = entry["apk_id"]
            record["label"] = entry["label"]
            write_json(path, record)
            raw_paths[index] = path
            status = {"apk_id": entry["apk_id"], "status": "ok",
                      "raw_sha256": sha256(path), "metadata": record["metadata"]}
            extraction_rows.append(status)
            with (output / "androanalyzer_extraction.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(status, ensure_ascii=False, allow_nan=False) + "\n")
            return record
        except Exception as error:
            extraction_rows.append({"apk_id": entry["apk_id"], "status": "failed", "error": str(error)})
            write_json(output / "androanalyzer_extraction.json", extraction_rows)
            raise
    # Held-out raw APKs are untouched during representation fitting. The common
    # trainer first requests test examples after its validation-based selection.
    for index in context.groups["train"]:
        context.load(extract_record, index, "train")
    training_paths = [raw_paths[index] for index in context.groups["train"]]
    ast_model, ast_metadata = fit_ast2vec(training_paths, names, output / "ast2vec.model",
                                         options=representation.get("doc2vec"), seed=seed)

    def load_example(index):
        if index not in feature_paths:
            record = extract_record(index)
            features, details = feature_graph(record, names, ast_model, structural=representation.get("structural"),
                                              infer_epochs=ast_metadata["settings"]["infer_epochs"], seed=seed)
            path = features_dir / f"{index:08d}.npz"
            np.savez_compressed(path, **features)
            details_path = path.with_suffix(".json")
            write_json(details_path, {"apk_id": context.dataset.entries[index]["apk_id"], **details})
            feature_paths[index] = path
            row = {"apk_id": context.dataset.entries[index]["apk_id"], "path": str(path),
                   "sha256": sha256(path), "details_path": str(details_path),
                   "details_sha256": sha256(details_path), "nodes": details["nodes"], "edges": details["edges"]}
            feature_metadata.append(row)
            with (output / "androanalyzer_features.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            return features
        with np.load(feature_paths[index], allow_pickle=False) as arrays:
            return {"x": arrays["x"], "edge_index": arrays["edge_index"]}

    for index in context.groups["train"]:
        context.load(load_example, index, "train")
    ast_metadata["training_preparation_seconds"] = time.perf_counter() - preparation_started
    ast_metadata["preparation_scope"] = "train APK extraction, Doc2Vec fitting and train feature generation"
    model_options = {"hidden_dim": 256, "pooling_ratio": .5, "dropout": .5, **config.get("model", {})}
    training = {"epochs": 300, "patience": 300, "batch_size": 32, "lr": .001, **config.get("training", {})}
    torch.manual_seed(seed)
    model = AndroAnalyzer(**model_options)
    metadata = {"method": "AndroAnalyzer", "paper_doi": "10.1109/TIFS.2024.3468891",
                "taxonomy": taxonomy_metadata, "ast2vec": ast_metadata, "model": model_options,
                "structural_settings": {**STRUCTURAL_DEFAULTS, **representation.get("structural", {})},
                "feature_dim": FEATURE_DIM, "method_flag_bits": list(METHOD_FLAG_BITS),
                "method_flag_encoding": "multi-hot Dalvik access bits; paper does not specify 17-slot ordering",
                "graph_profile": "directed SFCG including external APIs, full graph when no sensitive APIs",
                "ast_profile": "Androguard 4.1.x DAD DvMethod, not a Smali/opcode surrogate",
                "paper_unspecified_choices": ["Doc2Vec settings except dimension/epochs/workers",
                    "pooling ratio/dropout/MLP widths", "method-flag ordering", "structural metric parameters",
                    "square clustering uses undirected projection", "exact AST text tokenizer"],
                "common_protocol": "Doc2Vec fits training APKs only; validation selects neural checkpoint",
                "held_out_access": "frozen lazy transforms; test APK content first requested after checkpoint selection",
                "resource_scope": "Classifier epoch timing and GPU allocator peaks include cached training feature loading, tensor transfer, GCN/SAGPool/MLP forward-backward and Adam. They exclude DAD extraction, NetworkX statistics, Doc2Vec fitting/inference and validation/test transforms. Train representation preparation time is recorded separately; Doc2Vec is CPU-only.",
                "networkx_version": version("networkx")}
    write_json(output / "androanalyzer_representation.json", metadata)
    try:
        return fit_neural(context, model, load_example, training, metadata=metadata)
    finally:
        write_json(output / "androanalyzer_extraction.json", extraction_rows)
        write_json(output / "androanalyzer_features.json", feature_metadata)

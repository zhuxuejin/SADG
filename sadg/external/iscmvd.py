"""ISCMVD, explicitly adapted from Windows/x86 families to Android/Dalvik.

Reference: Mi et al., TIFS 2025, DOI 10.1109/TIFS.2025.3539937.
See docs/external_iscmvd.md for paper settings, ambiguities, and adaptations.
This module never substitutes SADG embeddings or a generic GCN for OpBERT-W.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, fields
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


DOI = "10.1109/TIFS.2025.3539937"
IMPLEMENTATION_ID = "iscmvd-dalvik-adaptation-v2"
SPECIAL = ("[PAD]", "[CLS]", "[MASK]", "[UNK]")


@dataclass
class RepresentationOptions:
    # The paper specifies 12 layers, 768 input dimensions, and SGD; the
    # following MLM schedule and sequence window are disclosed choices.
    mlm_epochs: int = 5
    mlm_lr: float = 0.001
    mlm_batch_size: int = 16
    max_sequence_length: int = 256
    mask_fraction: float = 0.15
    opcode_coverage: float = 0.993
    whitening_dim: int = 128
    whitening_epsilon: float = 1e-8
    gradient_clip: float = 1.0


@dataclass
class ModelOptions:
    local_depth: int = 5
    neighbors: int = 10
    chebyshev_order: int = 5
    hidden_dim: int = 128
    pooling_ratio: float = 0.5
    dropout: float = 0.2
    kde_bandwidth: float = 1.0
    kde_alpha: float = 0.1
    initial_local_weight: float = 0.5
    # Eq. (17) does not constrain its update to [0,1]. This explicit guard
    # prevents a negative global mixture weight when negative log density > 1.
    clamp_mixture: bool = True


def _options(cls, values):
    values = {} if values is None else dict(values)
    extra = set(values) - {f.name for f in fields(cls)}
    if extra:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(extra)}")
    obj = cls(**values)
    if isinstance(obj, RepresentationOptions):
        for key in ("mlm_epochs", "mlm_batch_size", "whitening_dim"):
            if type(getattr(obj, key)) is not int or getattr(obj, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(obj.max_sequence_length) is not int or obj.max_sequence_length < 2:
            raise ValueError("max_sequence_length includes CLS and must be >= 2")
        for key in ("mlm_lr", "whitening_epsilon", "gradient_clip"):
            if not math.isfinite(getattr(obj, key)) or getattr(obj, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 < obj.mask_fraction <= 1 or not 0 < obj.opcode_coverage <= 1:
            raise ValueError("mask_fraction/opcode_coverage must be in (0,1]")
    else:
        for key in ("local_depth", "neighbors", "chebyshev_order", "hidden_dim"):
            if type(getattr(obj, key)) is not int or getattr(obj, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 < obj.pooling_ratio <= 1 or not 0 <= obj.dropout < 1:
            raise ValueError("Invalid pooling_ratio/dropout")
        if not math.isfinite(obj.kde_bandwidth) or obj.kde_bandwidth <= 0:
            raise ValueError("kde_bandwidth must be finite and positive")
        if not 0 <= obj.kde_alpha <= 1 or not 0 <= obj.initial_local_weight <= 1:
            raise ValueError("KDE alpha and initial mixture must be in [0,1]")
        if type(obj.clamp_mixture) is not bool:
            raise ValueError("clamp_mixture must be a boolean")
    return obj


@dataclass
class InstructionCFG:
    apk_id: str
    sequences: list[list[str]]
    edges: np.ndarray
    flow_audit: dict | None = None


def _opcode(line):
    words = line.strip().split()
    if not words:
        raise ValueError("An instruction cannot be empty")
    return words[0].lower()


def integrated_cfg(graph) -> InstructionCFG:
    """Recover block-level, context-insensitive ICFG using audited call sites.

    Input CFG edges have no normal/exception kinds. Split after invokes and
    conservatively copy each original block out-edge to every split segment,
    so an early invoke does not lose possible exception flow. This can add
    premature normal branches, and is explicitly an over-approximation.

    Only generated intra-block sequential edges are definite normal return
    continuations. Original untyped out-edges NEVER become callee-return
    targets; in particular a block-end call is not linked back to a guessed
    normal successor or catch handler. Its original bypass edges remain.
    """
    if graph.call_sites is None:
        raise ValueError(f"{graph.apk_id}: ISCMVD needs call_sites; rebuild the raw graph audit")
    if any(f.raw_blocks is None for f in graph.functions):
        raise ValueError(f"{graph.apk_id}: ISCMVD needs raw_blocks, not hashed token IDs")
    sequences, links = [], set()
    entries, instruction_nodes, return_nodes = {}, {}, {}
    continuations = {}
    original_edge_count = expanded_edge_count = split_block_count = 0
    for function in graph.functions:
        first, block_segments, by_instruction, returns = {}, {}, {}, []
        position = 0
        for block_index, block in enumerate(function.raw_blocks):
            chunks, pending = [], []
            for instruction in block:
                op = _opcode(instruction)
                pending.append((position, op))
                position += 1
                if op.startswith("invoke-"):
                    chunks.append(pending)
                    pending = []
            if pending or not chunks:
                chunks.append(pending)
            node_ids = []
            for chunk in chunks:
                node_id = len(sequences)
                sequences.append([op for _, op in chunk] or ["nop"])
                node_ids.append(node_id)
                by_instruction.update((number, node_id) for number, _ in chunk)
                if chunk and chunk[-1][1].startswith("return"):
                    returns.append(node_id)
            first[block_index], block_segments[block_index] = node_ids[0], node_ids
            split_block_count += len(node_ids) > 1
            for source, following in zip(node_ids, node_ids[1:]):
                links.add((source, following))
                continuations.setdefault(source, set()).add(following)
        for src, dst in function.edges.tolist():
            original_edge_count += 1
            for segment in block_segments[src]:
                links.add((segment, first[dst]))
                expanded_edge_count += 1
        entries[function.function_id] = first[0]
        instruction_nodes[function.function_id] = by_instruction
        return_nodes[function.function_id] = returns
    call_edges, definite_returns = set(), set()
    calls_without_continuation = 0
    for site in graph.call_sites:
        source = instruction_nodes[site["source"]][site["instruction_index"]]
        if site["resolutions"] and source not in continuations:
            calls_without_continuation += 1
        for resolution in site["resolutions"]:
            target = resolution["target"]
            call_edges.add((source, entries[target]))
            for returned in return_nodes[target]:
                definite_returns.update((returned, dst) for dst in continuations.get(source, ()))
    links.update(call_edges)
    links.update(definite_returns)
    audit = {
        "policy": "untyped CFG over-approximation; return links only to generated intra-block continuations",
        "typed_edges_available": False,
        "original_cfg_edges": original_edge_count,
        "expanded_original_edges": expanded_edge_count,
        "split_original_blocks": split_block_count,
        "generated_intrablock_continuations": sum(map(len, continuations.values())),
        "interprocedural_call_edges": len(call_edges),
        "definite_return_edges": len(definite_returns),
        "resolved_calls_without_definite_continuation": calls_without_continuation,
    }
    return InstructionCFG(graph.apk_id, sequences, np.asarray(sorted(links), dtype=np.int64).reshape(-1, 2), audit)


def translate_opcode(opcode: str, overrides=None) -> str:
    """Dalvik semantic expansion; x86 Table I is not applied to Dalvik names."""
    if overrides and opcode in overrides:
        return overrides[opcode]
    base = opcode.split("/")[0]
    exact = {
        "nop": "no operation", "array-length": "array length", "throw": "throw exception",
        "check-cast": "check object type cast", "instance-of": "test object instance type",
        "new-instance": "allocate object instance", "new-array": "allocate new array",
        "filled-new-array": "allocate initialize array", "fill-array-data": "fill array data",
        "packed-switch": "switch contiguous integer cases", "sparse-switch": "switch sparse integer cases",
        "monitor-enter": "acquire object monitor lock", "monitor-exit": "release object monitor lock",
        "move-exception": "move caught exception", "move-result": "move method return result",
        "move-result-wide": "move wide method return result", "move-result-object": "move object method return result",
    }
    if base in exact:
        return exact[base]
    stem, _, suffix = base.partition("-")
    stems = {
        "move": "move value", "const": "load constant", "return": "return from method",
        "goto": "unconditional jump", "invoke": "invoke method", "if": "conditional jump",
        "aget": "load array element", "aput": "store array element", "iget": "load instance field",
        "iput": "store instance field", "sget": "load static field", "sput": "store static field",
        "add": "add", "sub": "subtract", "rsub": "reverse subtract", "mul": "multiply",
        "div": "divide", "rem": "remainder", "neg": "negate", "not": "bitwise complement",
        "and": "bitwise and", "or": "bitwise or", "xor": "bitwise exclusive or",
        "shl": "shift left", "shr": "arithmetic shift right", "ushr": "logical shift right",
        "cmp": "compare", "cmpl": "compare NaN less", "cmpg": "compare NaN greater",
        "int": "convert integer", "long": "convert long integer", "float": "convert float",
        "double": "convert double", "packed": "packed payload", "sparse": "sparse payload",
    }
    description = stems.get(stem, "operation " + stem)
    return (description + " " + suffix.replace("-", " ")).strip()


def opcode_vocabulary(counts, coverage=0.993):
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    total, covered, selected = sum(counts.values()), 0, []
    if total == 0:
        raise ValueError("No training opcode corpus")
    for opcode, count in ordered:
        selected.append(opcode)
        covered += count
        if covered >= coverage * total:
            break
    return list(SPECIAL) + selected


class OpBERT(nn.Module):
    """12-layer CodeBERT-initialized opcode encoder with sinusoidal positions."""
    def __init__(self, encoder, initial_embeddings):
        super().__init__()
        self.encoder = encoder
        self.embedding = nn.Embedding.from_pretrained(initial_embeddings, freeze=False, padding_idx=0)
        self.mlm_bias = nn.Parameter(torch.zeros(len(initial_embeddings)))

    def forward(self, tokens):
        hidden = self.embedding(tokens)
        length, dim = hidden.shape[1:]
        positions = torch.arange(length, device=hidden.device, dtype=hidden.dtype)[:, None]
        frequency = torch.exp(torch.arange(0, dim, 2, device=hidden.device, dtype=hidden.dtype) * (-math.log(10000) / dim))
        positional = torch.zeros(length, dim, device=hidden.device, dtype=hidden.dtype)
        positional[:, 0::2] = torch.sin(positions * frequency)
        positional[:, 1::2] = torch.cos(positions * frequency[:dim // 2])
        hidden = hidden + positional
        attention_mask = (tokens == 0)[:, None, None, :].to(hidden.dtype) * -10000.0
        return self.encoder(hidden_states=hidden, attention_mask=attention_mask, return_dict=True).last_hidden_state

    def mlm(self, tokens):
        return F.linear(self(tokens), self.embedding.weight, self.mlm_bias)


def initialize_opbert(codebert_dir, vocabulary, translations):
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("ISCMVD needs transformers and a local microsoft/codebert-base snapshot") from exc
    local = Path(codebert_dir).resolve()
    if not local.is_dir():
        raise FileNotFoundError("inputs.codebert_dir must be a local CodeBERT model/tokenizer directory")
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True, trust_remote_code=False)
    base = AutoModel.from_pretrained(local, local_files_only=True, trust_remote_code=False, attn_implementation="eager")
    if (base.config.model_type != "roberta" or base.config.hidden_size != 768
            or base.config.num_hidden_layers != 12):
        raise ValueError("Expected the 12-layer, 768-dimensional CodeBERT base RoBERTa architecture")
    base.eval()
    with torch.no_grad():
        special_ids = [tokenizer.pad_token_id, tokenizer.cls_token_id, tokenizer.mask_token_id, tokenizer.unk_token_id]
        if any(i is None for i in special_ids):
            raise ValueError("CodeBERT tokenizer is missing required special tokens")
        vectors = [base.embeddings.word_embeddings(torch.tensor(special_ids)).detach()]
        for start in range(4, len(vocabulary), 32):
            phrases = [translations[op] for op in vocabulary[start:start + 32]]
            encoded = tokenizer(phrases, padding=True, truncation=False, return_tensors="pt")
            if encoded["input_ids"].shape[1] > base.config.max_position_embeddings - 2:
                raise ValueError("Opcode semantic expansion exceeds CodeBERT capacity")
            vectors.append(base(**encoded).last_hidden_state[:, 0].detach())
        initial = torch.cat(vectors)
        initial[0].zero_()
    config = base.config.to_dict()
    model = OpBERT(base.encoder, initial)
    del base
    return model, config


def load_opbert_artifact(path):
    """Restore the frozen preprocessing model without reopening CodeBERT assets."""
    from transformers import RobertaConfig
    from transformers.models.roberta.modeling_roberta import RobertaEncoder
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("implementation_id") != IMPLEMENTATION_ID:
        raise ValueError("Incompatible ISCMVD representation artifact")
    config = RobertaConfig.from_dict(artifact["base_config"])
    config._attn_implementation = "eager"
    model = OpBERT(RobertaEncoder(config), torch.zeros(len(artifact["vocabulary"]), config.hidden_size))
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.eval(), artifact["vocabulary"], _options(RepresentationOptions, artifact["options"])


def masked_tokens(tokens, vocabulary_size, fraction, generator):
    """Choose non-special targets; selected positions use the paper's 80/10/10."""
    eligible = tokens >= 3  # UNK is a real rare-opcode target; CLS/PAD/MASK are not.
    selected = (torch.rand(tokens.shape, generator=generator) < fraction) & eligible
    for row in range(len(tokens)):
        positions = torch.where(eligible[row])[0]
        if len(positions) and not selected[row].any():
            selected[row, positions[torch.randint(len(positions), (1,), generator=generator).item()]] = True
    labels = tokens.clone()
    labels[~selected] = -100
    corrupted = tokens.clone()
    coin = torch.rand(tokens.shape, generator=generator)
    corrupted[selected & (coin < 0.8)] = 2
    random_mask = selected & (coin >= 0.8) & (coin < 0.9)
    replacements = torch.randint(3, vocabulary_size, tokens.shape, generator=generator)
    corrupted[random_mask] = replacements[random_mask]
    return corrupted, labels


def whiten_graph(vectors, dimension, epsilon=1e-8):
    """Algorithm 1 lines 13-18: whiten each graph, without corpus/test fitting.

    Keep nondegenerate SVD directions only and zero-pad to the requested width.
    A one-node or constant graph correctly has zero centered representation.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) == 0 or not np.isfinite(matrix).all():
        raise ValueError("Whitening needs a finite nonempty node-feature matrix")
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    variance = singular ** 2 / len(matrix)
    keep = np.flatnonzero(variance > epsilon)[:dimension]
    result = np.zeros((len(matrix), dimension), dtype=np.float32)
    if len(keep):
        result[:, :len(keep)] = (centered @ right[keep].T / np.sqrt(variance[keep])).astype(np.float32)
    return result


def _batches(corpus, offsets, batch_size, order):
    with Path(corpus).open("rb") as handle:
        for start in range(0, len(order), batch_size):
            rows = []
            for row_id in order[start:start + batch_size]:
                handle.seek(offsets[row_id])
                rows.append([1] + json.loads(handle.readline()))
            tokens = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
            for i, row in enumerate(rows):
                tokens[i, :len(row)] = torch.tensor(row)
            yield tokens


def train_representation(context, options, inputs, device, seed):
    from ..resources import start_epoch_resources, finish_epoch_resources, summarize_training_resources
    folder = Path(context.output) / "iscmvd_representation"
    folder.mkdir(parents=True, exist_ok=True)
    override = {}
    if inputs.get("opcode_map"):
        override = json.loads(Path(inputs["opcode_map"]).read_text(encoding="utf-8-sig"))
        if not isinstance(override, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v.strip() for k, v in override.items()):
            raise ValueError("opcode_map must map opcode strings to nonempty semantic descriptions")
    counts = Counter()
    for index in context.groups["train"]:
        cfg = integrated_cfg(context.dataset[index])
        counts.update(op for sequence in cfg.sequences for op in sequence)
    vocabulary = opcode_vocabulary(counts, options.opcode_coverage)
    lookup = {word: i for i, word in enumerate(vocabulary)}
    translations = {op: translate_opcode(op, override) for op in counts}
    corpus = folder / "training_opcode_windows.jsonl"
    offsets = []
    with corpus.open("wb") as handle:
        for index in context.groups["train"]:
            cfg = integrated_cfg(context.dataset[index])
            for sequence in cfg.sequences:
                ids = [lookup.get(op, 3) for op in sequence]
                for start in range(0, len(ids), options.max_sequence_length - 1):
                    offsets.append(handle.tell())
                    handle.write((json.dumps(ids[start:start + options.max_sequence_length - 1]) + "\n").encode("utf-8"))
    if not offsets:
        raise ValueError("No train-only opcode windows")
    model, base_config = initialize_opbert(inputs["codebert_dir"], vocabulary, translations)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=options.mlm_lr)
    generator = torch.Generator().manual_seed(seed)
    shuffle = random.Random(seed)
    history = []
    for epoch in range(options.mlm_epochs):
        order = list(range(len(offsets)))
        shuffle.shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = start_epoch_resources(device)
        summed_loss, target_count = 0.0, 0
        for tokens in _batches(corpus, offsets, options.mlm_batch_size, order):
            corrupted, target = masked_tokens(tokens, len(vocabulary), options.mask_fraction, generator)
            corrupted, target = corrupted.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model.mlm(corrupted)
            loss = F.cross_entropy(scores.reshape(-1, len(vocabulary)), target.reshape(-1), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), options.gradient_clip)
            optimizer.step()
            count = int((target != -100).sum().item())
            summed_loss += float(loss.detach()) * count
            target_count += count
            del loss, scores, corrupted, target, tokens
        resource = finish_epoch_resources(device, started)
        history.append({"epoch": epoch + 1, "mlm_loss": summed_loss / target_count, **resource})
        optimizer.zero_grad(set_to_none=True)
    summary = summarize_training_resources(history, device)
    summary["measurement"]["timing_scope"] = "MLM opcode-window batches, forward/backward, clipping and SGD; excludes corpus/CodeBERT initialization and graph classification"
    model.cpu().eval()
    del optimizer
    gc.collect()
    artifact = {"vocabulary": vocabulary, "translations": translations, "options": asdict(options),
                "base_config": base_config, "state_dict": model.state_dict(), "implementation_id": IMPLEMENTATION_ID}
    torch.save(artifact, folder / "opbert.pt")
    metadata = {"implementation_id": IMPLEMENTATION_ID, "paper_doi": DOI, "fit_scope": "train only",
                "training_apk_ids": [context.dataset.entries[i]["apk_id"] for i in context.groups["train"]],
                "vocabulary": vocabulary, "translations": translations, "options": asdict(options),
                "opcode_counts": dict(sorted(counts.items())), "windows": len(offsets),
                "codebert_dir": str(Path(inputs["codebert_dir"]).resolve()),
                "pretraining_resources": summary, "history": history}
    metadata["codebert_files_sha256"] = _hash_model_files(inputs["codebert_dir"])
    (folder / "provenance.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return model, vocabulary, metadata


def _hash_model_files(directory):
    hashes = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in {".json", ".txt", ".model", ".bin", ".safetensors"}:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    return hashes


def normalized_graph(edges, nodes):
    """Symmetrize for a real normalized Laplacian; keep ICFG audit separately."""
    from scipy import sparse
    from scipy.sparse.linalg import eigsh
    pairs = {(int(a), int(b)) for a, b in edges if a != b}
    pairs |= {(b, a) for a, b in pairs}
    pairs = sorted(pairs)
    index = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    adjacency = sparse.csr_matrix((np.ones(len(pairs)), (index[:, 0], index[:, 1])), shape=(nodes, nodes))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.zeros(nodes, dtype=np.float64)
    inv[degree > 0] = degree[degree > 0] ** -0.5
    normalized = sparse.diags(inv) @ adjacency @ sparse.diags(inv)
    laplacian = sparse.eye(nodes, format="csr") - normalized
    if nodes <= 2:
        maximum = float(np.linalg.eigvalsh(laplacian.toarray()).max())
    else:
        # Explicit deterministic v0, independent of model RNG and held-out data.
        v0 = np.random.default_rng(0).normal(size=nodes)
        maximum = float(eigsh(laplacian, k=1, which="LA", return_eigenvectors=False, v0=v0)[0])
    weights = inv[index[:, 0]] * inv[index[:, 1]]
    loops = np.arange(nodes)
    pool_edges = np.concatenate([index, np.column_stack((loops, loops))])
    pool_degree = degree + 1.0
    pool_weights = 1 / np.sqrt(pool_degree[pool_edges[:, 0]] * pool_degree[pool_edges[:, 1]])
    return index, weights.astype(np.float32), max(maximum, 1e-8), pool_edges, pool_weights.astype(np.float32)


def encode_graph(cfg, opbert, vocabulary, options):
    lookup = {word: i for i, word in enumerate(vocabulary)}
    encoded = []
    opbert.eval()
    with torch.no_grad():
        for sequence in cfg.sequences:
            windows, lengths = [], []
            for start in range(0, len(sequence), options.max_sequence_length - 1):
                window = sequence[start:start + options.max_sequence_length - 1]
                windows.append([1] + [lookup.get(op, 3) for op in window])
                lengths.append(len(window))
            # Bound inference batches even for unusually long basic blocks.
            vectors = []
            for start in range(0, len(windows), options.mlm_batch_size):
                rows = windows[start:start + options.mlm_batch_size]
                tokens = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
                for i, row in enumerate(rows):
                    tokens[i, :len(row)] = torch.tensor(row)
                device = next(opbert.parameters()).device
                vectors.append(opbert(tokens.to(device))[:, 0].cpu().numpy())
            encoded.append(np.average(np.concatenate(vectors), axis=0, weights=lengths))
    features = whiten_graph(np.asarray(encoded), options.whitening_dim, options.whitening_epsilon)
    edges, weights, maximum, pool_edges, pool_weights = normalized_graph(cfg.edges, len(features))
    return {"x": torch.from_numpy(features), "edges": torch.from_numpy(edges.T.copy()),
            "weights": torch.from_numpy(weights), "lambda_max": maximum,
            "directed_edges": torch.from_numpy(cfg.edges.T.copy()),
            "icfg_flow_audit": cfg.flow_audit,
            "pool_edges": torch.from_numpy(pool_edges.T.copy()), "pool_weights": torch.from_numpy(pool_weights),
            "apk_id": cfg.apk_id}


def _adjacency_product(x, edges, weights):
    matrix = torch.sparse_coo_tensor(edges, weights, (len(x), len(x))).coalesce()
    return torch.sparse.mm(matrix, x)


class LocalEncoder(nn.Module):
    def __init__(self, width, options):
        super().__init__()
        self.options = options
        self.lstm = nn.ModuleList()
        self.merge = nn.ModuleList()
        for layer in range(options.local_depth):
            incoming = width if layer == 0 else options.hidden_dim
            self.lstm.append(nn.LSTM(incoming, options.hidden_dim, batch_first=True))
            self.merge.append(nn.Linear(incoming + options.hidden_dim, options.hidden_dim))

    def forward(self, x, neighbor_lists):
        for lstm, merge in zip(self.lstm, self.merge):
            # Sampling is repeated per layer, as in Algorithm 2. Evaluation
            # uses stable sorted neighbors to avoid stochastic thresholds.
            selected, lengths = [], []
            for neighbors in neighbor_lists:
                if len(neighbors) > self.options.neighbors:
                    if self.training:
                        order = torch.randperm(len(neighbors))[:self.options.neighbors].tolist()
                        neighbors = [neighbors[i] for i in order]
                    else:
                        neighbors = neighbors[:self.options.neighbors]
                selected.append(neighbors)
                lengths.append(len(neighbors))
            width = max(max(lengths, default=0), 1)
            indices = torch.zeros(len(x), width, dtype=torch.long, device=x.device)
            for i, neighbors in enumerate(selected):
                if neighbors:
                    indices[i, :len(neighbors)] = torch.tensor(neighbors, device=x.device)
            values = x[indices]
            packed = nn.utils.rnn.pack_padded_sequence(values, torch.tensor([max(n, 1) for n in lengths]), batch_first=True, enforce_sorted=False)
            _, (hidden, _) = lstm(packed)
            aggregated = hidden[0]
            nonempty = torch.tensor([n > 0 for n in lengths], device=x.device)[:, None]
            aggregated = aggregated * nonempty
            x = F.relu(merge(torch.cat((x, aggregated), dim=1)))
        return x


class ISCMVD(nn.Module):
    def __init__(self, input_dim=128, options=None):
        super().__init__()
        self.options = _options(ModelOptions, options)
        self.local = LocalEncoder(input_dim, self.options)
        # Eq. (12) uses degrees 0..KG inclusive. Eq. (10) uses KG-1;
        # this explicit interpretation is recorded in the documentation.
        self.chebyshev = nn.Parameter(torch.empty(self.options.chebyshev_order + 1))
        nn.init.uniform_(self.chebyshev, -1 / math.sqrt(len(self.chebyshev)), 1 / math.sqrt(len(self.chebyshev)))
        self.global_projection = (nn.Identity() if input_dim == self.options.hidden_dim
                                  else nn.Linear(input_dim, self.options.hidden_dim, bias=False))
        self.attention = nn.Linear(self.options.hidden_dim, 1, bias=False)
        self.classifier = nn.Sequential(nn.Linear(self.options.hidden_dim * 2, self.options.hidden_dim), nn.ReLU(),
                                        nn.Dropout(self.options.dropout), nn.Linear(self.options.hidden_dim, max(self.options.hidden_dim // 2, 1)),
                                        nn.ReLU(), nn.Dropout(self.options.dropout), nn.Linear(max(self.options.hidden_dim // 2, 1), 2))
        self.register_buffer("local_weight", torch.tensor(self.options.initial_local_weight))

    def _graph(self, graph):
        device = next(self.parameters()).device
        x = graph["x"].to(device)
        edges, weights = graph["edges"].to(device), graph["weights"].to(device)
        neighbor_lists = [[] for _ in range(len(x))]
        for source, target in graph["edges"].T.tolist():
            neighbor_lists[source].append(target)
        for row in neighbor_lists:
            row.sort()
        local = self.local(x, neighbor_lists)
        scale = 2.0 / graph["lambda_max"]
        def laplacian(value):
            return (scale - 1.0) * value - scale * _adjacency_product(value, edges, weights)
        previous, current = x, laplacian(x)
        global_features = self.chebyshev[0] * previous + self.chebyshev[1] * current
        for order in range(2, self.options.chebyshev_order + 1):
            following = 2 * laplacian(current) - previous
            global_features = global_features + self.chebyshev[order] * following
            previous, current = current, following
        global_features = self.global_projection(global_features)
        mixture = self.local_weight * local + (1 - self.local_weight) * global_features
        pooled_input = _adjacency_product(mixture, graph["pool_edges"].to(device), graph["pool_weights"].to(device))
        scores = torch.tanh(self.attention(pooled_input).squeeze(1))
        count = max(1, math.ceil(self.options.pooling_ratio * len(x)))
        # Stable ties resolve by node index; no labels enter this readout.
        selected = torch.argsort(scores, descending=True, stable=True)[:count]
        kept = mixture[selected] * scores[selected, None]
        return torch.cat((kept.mean(dim=0), kept.max(dim=0).values))

    def forward(self, batch):
        embeddings = torch.stack([self._graph(graph) for graph in batch])
        return {"logits": self.classifier(embeddings), "graph_embedding": embeddings}

    @torch.no_grad()
    def after_batch(self, result, labels):
        if not self.training:
            return
        embedding = result["graph_embedding"].detach()
        bandwidth = self.options.kde_bandwidth
        distance = torch.cdist(embedding, embedding).square()
        log_kernel = -0.5 * distance / (bandwidth ** 2) - 0.5 * math.log(2 * math.pi)
        same = labels[:, None] == labels[None, :]
        # Include i=j as printed in Eq. (18); one-class/singleton batches are
        # well-defined. C is the binary class in this Android task adaptation.
        log_density = torch.logsumexp(log_kernel.masked_fill(~same, -torch.inf), dim=1)
        log_density -= same.sum(dim=1).to(embedding.dtype).log() + math.log(bandwidth)
        sparsity = -log_density.mean()
        value = self.options.kde_alpha * sparsity + (1 - self.options.kde_alpha) * self.local_weight
        if self.options.clamp_mixture:
            value = value.clamp(0, 1)
        if not torch.isfinite(value):
            raise FloatingPointError("ISCMVD KDE mixture became nonfinite")
        self.local_weight.copy_(value)


def train(dataset_path, split_path, output, config=None, inputs=None, seed=42):
    from .common import Experiment, fit_neural, load_spec
    config, inputs = load_spec(config), load_spec(inputs, paths=True)
    if set(config) - {"representation", "model", "training"}:
        raise ValueError("ISCMVD config uses representation, model, and training sections")
    if not inputs.get("codebert_dir"):
        raise ValueError("ISCMVD requires inputs.codebert_dir: local CodeBERT base weights and tokenizer; no random/hash fallback")
    representation = _options(RepresentationOptions, config.get("representation"))
    model_options = _options(ModelOptions, config.get("model"))
    training = {"epochs": 100, "patience": 10, "batch_size": 16, "lr": 0.003,
                "weight_decay": 0.0, "device": "cpu", "threads": 1,
                "deterministic": True, "gradient_clip": 1.0, "optimizer": "adam", **config.get("training", {})}
    allowed_training = {"epochs", "patience", "batch_size", "lr", "weight_decay", "device",
                        "threads", "deterministic", "gradient_clip", "scheduler_gamma", "optimizer"}
    if set(training) - allowed_training:
        raise ValueError(f"Unknown training options: {sorted(set(training) - allowed_training)}")
    for key in ("epochs", "patience", "batch_size", "threads"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "gradient_clip", "scheduler_gamma"):
        value = training.get(key, 1.0)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if type(training["deterministic"]) is not bool:
        raise ValueError("deterministic must be a boolean")
    if training["optimizer"] not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    choice = training["device"]
    device = torch.device("cuda" if choice == "auto" and torch.cuda.is_available()
                          else "cpu" if choice == "auto" else choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested for ISCMVD but unavailable")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(training["threads"])
    torch.use_deterministic_algorithms(training["deterministic"])
    context = Experiment(dataset_path, split_path, output, seed, inputs=inputs)
    started = time.perf_counter()
    opbert, vocabulary, provenance = train_representation(context, representation, inputs, device, seed)
    provenance["representation_preparation_seconds"] = time.perf_counter() - started
    cache = Path(output) / "iscmvd_features"
    cache.mkdir(parents=True, exist_ok=True)
    created = set()
    def load_example(index):
        # Only this run's created files are reused; stale caches cannot bypass
        # graph validation or silently mix different pretraining checkpoints.
        path = cache / f"graph_{index}.pt"
        if index not in created:
            feature = encode_graph(integrated_cfg(context.dataset[index]), opbert, vocabulary, representation)
            torch.save(feature, path)
            created.add(index)
            return feature
        return torch.load(path, map_location="cpu", weights_only=True)
    # Separate mandatory train-graph representation extraction from measured
    # classifier epochs. Validation is transformed lazily using frozen OpBERT;
    # test content is first touched by fit_neural after checkpoint selection.
    feature_started = time.perf_counter()
    for index in context.groups["train"]:
        context.load(load_example, index, "train")
    provenance["training_feature_preparation_seconds"] = time.perf_counter() - feature_started
    model = ISCMVD(representation.whitening_dim, asdict(model_options))
    metadata = {"method": "ISCMVD", "implementation_id": IMPLEMENTATION_ID, "paper_doi": DOI,
                "adaptation": "Windows x86 family identification -> Dalvik ICFG binary detection; not an original-platform reproduction",
                "representation": provenance, "model_options": asdict(model_options),
                "documentation": "docs/external_iscmvd.md", "resource_scope": "classifier epochs load prepared training graph features; train-only OpBERT MLM and training feature extraction are measured separately; validation/test use frozen lazy transforms"}
    return fit_neural(context, model, load_example, training, metadata=metadata)

"""CorDroid: contextual sensitive FCG/GCN + opcode Markov/EfficientNet-B2.

Independent paper-guided implementation of TIFS 2023, DOI 3302509. The paper
does not publish its 420-API list, Fun2vec settings, GCN widths, or optimizer
settings. Required resources and the explicit choices below are recorded.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .appdna import APKRecordCache, _check_keys, _device, _prediction_rows, _seed, full_graph


PAPER = "https://doi.org/10.1109/TIFS.2023.3302509"


def load_sensitive_apis(path, expected_count=420):
    """Read an explicit, already crypto-filtered API taxonomy, never invent it.

    JSON: {"apis": [full Dalvik signatures], "source": "..."}; or UTF-8
    text with one full signature per line (# comments permitted). A 420-item
    count is a structural check, not a claim of equivalence to the authors' list.
    """
    path = Path(path)
    content = path.read_bytes()
    text = content.decode("utf-8-sig")
    source = None
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        items = obj.get("apis") if isinstance(obj, dict) else obj
        source = obj.get("source") if isinstance(obj, dict) else None
    else:
        items = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not isinstance(items, list) or not items:
        raise ValueError("Sensitive API resource must contain a nonempty signature list")
    if any(not isinstance(item, str) or ";->" not in item or "(" not in item or ")" not in item for item in items):
        raise ValueError("CorDroid sensitive APIs require complete Dalvik signatures, not wildcards or package prefixes")
    normalized = ["".join(item.split()) for item in items]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate CorDroid sensitive API signatures")
    if expected_count is not None and len(normalized) != expected_count:
        raise ValueError(f"Expected {expected_count} sensitive APIs, found {len(normalized)}; explicitly configure a different taxonomy size if intentional")
    return set(normalized), {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest(),
                             "count": len(normalized), "source": source,
                             "identity_with_authors_taxonomy_verified": False,
                             "requirement": "The supplied taxonomy must exclude encryption/decryption APIs as in paper Section IV-B"}


def opcode_markov(opcodes) -> np.ndarray:
    """Instruc2mat Eq. (1): remove nop (0x00), count adjacent byte opcodes.

    The extractor's DEX/class/method order is preserved, including method
    boundaries. Zero-outdegree rows remain zero; no smoothing is added.
    """
    values = list(opcodes)
    if any(type(value) is not int or not 0 <= value <= 255 for value in values):
        raise ValueError("OMM requires real 8-bit Dalvik opcode values")
    values = np.asarray([value for value in values if value != 0], dtype=np.int64)
    counts = np.zeros((256, 256), dtype=np.float64)
    if len(values) > 1:
        np.add.at(counts, (values[:-1], values[1:]), 1)
    denominators = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, denominators, out=np.zeros_like(counts), where=denominators != 0).astype(np.float32)


def sensitive_subgraph(record: dict, sensitive: set[str], policy="ancestors") -> dict:
    """Retain sensitive APIs and their caller context (explicit pruning choice).

    Section IV-B says to remove unrelated functions but does not define a graph
    algorithm. 'ancestors' keeps every caller path to a selected API. 'incident'
    instead keeps selected APIs and their direct callers. Neither is silently
    presented as an author-published algorithm.
    """
    if policy not in {"ancestors", "incident"}:
        raise ValueError("CorDroid sfcg_policy must be ancestors or incident")
    methods, edges = full_graph(record)
    predecessors = defaultdict(set)
    for source, targets in edges.items():
        for target in targets:
            predecessors[target].add(source)
    seeds = {name for name in methods if "".join(name.split()) in sensitive}
    kept = set(seeds)
    pending = deque(sorted(seeds))
    while pending:
        target = pending.popleft()
        for source in sorted(predecessors[target]):
            if source not in kept:
                kept.add(source)
                if policy == "ancestors":
                    pending.append(source)
    nodes = sorted(kept)
    positions = {name: index for index, name in enumerate(nodes)}
    pairs = [(positions[source], positions[target]) for source in nodes for target in sorted(edges[source]) if target in positions]
    return {"nodes": nodes, "edges": np.asarray(pairs, dtype=np.int64).reshape(-1, 2), "sensitive_nodes": len(seeds)}


class ContextEmbedding(nn.Module):
    """Skip-gram negative sampling on full-FCG caller/callee contexts."""
    def __init__(self, vocabulary_size, dimension):
        super().__init__()
        self.center = nn.Embedding(vocabulary_size, dimension, padding_idx=0)
        self.context = nn.Embedding(vocabulary_size, dimension, padding_idx=0)
        nn.init.uniform_(self.center.weight, -.5 / dimension, .5 / dimension)
        nn.init.zeros_(self.context.weight)
        with torch.no_grad():
            self.center.weight[0].zero_()

    def loss(self, centers, contexts, negatives):
        center = self.center(centers)
        positive = (center * self.context(contexts)).sum(-1)
        negative = torch.einsum("bd,bkd->bk", center, self.context(negatives))
        return -(F.logsigmoid(positive) + F.logsigmoid(-negative).sum(-1)).mean()


def fit_context_embeddings(records, options, seed, device):
    """Fit train-only call contexts, streaming APKs; ID 0 is a zero OOV vector.

    ``records`` is a callable returning a fresh iterator each pass. The complete
    dataset's call pairs are never accumulated in RAM.
    """
    from ..resources import start_epoch_resources, finish_epoch_resources
    if not callable(records):
        raise ValueError("Context corpus must be a callable producing a fresh training-record iterator")
    frequencies = Counter()
    for record in records():
        _, calls = full_graph(record)
        for source, targets in calls.items():
            for target in sorted(targets):
                frequencies[source] += 1
                frequencies[target] += 1
    if not frequencies:
        raise ValueError("Cannot learn CorDroid contextual embeddings from an empty training call graph corpus")
    dimension = int(options.get("embedding_dim", 64))
    epochs, batch_size, negatives = int(options.get("context_epochs", 5)), int(options.get("context_batch_size", 2048)), int(options.get("negative_samples", 5))
    lr = float(options.get("context_learning_rate", .001))
    if min(dimension, epochs, batch_size, negatives) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid CorDroid context-embedding configuration")
    vocabulary = {name: index + 1 for index, name in enumerate(sorted(frequencies))}
    pair_count = sum(frequencies.values())
    distribution = torch.tensor([0.] + [frequencies[name] ** .75 for name in sorted(frequencies)], dtype=torch.float64)
    distribution /= distribution.sum()
    model = ContextEmbedding(len(vocabulary) + 1, dimension).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        started = start_epoch_resources(device)
        total = 0.
        seen_pairs = 0
        for record in records():
            _, calls = full_graph(record)
            pairs = [(vocabulary[source], vocabulary[target]) for source, targets in calls.items() for target in sorted(targets)]
            if not pairs:
                continue
            # Caller/callee neighborhoods provide context in both directions.
            pairs = torch.tensor(pairs + [(target, source) for source, target in pairs], dtype=torch.long)
            for indices in torch.randperm(len(pairs), generator=generator).split(batch_size):
                batch = pairs[indices].to(device)
                noise = torch.multinomial(distribution, len(indices) * negatives, replacement=True, generator=generator).reshape(len(indices), negatives).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(batch[:, 0], batch[:, 1], noise)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite CorDroid context-embedding loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
                seen_pairs += len(indices)
                del batch, noise, loss
        if seen_pairs != pair_count:
            raise ValueError("Training context corpus changed between passes")
        optimizer.zero_grad(set_to_none=True)
        resources = finish_epoch_resources(device, started)
        history.append({"epoch": epoch, "context_sgns_loss": total / pair_count, **resources})
    vectors = model.center.weight.detach().cpu().clone()
    vectors[0].zero_()
    return vocabulary, vectors, history


def smooth_cross_entropy(logits, labels, epsilon):
    """Paper Algorithm 1: true class 1-eps; EACH other class eps/(K-1).

    This differs from torch cross_entropy(label_smoothing=eps), which spreads
    epsilon over all K classes, including the true class.
    """
    if not 0 <= epsilon < 1 or logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("Use 0 <= epsilon < 1 and K >= 2 class logits")
    probabilities = torch.full_like(logits, epsilon / (logits.shape[1] - 1))
    probabilities.scatter_(1, labels.long().reshape(-1, 1), 1 - epsilon)
    return -(probabilities * F.log_softmax(logits, dim=-1)).sum(-1).mean()


class GraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, values, edges, symmetrize=True):
        count = len(values)
        if count == 0:
            return values.new_zeros((0, self.linear.out_features))
        edges = edges.to(values.device)
        if symmetrize and len(edges):
            edges = torch.cat([edges, edges.flip(1)])
        loops = torch.arange(count, device=values.device)
        edges = torch.unique(torch.cat([edges, torch.stack([loops, loops], dim=1)]), dim=0)
        source, target = edges[:, 0], edges[:, 1]
        out_degree = torch.bincount(source, minlength=count).to(values.dtype)
        in_degree = torch.bincount(target, minlength=count).to(values.dtype)
        weights = out_degree[source].rsqrt() * in_degree[target].rsqrt()
        transformed = self.linear(values)
        result = torch.zeros_like(transformed)
        result.index_add_(0, target, transformed[source] * weights.unsqueeze(1))
        return result + self.bias


class E_SFCGClassifier(nn.Module):
    def __init__(self, input_dim=64, hidden_dims=(128, 64), dropout=.2, symmetrize=True):
        super().__init__()
        if input_dim < 1 or not hidden_dims or any(width < 1 for width in hidden_dims) or not 0 <= dropout < 1:
            raise ValueError("Invalid E-SFCG model configuration")
        if type(symmetrize) is not bool:
            raise ValueError("gcn_symmetrize must be boolean")
        widths = [input_dim, *hidden_dims]
        self.layers = nn.ModuleList(GraphConvolution(left, right) for left, right in zip(widths, widths[1:]))
        self.dropout, self.symmetrize = nn.Dropout(dropout), symmetrize
        self.classifier = nn.Linear(widths[-1], 2)

    def forward(self, batch):
        device, pooled = next(self.parameters()).device, []
        for example in batch:
            values, edges = example["x"].to(device), example["edges"].to(device)
            for layer in self.layers:
                values = self.dropout(F.relu(layer(values, edges, self.symmetrize)))
            pooled.append(values.mean(0) if len(values) else values.new_zeros(self.classifier.in_features))
        return {"logits": self.classifier(torch.stack(pooled))}


class OMMClassifier(nn.Module):
    def __init__(self, dropout=.3):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("OMM dropout must lie in [0,1)")
        # No weight download or hidden ImageNet pretraining. Use B2 at the native
        # 256x256 OMM size, one input channel and two output classes.
        from torchvision.models import efficientnet_b2
        self.network = efficientnet_b2(weights=None, num_classes=2, dropout=dropout)
        original = self.network.features[0][0]
        self.network.features[0][0] = nn.Conv2d(1, original.out_channels, original.kernel_size,
                                              original.stride, original.padding, bias=False)

    def forward(self, batch):
        device = next(self.parameters()).device
        images = torch.stack([example["omm"] for example in batch]).to(device)
        return {"logits": self.network(images)}


def _fit_branch(context, model, load_example, options, epsilon, name, seed):
    """Separate optimizers/checkpoints for the two branches, as in the paper."""
    from ..io import write_rows
    from ..metrics import compute_metrics, select_threshold
    from ..resources import start_epoch_resources, finish_epoch_resources, summarize_training_resources
    device = _device(options.get("device", "auto"))
    model.to(device)
    epochs, batch_size, patience = int(options.get("epochs", 50)), int(options.get("batch_size", 16)), int(options.get("patience", 8))
    lr, decay = float(options.get("learning_rate", options.get("lr", .001))), float(options.get("weight_decay", 0.))
    if min(epochs, batch_size, patience) < 1 or not math.isfinite(lr) or not math.isfinite(decay) or lr <= 0 or decay < 0:
        raise ValueError("Invalid CorDroid supervised training configuration")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    generator = np.random.default_rng(seed)
    best, state, history, stale = -1., None, [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = start_epoch_resources(device)
        shuffled = generator.permutation(context.groups["train"])
        total = 0.
        for offset in range(0, len(shuffled), batch_size):
            indices = shuffled[offset:offset + batch_size].tolist()
            examples = [context.load(load_example, index, "train") for index in indices]
            labels = torch.tensor([context.dataset.entries[index]["label"] for index in indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = smooth_cross_entropy(model(examples)["logits"], labels, epsilon)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite {name} classification loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            del examples, labels, loss
        optimizer.zero_grad(set_to_none=True)
        resources = finish_epoch_resources(device, started)
        probabilities = _branch_probabilities(context, model, load_example, "validation", batch_size)
        rows = _prediction_rows(context, "validation", probabilities)
        truth, scores = [row["label"] for row in rows], [row["probability"] for row in rows]
        threshold = select_threshold(truth, scores)
        score = compute_metrics(truth, scores, threshold)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total / len(shuffled), "validation_macro_f1": score, **resources})
        if score > best:
            best, state, stale = score, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    write_rows(Path(context.output) / f"{name}_history.jsonl", history)
    resource_summary = summarize_training_resources(history, device)
    resource_summary["measurement"]["timing_scope"] = f"CorDroid {name} training feature loading, forward/backward and optimizer; excludes context pretraining, validation and other branch training"
    from ..io import write_json
    write_json(Path(context.output) / f"{name}_resources.json", resource_summary)
    return {"best_validation_macro_f1": best, "epochs_completed": len(history),
            "resolved_training": {"learning_rate": lr, "weight_decay": decay, "epochs": epochs,
                                  "batch_size": batch_size, "patience": patience, "device": str(device)}}


def _branch_probabilities(context, model, load_example, role, batch_size):
    model.eval()
    result = []
    with torch.no_grad():
        indices = context.groups[role]
        for offset in range(0, len(indices), batch_size):
            batch = [context.load(load_example, index, role) for index in indices[offset:offset + batch_size]]
            result.extend(torch.softmax(model(batch)["logits"], dim=1)[:, 1].cpu().tolist())
    return np.asarray(result, dtype=np.float64)


def train(dataset_path, split_path, output, config=None, inputs=None, seed=42):
    from .common import Experiment, finish, load_spec
    from ..io import write_json, write_rows
    from ..resources import summarize_training_resources
    config = deepcopy(load_spec(config))
    inputs = load_spec(inputs, paths=True)
    _check_keys(config, {"representation", "model", "training"}, "CorDroid configuration")
    representation, model_options, training = config.get("representation", {}), config.get("model", {}), config.get("training", {})
    _check_keys(representation, {"expected_sensitive_count", "embedding_dim", "context_epochs", "context_batch_size", "negative_samples", "context_learning_rate", "sfcg_policy"}, "CorDroid representation")
    _check_keys(model_options, {"gcn_hidden_dims", "gcn_dropout", "gcn_symmetrize", "omm_dropout", "fusion_weights"}, "CorDroid model")
    loop_fields = {"device", "epochs", "batch_size", "patience", "lr", "learning_rate", "weight_decay"}
    _check_keys(training, loop_fields | {"gcn", "omm", "label_smoothing"}, "CorDroid training")
    for branch in ("gcn", "omm"):
        _check_keys(training.get(branch, {}), loop_fields, f"CorDroid {branch} training")
        effective = {**{key: value for key, value in training.items() if key in loop_fields}, **training.get(branch, {})}
        if "lr" in effective and "learning_rate" in effective:
            raise ValueError("Specify either lr or learning_rate for each branch")
    context = Experiment(dataset_path, split_path, output, seed, inputs=inputs)
    if not context.inputs.get("sensitive_api_path"):
        raise ValueError("CorDroid requires inputs.sensitive_api_path: the explicitly supplied crypto-filtered sensitive API taxonomy")
    sensitive, taxonomy = load_sensitive_apis(context.inputs["sensitive_api_path"], representation.get("expected_sensitive_count", 420))
    _seed(seed)
    device = _device(training.get("device", "auto"))
    extractor = APKRecordCache(context)
    vocabulary, vectors, context_history = fit_context_embeddings(
        lambda: (context.load(extractor, index, "train") for index in context.groups["train"]), representation, seed, device)
    root, diagnostics = Path(output), {}
    torch.save({"vocabulary": vocabulary, "vectors": vectors, "training_ids": context.split["train"],
                "context": "bidirectional direct caller/callee SGNS", "options": representation}, root / "context_embeddings.pt")
    write_rows(root / "context_history.jsonl", context_history)
    context_resources = summarize_training_resources(context_history, device)
    context_resources["measurement"]["timing_scope"] = "CorDroid SGNS context-embedding training, cached FCG loading and per-APK pair construction; excludes initial APK extraction/vocabulary fitting and both supervised branches"
    write_json(root / "context_resources.json", context_resources)

    def load_example(index):
        record = extractor(index)
        graph = sensitive_subgraph(record, sensitive, representation.get("sfcg_policy", "ancestors"))
        token_ids = torch.tensor([vocabulary.get(name, 0) for name in graph["nodes"]], dtype=torch.long)
        diagnostics[context.dataset.entries[index]["apk_id"]] = {
            "sfcg_nodes": len(graph["nodes"]), "sfcg_edges": len(graph["edges"]),
            "sensitive_nodes": graph["sensitive_nodes"], "unseen_function_embeddings": int((token_ids == 0).sum()),
            "empty_sfcg": not graph["nodes"], "opcode_count": len(record["opcode_values"])}
        return {"x": vectors[token_ids], "edges": torch.from_numpy(graph["edges"]),
                "omm": torch.from_numpy(opcode_markov(record["opcode_values"])).unsqueeze(0)}

    epsilon = float(training.get("label_smoothing", .1))
    if not 0 <= epsilon < 1:
        raise ValueError("label_smoothing must lie in [0,1)")
    gcn_options = {"input_dim": vectors.shape[1], "hidden_dims": model_options.get("gcn_hidden_dims", [128, 64]),
                   "dropout": float(model_options.get("gcn_dropout", .2)), "symmetrize": model_options.get("gcn_symmetrize", True)}
    gcn = E_SFCGClassifier(**gcn_options)
    gcn_training = {**training, **training.get("gcn", {})}
    gcn_stats = _fit_branch(context, gcn, load_example, gcn_training, epsilon, "gcn", seed)
    gcn.cpu()
    # Distinct branch training is reproducible and shares no supervised parameters.
    omm_seed = (seed + 1) % (2**32)
    _seed(omm_seed)
    omm_dropout = float(model_options.get("omm_dropout", .3))
    omm = OMMClassifier(omm_dropout)
    omm_training = {**training, **training.get("omm", {})}
    omm_stats = _fit_branch(context, omm, load_example, omm_training, epsilon, "omm", omm_seed)
    omm.cpu()
    weights = np.asarray(model_options.get("fusion_weights", [.5, .5]), dtype=np.float64)
    if weights.shape != (2,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("CorDroid requires two positive, finite fusion weights")
    weights /= weights.sum()
    batch_size = int(training.get("batch_size", 16))

    def fused(role):
        gcn.to(_device(gcn_training.get("device", "auto")))
        left = _branch_probabilities(context, gcn, load_example, role, batch_size)
        gcn.cpu()
        omm.to(_device(omm_training.get("device", "auto")))
        right = _branch_probabilities(context, omm, load_example, role, batch_size)
        omm.cpu()
        return _prediction_rows(context, role, weights[0] * left + weights[1] * right)

    validation = fused("validation")
    # The test APKs are first extracted after BOTH branch selections are fixed.
    test = fused("test")
    torch.save({"method": "cordroid", "gcn_state": {key: value.cpu() for key, value in gcn.state_dict().items()},
                "omm_state": {key: value.cpu() for key, value in omm.state_dict().items()}, "gcn": gcn_options,
                "omm_dropout": omm_dropout, "fusion_weights": weights.tolist(), "config": config,
                "taxonomy": taxonomy}, root / "model.pt")
    write_json(root / "feature_diagnostics.json", diagnostics)
    metadata = {"method": "cordroid", "paper": PAPER, "implementation": "independent_paper_guided", "config": config,
                "taxonomy": taxonomy, "fusion_weights": weights.tolist(), "label_smoothing": epsilon,
                "gcn": gcn_options, "gcn_selection": gcn_stats, "omm_selection": omm_stats,
                "branch_seeds": {"context": seed, "gcn": seed, "omm": omm_seed},
                "omm_input": {"shape": [1, 256, 256], "pretrained_weights": None, "dropout": omm_dropout},
                "context_objective": "SGNS; one pair per unique directed call edge plus reverse; edge multiplicities are not expanded",
                "gcn_aggregation": "degree-normalized graph convolution, ReLU and dropout each layer, global mean pooling, two-class linear classifier",
                "classification_objective": "cross entropy against true=1-epsilon, other=epsilon/(K-1)",
                "resolved_context": {"embedding_dim": vectors.shape[1], "epochs": representation.get("context_epochs", 5),
                    "batch_size": representation.get("context_batch_size", 2048), "negative_samples": representation.get("negative_samples", 5),
                    "learning_rate": representation.get("context_learning_rate", .001), "negative_exponent": .75},
                "sfcg_policy": representation.get("sfcg_policy", "ancestors"), "omm_model": "EfficientNet-B2",
                "adaptations": ["Androguard static xrefs; no execution, reflection recovery or implicit Android lifecycle edges",
                    "Caller-context pruning rule and direct-call SGNS explicitly instantiate unspecified Fun2vec-like details",
                    "GCN depth/width, mean pooling, graph symmetrization, optimizer and epsilon are configurable implementation choices",
                    "OMM uses complete DEX/class/method opcode stream, excludes nop and payloads, preserves method boundaries as adjacency",
                    "EfficientNet-B2 is initialized without pretrained weights; native 256x256 one-channel OMM",
                    "Each branch selects its checkpoint by validation macro-F1; no obfuscated training data generated"]}
    write_json(root / "config.json", config)
    write_json(root / "method.json", metadata)
    return finish(context, validation, test, metadata=metadata)

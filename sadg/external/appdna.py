"""Paper-guided AppDNA (TETC 2022), with explicitly recorded implementation choices.

This is an independent implementation, not the authors' released software.
Complete DEX call graphs come from android_extract, never from SADG embeddings.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PAPER = "https://doi.org/10.1109/TETC.2020.3026335"


def bkdr_hash(text: str, seed: int = 131, bits: int = 32) -> int:
    """BKDR over UTF-8 bytes with unsigned overflow; counts are never hashed."""
    if bits < 1 or bits > 64 or seed < 1:
        raise ValueError("BKDR requires 1 <= bits <= 64 and a positive seed")
    value, mask = 0, (1 << bits) - 1
    for char in text.encode("utf-8"):
        value = (value * seed + char) & mask
    return value


def _package(signature: str) -> str:
    owner = signature.split(";->", 1)[0].removeprefix("L")
    return owner.rsplit("/", 1)[0] if "/" in owner else ""


def full_graph(record: dict):
    """Validate a complete Android extractor record and combine repeated call sites."""
    methods = {method["id"]: method for method in record["methods"]}
    if len(methods) != len(record["methods"]):
        raise ValueError("Duplicate complete-FCG method identifiers")
    edges = {method: Counter() for method in methods}
    for call in record["calls"]:
        source, target, count = call["source"], call["target"], call["count"]
        if source not in methods or target not in methods:
            raise ValueError("Complete-FCG call references an unknown method")
        if type(count) is not int or count < 1:
            raise ValueError("Call counts must be positive integers")
        edges[source][target] += count
    return methods, edges


def system_function_counts(record: dict):
    """Descendant system APIs with call-path multiplicities on a cycle-broken DAG.

    The paper allows arbitrary loop breaking. Here lexical DFS drops back edges;
    its exact choice and the multiplication of static call-site counts are logged.
    """
    methods, edges = full_graph(record)
    system = {name for name, method in methods.items() if method["external"]}
    dag = {name: Counter() for name in methods}
    color, postorder, dropped = {}, [], []
    for root in sorted(methods):
        if color.get(root):
            continue
        color[root] = 1
        stack = [(root, iter(sorted(edges[root])))]
        while stack:
            node, iterator = stack[-1]
            target = next(iterator, None)
            if target is None:
                color[node] = 2
                postorder.append(node)
                stack.pop()
            elif color.get(target) == 1:
                dropped.append((node, target))
            else:
                dag[node][target] = edges[node][target]
                if not color.get(target):
                    color[target] = 1
                    stack.append((target, iter(sorted(edges[target]))))
    counts = {}
    for node in postorder:
        counter = Counter()
        for target, multiplicity in dag[node].items():
            if target in system:
                counter[target] += multiplicity
            else:
                for api, count in counts[target].items():
                    counter[api] += multiplicity * count
        counts[node] = counter
    return methods, dag, system, counts, dropped


def ordered_user_functions(functions: list[str], counts: dict[str, Counter]) -> list[str]:
    """Algorithm 1: descending weighted lexicographic API priority."""
    vocabulary = sorted({api for function in functions for api in counts[function]})
    rank = {api: index for index, api in enumerate(vocabulary)}
    maximum = max((count for function in functions for count in counts[function].values()), default=1)
    # MaxCount is common to all siblings: integer numerators give exactly the
    # same ordering as the stated ratio, without overflow in float conversion.
    def key(function):
        numerator = sum(rank[api] * count for api, count in counts[function].items())
        return (-numerator, tuple(sorted(counts[function].items())), function)
    assert maximum > 0
    return sorted(functions, key=key)


def encode_graph(record: dict, options: dict | None = None) -> tuple[np.ndarray, dict]:
    """Ordered DFS/BFS signature hashes plus paper Section IV-B vector cutting.

    Androguard does not construct FlowDroid's dummy main. The synthetic root
    connects manifest-component methods, zero-indegree methods and then any
    unvisited components. This extraction adaptation is part of the run metadata.
    """
    options = dict(options or {})
    traversal = options.get("traversal", "dfs")
    if traversal not in {"dfs", "bfs"}:
        raise ValueError("AppDNA traversal must be dfs or bfs")
    once = options.get("vector_cutting", True)
    if type(once) is not bool:
        raise ValueError("vector_cutting must be boolean")
    bits, seed = int(options.get("hash_bits", 32)), int(options.get("hash_seed", 131))
    include_system = options.get("include_system_nodes", True)
    if type(include_system) is not bool:
        raise ValueError("include_system_nodes must be boolean")
    methods, edges, system, counts, dropped = system_function_counts(record)
    internal = set(methods) - system
    indegree = Counter(target for targets in edges.values() for target in targets)
    component_classes = {name for names in record.get("component_classes", {}).values() for name in names}
    roots = [name for name in internal if indegree[name] == 0 or name.split("->", 1)[0] in component_classes]
    root_order = ordered_user_functions(roots, counts)
    fallback = ordered_user_functions(list(internal - set(roots)), counts)
    visited, encoded, visit_order, fallback_roots = set(), [], [], 0
    maximum_visits = int(options.get("max_visits", 1000000))
    if maximum_visits < 1:
        raise ValueError("max_visits must be positive")

    def children(name):
        users = ordered_user_functions([target for target in edges[name] if target not in system], counts)
        apis = sorted(target for target in edges[name] if target in system)
        # Cross-kind order is unspecified in the paper; it is fixed explicitly.
        return users + apis

    for root in root_order + fallback:
        if root in visited:
            continue
        if root not in roots:
            fallback_roots += 1
        pending = deque([root])
        while pending:
            name = pending.pop() if traversal == "dfs" else pending.popleft()
            if once and name in visited:
                continue
            visited.add(name)
            visit_order.append(name)
            if len(visit_order) > maximum_visits:
                raise ValueError("AppDNA traversal exceeded max_visits; enable vector_cutting or raise the explicit limit")
            if name in system:
                if include_system:
                    encoded.append(bkdr_hash(name, seed, bits))
            else:
                packages = defaultdict(list)
                for api in counts[name]:
                    packages[_package(api)].append(api)
                for package in sorted(packages):
                    encoded.append(bkdr_hash("".join(sorted(packages[package])), seed, bits))
            next_nodes = children(name)
            pending.extend(reversed(next_nodes) if traversal == "dfs" else next_nodes)
    # Fixed hash-range normalization uses no training or held-out statistics.
    values = np.asarray([value / ((1 << bits) - 1) for value in encoded], dtype=np.float32)
    return values, {"encoded_length": len(values), "visited_nodes": len(visit_order),
                    "cycle_edges_removed": len(dropped), "synthetic_root_children": len(root_order),
                    "unreachable_component_roots": fallback_roots,
                    "empty_behavior_vector": len(values) == 0}


def fixed_vector(values: np.ndarray, width: int, overflow: str = "error") -> np.ndarray:
    if width < 1 or overflow not in {"error", "truncate"}:
        raise ValueError("Use a positive input_dim and overflow='error' or 'truncate'")
    if len(values) > width and overflow == "error":
        raise ValueError(f"AppDNA encoded vector has {len(values)} values, exceeds input_dim={width}; explicitly increase width or select truncation")
    result = np.zeros(width, dtype=np.float32)
    used = min(width, len(values))
    result[:used] = values[:used]
    return result


class AppDNAAutoencoder(nn.Module):
    """Two FC/two max-pool encoder and four-FC decoder (paper Fig. 11)."""
    def __init__(self, input_dim=5000, fc_widths=(5000, 256), pool_widths=(1024, 64),
                 decoder_widths=(256, 1024, 5000), dropout=.2):
        super().__init__()
        if len(fc_widths) != 2 or len(pool_widths) != 2 or len(decoder_widths) != 3:
            raise ValueError("AppDNA needs two FC/pool stages and three intermediate decoder widths")
        if input_dim < 1 or not 0 <= dropout < 1 or any(int(x) < 1 for x in (*fc_widths, *pool_widths, *decoder_widths)):
            raise ValueError("Invalid AppDNA layer widths or dropout")
        if any(pool > fc for pool, fc in zip(pool_widths, fc_widths)):
            raise ValueError("Max-pooling must not increase the feature width")
        self.fc1, self.fc2 = nn.Linear(input_dim, fc_widths[0]), nn.Linear(pool_widths[0], fc_widths[1])
        self.pool1, self.pool2 = nn.AdaptiveMaxPool1d(pool_widths[0]), nn.AdaptiveMaxPool1d(pool_widths[1])
        self.dropout = nn.Dropout(dropout)
        widths = [pool_widths[1], *decoder_widths, input_dim]
        layers = []
        for left, right in zip(widths, widths[1:]):
            layers.extend([nn.Linear(left, right), nn.ReLU()])
        self.decoder = nn.Sequential(*layers)

    def encode(self, values):
        hidden = self.pool1(self.dropout(F.relu(self.fc1(values))).unsqueeze(1)).squeeze(1)
        return self.pool2(self.dropout(F.relu(self.fc2(hidden))).unsqueeze(1)).squeeze(1)

    def forward(self, values):
        return self.decoder(self.encode(values))


class APKRecordCache:
    """Raw-APK cache in a new experiment; stored identity checked on reload.

    APK bytes are SHA-256 verified at initial extraction. Reloading this private
    run-local cache checks its declared identity, not a fresh hash of its JSON.
    """
    def __init__(self, context):
        self.context = context
        self.root = Path(context.output) / "apk_features"
        self.root.mkdir(parents=True, exist_ok=True)

    def __call__(self, index):
        from .android_extract import extract_android_apk
        entry = self.context.dataset.entries[index]
        apk_id = entry["apk_id"]
        digest = entry.get("sha256", apk_id).lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("External baselines require a real APK SHA-256 in the dataset index")
        destination = self.root / f"{digest}.json"
        if destination.exists():
            record = json.loads(destination.read_text(encoding="utf-8"))
            if record.get("sha256") != digest:
                raise ValueError("Cached Android extraction identity mismatch")
            return record
        path = self.context.load_apk(apk_id)
        record = extract_android_apk(path, expected_sha256=digest)
        destination.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return record


def _device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(name)
    except (TypeError, RuntimeError) as error:
        raise ValueError("device must be auto, cpu, cuda or cuda:N") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError("CUDA device index is unavailable")
    return device


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prediction_rows(context, role, probabilities):
    from ..baselines import _predictions
    return _predictions(context.dataset, context.groups[role], probabilities)


def _check_keys(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")


def train(dataset_path, split_path, output, config=None, inputs=None, seed=42):
    """Train-only graph encoding/AE/SVM fitting; validation selects; test read last."""
    from .common import Experiment, finish, load_spec
    from ..io import write_json, write_rows
    from ..metrics import compute_metrics, select_threshold
    from ..resources import start_epoch_resources, finish_epoch_resources, summarize_training_resources
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import joblib

    config = deepcopy(load_spec(config))
    inputs = load_spec(inputs, paths=True)
    _check_keys(config, {"representation", "autoencoder", "model", "training", "svm"}, "AppDNA configuration")
    if "autoencoder" in config and "model" in config:
        raise ValueError("Use either autoencoder or model, not both")
    representation, autoencoder = config.get("representation", {}), config.get("autoencoder", config.get("model", {}))
    training, svm_options = config.get("training", {}), config.get("svm", {})
    _check_keys(representation, {"input_dim", "overflow", "traversal", "vector_cutting", "hash_bits", "hash_seed", "include_system_nodes", "max_visits"}, "AppDNA representation")
    _check_keys(autoencoder, {"fc_widths", "pool_widths", "decoder_widths", "dropout"}, "AppDNA autoencoder")
    _check_keys(training, {"device", "learning_rate", "lr", "weight_decay", "epochs", "batch_size", "patience"}, "AppDNA training")
    if "lr" in training and "learning_rate" in training:
        raise ValueError("Specify either lr or learning_rate")
    _check_keys(svm_options, {"candidates"}, "AppDNA SVM")
    context = Experiment(dataset_path, split_path, output, seed, inputs=inputs)
    _seed(seed)
    device = _device(training.get("device", "auto"))
    width, overflow = int(representation.get("input_dim", 5000)), representation.get("overflow", "error")
    extract, diagnostics = APKRecordCache(context), {}

    def vectors(role):
        result = []
        for index in context.groups[role]:
            def load_vector(item):
                values, detail = encode_graph(extract(item), representation)
                detail["truncated_values"] = max(0, len(values) - width)
                diagnostics[context.dataset.entries[item]["apk_id"]] = detail
                return fixed_vector(values, width, overflow)
            result.append(context.load(load_vector, index, role))
        return torch.from_numpy(np.stack(result))

    x_train, x_validation = vectors("train"), vectors("validation")
    ae_options = {"input_dim": width, "fc_widths": autoencoder.get("fc_widths", [5000, 256]),
                  "pool_widths": autoencoder.get("pool_widths", [1024, 64]),
                  "decoder_widths": autoencoder.get("decoder_widths", [256, 1024, 5000]),
                  "dropout": float(autoencoder.get("dropout", .2))}
    model = AppDNAAutoencoder(**ae_options).to(device)
    lr, decay = float(training.get("learning_rate", training.get("lr", .001))), float(training.get("weight_decay", 1e-5))
    epochs, batch_size, patience = int(training.get("epochs", 50)), int(training.get("batch_size", 32)), int(training.get("patience", 8))
    if min(epochs, batch_size, patience) < 1 or not math.isfinite(lr) or not math.isfinite(decay) or lr <= 0 or decay < 0:
        raise ValueError("Invalid autoencoder training options")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = start_epoch_resources(device)
        total = 0.
        for selected in torch.randperm(len(x_train), generator=generator).split(batch_size):
            batch = x_train[selected].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch), batch)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite AppDNA reconstruction loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(selected)
            del batch, loss
        optimizer.zero_grad(set_to_none=True)
        resources = finish_epoch_resources(device, started)
        model.eval()
        with torch.no_grad():
            val_loss = sum(float(F.mse_loss(model(batch.to(device)), batch.to(device))) * len(batch)
                           for batch in x_validation.split(batch_size)) / len(x_validation)
        if not math.isfinite(val_loss):
            raise ValueError("Non-finite AppDNA validation reconstruction loss")
        history.append({"epoch": epoch, "train_reconstruction_mse": total / len(x_train), "validation_reconstruction_mse": val_loss, **resources})
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def embeddings(values):
        with torch.no_grad():
            return torch.cat([model.encode(batch.to(device)).cpu() for batch in values.split(batch_size)]).numpy()

    z_train, z_validation = embeddings(x_train), embeddings(x_validation)
    labels = np.asarray([context.dataset.entries[index]["label"] for index in context.groups["train"]])
    if len(np.unique(labels)) != 2:
        raise ValueError("AppDNA binary SVM training needs both classes")
    candidates = svm_options.get("candidates", [{"C": 1., "kernel": "rbf", "gamma": "scale"}])
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("svm.candidates must be a nonempty list")
    selected, trials, best_score = None, [], -1.
    for parameters in candidates:
        if set(parameters) - {"C", "kernel", "gamma", "degree", "class_weight"}:
            raise ValueError("Unsupported SVM candidate field")
        estimator = make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed, **parameters))
        estimator.fit(z_train, labels)
        rows = _prediction_rows(context, "validation", estimator.predict_proba(z_validation)[:, 1])
        truth, probabilities = [row["label"] for row in rows], [row["probability"] for row in rows]
        threshold = select_threshold(truth, probabilities)
        score = compute_metrics(truth, probabilities, threshold)["macro_f1"]
        trial = {"parameters": parameters, "validation_macro_f1": score, "threshold": threshold}
        trials.append(trial)
        if score > best_score:
            best_score, selected = score, (estimator, rows, trial)
    estimator, validation, choice = selected
    # Only the selected encoder/SVM sees the test partition.
    z_test = embeddings(vectors("test"))
    test = _prediction_rows(context, "test", estimator.predict_proba(z_test)[:, 1])
    root = Path(output)
    torch.save({"method": "appdna", "model_state": {key: value.cpu() for key, value in model.state_dict().items()},
                "autoencoder": ae_options, "representation": representation, "config": config}, root / "model.pt")
    joblib.dump(estimator, root / "svm.joblib")
    write_rows(root / "autoencoder_history.jsonl", history)
    resources = summarize_training_resources(history, device)
    resources["measurement"]["timing_scope"] = "Autoencoder training batches and optimizer only; excludes APK extraction, graph encoding, validation, SVM fitting/calibration and checkpoint writes"
    write_json(root / "autoencoder_resources.json", resources)
    write_json(root / "encoding_diagnostics.json", diagnostics)
    write_json(root / "selection.json", {"trials": trials, "selected": choice, "test_used_for_selection": False})
    metadata = {"method": "appdna", "paper": PAPER, "implementation": "independent_paper_guided",
                "config": config, "resolved_autoencoder": ae_options,
                "autoencoder_objective": "MSE mean over examples and coordinates; Adam with coupled L2 weight decay",
                "autoencoder_activations": "ReLU after both encoder FC layers and all four decoder FC layers; dropout before each pooling stage",
                "resolved_representation": {"input_dim": width, "overflow": overflow, "hash_bits": representation.get("hash_bits", 32),
                    "hash_seed": representation.get("hash_seed", 131), "traversal": representation.get("traversal", "dfs"),
                    "vector_cutting": representation.get("vector_cutting", True), "include_system_nodes": representation.get("include_system_nodes", True)},
                "resolved_training": {"learning_rate": lr, "weight_decay": decay, "epochs": epochs, "batch_size": batch_size, "patience": patience},
                "source_extractor": "Androguard complete FCG; synthetic component/indegree root, not FlowDroid dummy main",
                "adaptations": ["unsigned BKDR seed 131 and fixed hash-range normalization", "lexical loop breaking and call-path multiplicities",
                    "external methods classified as system APIs", "two FC/two adaptive-max-pool layer-width interpretation",
                    "training defaults and train-fitted scaling/SVM probability calibration are not specified in the paper",
                    "MCA alternative is not selected; further vector cutting is available; overflow never silently drops APKs"],
                "ae_validation_reconstruction_mse": best_loss, "selected_svm": choice,
                "resolved_svm_candidates": candidates, "resolved_svm": estimator.named_steps["svc"].get_params(),
                "resolved_svm_scaler": estimator.named_steps["standardscaler"].get_params()}
    write_json(root / "config.json", config)
    write_json(root / "method.json", metadata)
    return finish(context, validation, test, metadata=metadata)

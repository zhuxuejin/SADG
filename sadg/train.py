"""Sampled training, full-graph validation, validation-only beta/threshold selection."""
from collections import Counter
from dataclasses import asdict, replace
import gc
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from .config import ModelConfig, TrainConfig, save_config
from .data import GraphDataset, cache_tokenized_dataset
from .graph import Prior, compute_prior, sample_nodes
from .tokenize import TOKENIZER_VERSION
from .model import SADG
from .losses import sadg_loss
from .metrics import compute_metrics, evaluate_predictions, select_threshold
from .io import provenance, read_json, stable_seed, write_json, write_rows
from .resources import (start_epoch_resources, finish_epoch_resources,
                        summarize_training_resources, training_resource_scope)


def configure_runtime(cfg):
    if cfg.epochs < 1 or cfg.patience < 1 or cfg.batch_size < 1 or cfg.budget < 1:
        raise ValueError("Epochs, patience, batch size and budget must be positive")
    if cfg.anchors < 1 or any(x < 0 for x in cfg.fanouts):
        raise ValueError("Invalid anchor count/fanouts")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    torch.use_deterministic_algorithms(cfg.deterministic, warn_only=True)
    device = "cuda" if cfg.device == "auto" and torch.cuda.is_available() else cfg.device
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but this PyTorch installation has no available CUDA device")
    return torch.device(device)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def checked_split(dataset, split):
    # Use the same checks for generated and user-supplied partitions. In
    # particular, hashes/certificates are case-insensitive and rolling windows
    # must not bypass temporal checks. Rolling windows can omit future APKs.
    from .splits import validate_split
    validate_split(dataset.entries, split, require_all=False)
    return {name: [dataset.id_to_index[x] for x in split[name]]
            for name in ("train", "validation", "test")}


def fit_chunk_length(dataset, indices, maximum=256):
    counts = Counter()
    for index in indices:
        for function in dataset[index].functions:
            counts.update(len(block) for block in function.blocks if block)
    total = sum(counts.values())
    if not total:
        raise ValueError("Training set has no instruction sequences")
    position = .99 * (total - 1)
    lower, upper = math.floor(position), math.ceil(position)
    seen, low_value, high_value = 0, None, None
    for length in sorted(counts):
        seen += counts[length]
        if low_value is None and seen > lower:
            low_value = length
        if seen > upper:
            high_value = length
            break
    percentile = low_value + (position - lower) * (high_value - low_value)
    return max(1, min(maximum, math.ceil(percentile)))


@torch.no_grad()
def predict(model, dataset, indices, device=None):
    model.eval()
    rows = []
    for index in indices:
        graph = dataset[index]
        out = model(graph)  # NO sampler: full recovered graph
        value = float(out["logit"].detach().cpu())
        rows.append({"apk_id": graph.apk_id, "label": int(graph.label), "logit": value,
                     "probability": float(expit(value)),
                     "synthetic": bool(graph.metadata.get("synthetic", False))})
        # Do not retain the preceding APK's GPU node states during the next pass.
        del out
    return rows


def validation_score(rows):
    y = np.array([r["label"] for r in rows])
    p = np.array([r["probability"] for r in rows])
    threshold = select_threshold(y, p)
    metrics = compute_metrics(y, p, threshold)
    # Accept explicit canonical macro-F1 spelling only.
    score = metrics.get("macro_f1", metrics.get("f1_macro"))
    if score is None:
        raise KeyError(f"Missing macro-F1 in metric result: {metrics.keys()}")
    return float(score), float(threshold)


def _save_checkpoint(path, model, model_cfg, train_cfg, threshold, epoch, val_f1):
    obj = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
           "model_config": asdict(model_cfg), "train_config": asdict(train_cfg),
           "tokenization_version": TOKENIZER_VERSION,
           "threshold": threshold, "epoch": epoch, "validation_macro_f1": val_f1}
    tmp = Path(path).with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def validate_checkpoint_tokenizer(checkpoint):
    """Reject learned embeddings whose feature semantics cannot be matched."""
    version = checkpoint.get("tokenization_version")
    if version != TOKENIZER_VERSION:
        raise ValueError(
            f"Checkpoint tokenizer version {version!r} is incompatible with {TOKENIZER_VERSION!r}. "
            "Use the original matching tokenizer and implementation, or retrain with the current "
            "tokenizer. Checkpoints without a version cannot be verified; do not relabel old weights."
        )


def load_checkpoint(path, device="cpu"):
    # Only tensors and primitive config objects are loaded, not arbitrary Python models.
    # Keep the returned state_dict on CPU; otherwise it duplicates the model's
    # parameters on GPU throughout validation/inference.
    obj = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint_tokenizer(obj)
    cfg = ModelConfig(**obj["model_config"])
    model = SADG(cfg).to(device)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model, obj


def _has_token_cache(dataset, feature_buckets):
    return all(entry.get("token_cache_feature_buckets") == feature_buckets
               and entry.get("tokenization_version") == TOKENIZER_VERSION
               for entry in dataset.entries)


def _cache_training_priors(dataset, indices, model_cfg, destination):
    """Compute once before timing; keep the large collection on disk, not RAM."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for index in indices:
        prior = compute_prior(dataset[index], model_cfg)
        np.savez_compressed(destination / f"{index:08d}.npz", pi=prior.pi, w=prior.w,
                            e=prior.e, distance=prior.distance, r=prior.r, phi=prior.phi)


def _load_cached_prior(path):
    with np.load(path, allow_pickle=False) as stored:
        return Prior(**{name: stored[name] for name in ("pi", "w", "e", "distance", "r", "phi")})


def train_one(dataset, split, out_dir, model_cfg, train_cfg, *, finalize_test=True):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output is nonempty; choose a new run directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = checked_split(dataset, split)
    device = configure_runtime(train_cfg)
    model_cfg = replace(model_cfg)
    preparation_start = time.perf_counter()
    if train_cfg.fit_chunk_length:
        model_cfg.chunk_length = fit_chunk_length(dataset, groups["train"], 256)
    prior_directory = out_dir / "cached_priors"
    _cache_training_priors(dataset, groups["train"], model_cfg, prior_directory)
    preparation_seconds = time.perf_counter() - preparation_start
    save_config(out_dir / "config.json", model_cfg, train_cfg)
    write_json(out_dir / "split.json", split)
    metadata = provenance(dataset.path if hasattr(dataset, "path") else None)
    metadata.update({"device": str(device), "synthetic": any(bool(e.get("synthetic", False)) for e in dataset.entries),
                     "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                     "training_preparation_seconds": preparation_seconds,
                     "token_cache": _has_token_cache(dataset, model_cfg.feature_buckets),
                     "train_seconds_scope": "training graph/prior file loading, sampling, encoding, forward/backward and optimizer; excludes chunk fitting, prior computation and validation",
                     "anchor_mode": model_cfg.anchor_mode, "neighbor_mode": model_cfg.neighbor_mode,
                     "training_resource_measurement": training_resource_scope(device),
                     "tokenization_excluded_from_epoch_timing": _has_token_cache(dataset, model_cfg.feature_buckets)})
    write_json(out_dir / "provenance.json", metadata)
    model = SADG(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    labels = np.array([dataset.entries[i]["label"] for i in groups["train"]], dtype=int)
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=device)
    history = []
    best = -1.
    stale = 0
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        indices = np.random.default_rng(stable_seed(train_cfg.seed, "order", epoch)).permutation(groups["train"])
        total_loss = 0.
        active_counts, edge_counts = [], []
        # Previous epoch gradients must not be a live baseline at reset time.
        optimizer.zero_grad(set_to_none=True)
        start = start_epoch_resources(device)
        for offset in range(0, len(indices), train_cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            outputs, batch_labels = [], []
            for index in indices[offset:offset + train_cfg.batch_size]:
                graph = dataset[int(index)]
                prior = _load_cached_prior(prior_directory / f"{int(index):08d}.npz")
                # Per-APK/epoch seed makes sampling replay independent of model weights and batch order.
                rng = np.random.default_rng(stable_seed(train_cfg.seed, epoch, graph.apk_id))
                active = sample_nodes(graph, prior, rng, anchors=train_cfg.anchors,
                                      fanouts=tuple(train_cfg.fanouts), budget=train_cfg.budget,
                                      anchor_mode=model_cfg.anchor_mode, neighbor_mode=model_cfg.neighbor_mode)
                outputs.append(model(graph, active=active, prior=prior))
                batch_labels.append(graph.label)
                active_counts.append(len(active))
                mask = np.zeros(len(graph.functions), dtype=bool)
                mask[active] = True
                edge_counts.append(int((mask[graph.edges[:, 0]] & mask[graph.edges[:, 1]]).sum()) if len(graph.edges) else 0)
            batch_y = torch.tensor(batch_labels, dtype=torch.float32, device=device)
            loss = sadg_loss(outputs, batch_y, weights, train_cfg.rank_weight, train_cfg.entropy_weight)
            if not torch.isfinite(loss["loss"]):
                raise FloatingPointError("Non-finite training loss")
            loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss["loss"].detach().cpu()) * len(outputs)
            # A retained loss/output keeps GPU tensors alive across batches and
            # even validation. Logging above has already copied the scalar.
            del loss, outputs, batch_y
        epoch_resources = finish_epoch_resources(device, start)
        epoch_seconds = epoch_resources["train_seconds"]
        # End the measured training phase before full-graph validation. The
        # next minibatch would clear these gradients before using them anyway.
        optimizer.zero_grad(set_to_none=True)
        val = predict(model, dataset, groups["validation"])
        score, threshold = validation_score(val)
        history.append({"epoch": epoch, "loss": total_loss / len(indices), "validation_macro_f1": score,
                        "threshold": threshold, **epoch_resources,
                        "mean_active_functions": float(np.mean(active_counts)), "mean_induced_edges": float(np.mean(edge_counts))})
        write_rows(out_dir / "history.csv", history)
        # JSONL preserves CPU memory readings as null (CSV represents them as blanks).
        write_rows(out_dir / "history.jsonl", history)
        print(f"epoch={epoch:03d} loss={history[-1]['loss']:.5f} val_macro_f1={score:.5f} train_seconds={epoch_seconds:.2f}", flush=True)
        if score > best + 1e-12:
            best, stale = score, 0
            _save_checkpoint(out_dir / "best.pt", model, model_cfg, train_cfg, threshold, epoch, score)
            write_rows(out_dir / "validation_predictions.jsonl", val)
        else:
            stale += 1
        if stale >= train_cfg.patience:
            break
    result = {"validation_macro_f1": best, "checkpoint": str(out_dir / "best.pt"), "synthetic": metadata["synthetic"]}
    result["training_resources"] = summarize_training_resources(history, device)
    # Finalization loads the selected checkpoint; do not leave the training
    # model and optimizer resident beside that second model on the GPU.
    del optimizer, model, weights
    gc.collect()  # Release any optimizer/tensor cycles before the next model is loaded.
    if finalize_test:
        result.update(finalize(dataset, split, out_dir / "best.pt", out_dir, device))
    write_json(out_dir / "summary.json", result)
    return result


def finalize(dataset, split, checkpoint, out_dir, device="cpu"):
    model, _ = load_checkpoint(checkpoint, device)
    groups = checked_split(dataset, split)
    validation = predict(model, dataset, groups["validation"])
    test = predict(model, dataset, groups["test"])
    write_rows(Path(out_dir) / "validation_predictions.jsonl", validation)
    write_rows(Path(out_dir) / "test_predictions.jsonl", test)
    result = evaluate_predictions(validation, test)
    write_json(Path(out_dir) / "metrics.json", result)
    return {"evaluation": result}


def train_selected(dataset_path, split_path, output, model_cfg=None, train_cfg=None):
    model_cfg, train_cfg = model_cfg or ModelConfig(), train_cfg or TrainConfig()
    dataset = GraphDataset(dataset_path, feature_buckets=model_cfg.feature_buckets)
    split = read_json(split_path) if not isinstance(split_path, dict) else split_path
    checked_split(dataset, split)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    token_preparation_start = time.perf_counter()
    token_cache_created = not _has_token_cache(dataset, model_cfg.feature_buckets)
    if token_cache_created:
        cache_path = cache_tokenized_dataset(dataset_path, output / "preprocessed_tokens", model_cfg.feature_buckets)
        dataset = GraphDataset(cache_path, feature_buckets=model_cfg.feature_buckets)
    preparation = {"token_cache_created": token_cache_created,
                   "token_preparation_seconds": time.perf_counter() - token_preparation_start,
                   "tokenization_version": TOKENIZER_VERSION,
                   "feature_buckets": model_cfg.feature_buckets,
                   "source_dataset": str(Path(dataset_path).resolve()),
                   "training_dataset": str(dataset.path) if hasattr(dataset, "path") else None}
    write_json(output / "preparation.json", preparation)
    candidates = train_cfg.beta_candidates or [model_cfg.beta]
    runs = []
    for index, beta in enumerate(candidates):
        if beta <= 0:
            raise ValueError("beta must be positive")
        print(f"beta candidate {index + 1}/{len(candidates)}: {beta}", flush=True)
        result = train_one(dataset, split, output / f"candidate_{index:02d}", replace(model_cfg, beta=beta), train_cfg, finalize_test=False)
        runs.append({"beta": beta, **result})
    winner = max(range(len(runs)), key=lambda i: runs[i]["validation_macro_f1"])
    import shutil
    shutil.copyfile(runs[winner]["checkpoint"], output / "best.pt")
    selected = {"selected_candidate": winner, "beta": candidates[winner], "candidates": runs,
                "selected_candidate_resources": runs[winner].get("training_resources"),
                "synthetic": runs[winner]["synthetic"], "test_used_for_selection": False}
    write_json(output / "selection.json", selected)
    selected.update(finalize(dataset, split, output / "best.pt", output, configure_runtime(train_cfg)))
    write_json(output / "summary.json", selected)
    write_json(output / "split.json", split)
    write_json(output / "provenance.json", provenance(dataset_path) | {"synthetic": selected["synthetic"],
                                                                    "anchor_mode": model_cfg.anchor_mode,
                                                                    "neighbor_mode": model_cfg.neighbor_mode,
                                                                    "selected_candidate_resources": selected["selected_candidate_resources"],
                                                                    "preparation": preparation})
    return selected

"""Shared identity checks and validation-only selection, never a shared encoder."""
from pathlib import Path
import math
import random

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F

from ..data import GraphDataset
from ..io import read_json, read_rows, write_json, write_rows, sha256, provenance
from ..metrics import compute_metrics, evaluate_predictions, select_threshold
from ..splits import validate_split
from ..resources import start_epoch_resources, finish_epoch_resources, summarize_training_resources


def load_spec(path, *, paths=False):
    if path is None:
        return {}
    if isinstance(path, dict):
        return dict(path)
    file = Path(path).resolve()
    data = read_json(file)
    if not isinstance(data, dict):
        raise ValueError("Baseline configuration/input specification must be an object")
    if paths:
        # Input specifications contain paths, not executable commands. Other
        # structured values are preserved for method-specific validation.
        for key, value in data.items():
            if isinstance(value, str):
                candidate = Path(value)
                data[key] = str((file.parent / candidate).resolve())
    return data


class Experiment:
    def __init__(self, dataset_path, split_path, output, seed=42, inputs=None):
        if type(seed) is not int or seed < 0 or seed >= 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.dataset_path = Path(dataset_path).resolve()
        self.dataset = GraphDataset(self.dataset_path)
        self.split = read_json(split_path) if not isinstance(split_path, dict) else dict(split_path)
        validate_split(self.dataset.entries, self.split, require_all=False)
        self.groups = {role: [self.dataset.id_to_index[x] for x in self.split[role]]
                       for role in ("train", "validation", "test")}
        self.output = Path(output).resolve()
        if self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError(self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.inputs = load_spec(inputs, paths=True)
        self._apks, self._verified_apks = {}, set()
        self.failures = []
        if self.inputs.get("apk_manifest"):
            manifest = Path(self.inputs["apk_manifest"]).resolve()
            seen = set()
            for row in read_rows(manifest):
                identifier = row.get("apk_id", row.get("sha256"))
                if not isinstance(identifier, str) or not identifier or identifier in seen:
                    raise ValueError("APK manifest needs unique string apk_id values")
                seen.add(identifier)
                if identifier not in self.dataset.id_to_index:
                    continue  # A frozen superset manifest may serve several splits.
                entry = self.dataset.entries[self.dataset.id_to_index[identifier]]
                if (str(row.get("sha256", "")).lower() != entry["sha256"].lower()
                        or type(row.get("label")) is not int or row["label"] != entry["label"]):
                    raise ValueError(f"Raw APK manifest identity/label mismatch: {identifier}")
                path = row.get("apk_path", row.get("path"))
                if not isinstance(path, str) or not path:
                    raise ValueError(f"Raw APK manifest has no path: {identifier}")
                self._apks[identifier] = (manifest.parent / path).resolve()
        write_json(self.output / "split.json", self.split)
        write_json(self.output / "inputs.json", self.inputs)

    def entries(self, role):
        return [self.dataset.entries[i] for i in self.groups[role]]

    def load_apk(self, apk_id):
        if apk_id not in self._apks:
            raise ValueError(f"inputs.apk_manifest must identify a raw APK for {apk_id}")
        path = self._apks[apk_id]
        if apk_id not in self._verified_apks:
            entry = self.dataset.entries[self.dataset.id_to_index[apk_id]]
            if sha256(path) != entry["sha256"].lower():
                raise ValueError(f"Raw APK SHA-256 mismatch: {apk_id}")
            self._verified_apks.add(apk_id)
        return path

    def load(self, loader, index, role):
        try:
            return loader(index)
        except Exception as exc:
            self.failures.append({"apk_id": self.dataset.entries[index]["apk_id"],
                                  "role": role, "error_type": type(exc).__name__, "error": str(exc)})
            write_rows(self.output / "feature_failures.jsonl", self.failures)
            raise  # Never silently evaluate a reduced, method-specific cohort.


def prediction_rows(context, indices, logits):
    if len(indices) != len(logits):
        raise ValueError("Prediction count differs from partition")
    rows = []
    for index, value in zip(indices, logits):
        entry = context.dataset.entries[index]
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite baseline logit")
        rows.append({"apk_id": entry["apk_id"], "label": entry["label"],
                     "logit": value, "probability": float(expit(value)),
                     "synthetic": bool(entry.get("synthetic", False))})
    return rows


def finish(context, validation_rows, test_rows, metadata=None):
    for role, rows in (("validation", validation_rows), ("test", test_rows)):
        if (len(rows) != len(context.groups[role]) or
                {r["apk_id"] for r in rows} != set(context.split[role])):
            raise ValueError(f"{role} predictions do not cover the exact fixed partition")
        for row in rows:
            entry = context.dataset.entries[context.dataset.id_to_index[row["apk_id"]]]
            if type(row["label"]) is not int or row["label"] != entry["label"]:
                raise ValueError("Baseline prediction label mismatch")
            row["synthetic"] = bool(entry.get("synthetic", False))
    result = evaluate_predictions(validation_rows, test_rows)
    write_rows(context.output / "validation_predictions.jsonl", validation_rows)
    write_rows(context.output / "test_predictions.jsonl", test_rows)
    write_json(context.output / "metrics.json", result)
    record = provenance(context.dataset_path)
    from importlib.metadata import version, PackageNotFoundError
    for package in ("androguard", "networkx", "gensim", "torchvision", "transformers"):
        try:
            record["packages"][package] = version(package)
        except PackageNotFoundError:
            record["packages"][package] = None
    root = Path(__file__).parents[1]
    record["source_sha256"] = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}
    record.update({"seed": context.seed, "method_metadata": metadata or {},
                   "test_used_for_selection": False,
                   "input_artifact_sha256": {key: sha256(value) for key, value in context.inputs.items()
                                             if isinstance(value, str) and Path(value).is_file()}})
    write_json(context.output / "provenance.json", record)
    return result


def _binary_logits(output, count):
    values = output["logits"]
    if values.shape == (count, 2):
        values = values[:, 1] - values[:, 0]
    elif values.shape == (count, 1):
        values = values[:, 0]
    if values.shape != (count,) or not torch.isfinite(values).all():
        raise ValueError("Expected one finite binary logit or two class logits per APK")
    return values


def fit_neural(context, model, load_example, train_options=None, loss_fn=None, metadata=None):
    """Model accepts a list of CPU feature objects and returns {'logits': ...}.

    All representation fitting is the caller's responsibility and must use only
    context.groups['train']. Features for test are first loaded after selection.
    loss_fn(model, output, labels) may implement a paper-specific objective.
    """
    cfg = {"epochs": 100, "patience": 10, "batch_size": 32, "lr": .001,
           "weight_decay": 0., "device": "auto", "threads": 4,
           "deterministic": True, "gradient_clip": 5., "scheduler_gamma": 1., "optimizer": "adam"}
    supplied = train_options or {}
    if set(supplied) - set(cfg):
        raise ValueError(f"Unknown external training options: {sorted(set(supplied)-set(cfg))}")
    cfg.update(supplied)
    for key in ("epochs", "patience", "batch_size", "threads"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "gradient_clip", "scheduler_gamma"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not math.isfinite(cfg["weight_decay"]) or cfg["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if type(cfg["deterministic"]) is not bool:
        raise ValueError("deterministic must be a boolean")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"], warn_only=True)
    choice = cfg["device"]
    device = torch.device("cuda" if choice == "auto" and torch.cuda.is_available()
                          else "cpu" if choice == "auto" else choice)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(context.seed)
    model.to(device)
    if cfg["optimizer"] not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    optimizer_class = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg["scheduler_gamma"])
    metadata = dict(metadata or {})
    write_json(context.output / "training_config.json", cfg)
    write_json(context.output / "method.json", metadata)
    generator = np.random.default_rng(context.seed)
    history, best, stale = [], -float("inf"), 0
    checkpoint = context.output / "model.pt"

    def predict(role):
        model.eval()
        values = []
        with torch.no_grad():
            ids = context.groups[role]
            for start in range(0, len(ids), cfg["batch_size"]):
                selected = ids[start:start + cfg["batch_size"]]
                examples = [context.load(load_example, i, role) for i in selected]
                result = model(examples)
                values.extend(_binary_logits(result, len(selected)).detach().cpu().tolist())
        return prediction_rows(context, context.groups[role], values)

    for epoch in range(cfg["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        start_time = start_epoch_resources(device)
        order = generator.permutation(context.groups["train"]).tolist()
        loss_total = 0.
        for start in range(0, len(order), cfg["batch_size"]):
            indices = order[start:start + cfg["batch_size"]]
            examples = [context.load(load_example, i, "train") for i in indices]
            labels = torch.tensor([context.dataset.entries[i]["label"] for i in indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            result = model(examples)
            _binary_logits(result, len(indices))
            if loss_fn is not None:
                loss = loss_fn(model, result, labels)
            elif result["logits"].shape == (len(indices), 2):
                loss = F.cross_entropy(result["logits"], labels)
            else:
                loss = F.binary_cross_entropy_with_logits(_binary_logits(result, len(indices)), labels.float())
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("Non-finite or nonscalar training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if hasattr(model, "after_batch"):
                with torch.no_grad():
                    model.after_batch(result, labels)
            loss_total += float(loss.detach()) * len(indices)
            del result, loss, labels, examples
        optimizer.zero_grad(set_to_none=True)
        resources = finish_epoch_resources(device, start_time)
        validation = predict("validation")
        y, p = [r["label"] for r in validation], [r["probability"] for r in validation]
        threshold = select_threshold(y, p)
        score = compute_metrics(y, p, threshold)["macro_f1"]
        history.append({"epoch": epoch + 1, "loss": loss_total / len(order),
                        "validation_macro_f1": score, "threshold": threshold, **resources})
        write_rows(context.output / "history.jsonl", history)
        if score > best + 1e-12:
            best, stale = score, 0
            torch.save({"state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "epoch": epoch + 1, "threshold": float(threshold), "seed": context.seed,
                        "training_config": cfg, "method_metadata": metadata}, checkpoint)
        else:
            stale += 1
        scheduler.step()
        if stale >= cfg["patience"]:
            break
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    validation = predict("validation")
    test = predict("test")
    write_json(context.output / "selection.json", {"epoch": saved["epoch"], "threshold": saved["threshold"],
                                                  "validation_macro_f1": best, "test_used_for_selection": False})
    resource_summary = summarize_training_resources(history, device)
    resource_summary["measurement"]["timing_scope"] = (
        "baseline feature loading (including any lazy extraction), forward/backward, clipping, optimizer and after-batch updates; "
        "excludes representation pretraining, validation, checkpoint writing and epoch-start cache clearing")
    write_json(context.output / "training_resources.json", resource_summary)
    metadata["checkpoint_sha256"] = sha256(checkpoint)
    return finish(context, validation, test, metadata)

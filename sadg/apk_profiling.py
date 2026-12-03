"""Serial raw-APK-to-decision timing; APKs are statically decoded, never executed."""
from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from .callgraph import CALL_RESOLUTION_PROFILE, EXTRACTOR_VERSION
from .data import load_graph
from .extract import extract_apk, load_sensitive_apis
from .graph import compute_prior
from .io import provenance, read_rows, sha256, write_json, write_rows
from .train import load_checkpoint, synchronize


STAGES = ("parsing_seconds", "encoding_seconds", "fcg_readout_seconds")


def _manifest_records(manifest_path, ids=None):
    manifest = Path(manifest_path).resolve()
    records, seen = [], set()
    for number, row in enumerate(read_rows(manifest), 1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {number}: expected an object")
        digest = row.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"Manifest row {number}: valid SHA-256 required")
        digest = digest.lower()
        if digest in seen:
            raise ValueError("Duplicate APK SHA-256 in profiling manifest")
        if row.get("apk_id", digest) != digest:
            raise ValueError("Raw-APK profiling uses the lowercase APK SHA-256 as apk_id")
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("Profiling manifest labels must be integer 0 or 1")
        if not isinstance(row.get("path"), str) or not row["path"]:
            raise ValueError("Every profiling record requires a raw APK path")
        nested = row.get("metadata", {})
        if not isinstance(nested, dict):
            raise ValueError("Profiling metadata must be an object")
        metadata = {**nested, **{key: value for key, value in row.items()
                               if key not in {"path", "apk_id", "label", "metadata"}}}
        metadata["sha256"] = digest
        if type(metadata.get("synthetic", False)) is not bool:
            raise ValueError("Profiling metadata.synthetic must be boolean")
        records.append({"apk_id": digest, "label": row["label"],
                        "path": (manifest.parent / row["path"]).resolve(), "metadata": metadata})
        seen.add(digest)
    if not records:
        raise ValueError("Profiling manifest is empty")
    if ids is not None:
        chosen = list(ids)
        if (not chosen or any(not isinstance(value, str) for value in chosen)
                or len(chosen) != len(set(chosen))):
            raise ValueError("Choose nonempty, unique APK identities for profiling")
        unknown = set(chosen) - seen
        if unknown:
            raise ValueError(f"Unknown profiling APK identities: {sorted(unknown)[:3]}")
        selected = set(chosen)
        records = [record for record in records if record["apk_id"] in selected]
    return records


@torch.no_grad()
def _measure_apk(model, threshold, record, taxonomy, *, apktool, timeout, device, repeat):
    """Measure one fresh extraction; return scalars only, including on failure."""
    row = {"apk_id": record["apk_id"], "label": record["label"], "repeat": repeat,
           "status": "failed", "failed_stage": None, "error_type": None, "error": None,
           "fatal_device_error": False, "failed_attempt_seconds": None,
           "functions": None, "instructions": None, "cfg_edges": None, "fcg_edges": None,
           **{name: None for name in STAGES}, "serial_apk_total_seconds": None,
           "logit": None, "probability": None, "prediction": None,
           "synthetic": bool(record["metadata"].get("synthetic", False))}
    features = prediction = graph = prior = None
    stage, started = "setup", time.perf_counter()
    t0 = None
    try:
        # A new location per attempt prevents reuse of decoded or extracted graphs.
        # Outer temporary-directory creation/cleanup is outside the success timer.
        with tempfile.TemporaryDirectory(prefix="sadg_apk_profile_") as temporary:
            graph_path = Path(temporary) / "graph.json"
            synchronize(device)
            t0 = time.perf_counter()
            stage = "parsing"
            # extract_apk checks the expected hash while reading the APK itself.
            extract_apk(record["path"], graph_path, label=record["label"],
                        sensitive_apis=taxonomy, apktool=apktool,
                        metadata=record["metadata"], timeout=timeout)
            graph = load_graph(graph_path, model.config.feature_buckets)
            if graph.apk_id != record["apk_id"] or graph.label != record["label"]:
                raise ValueError("Extracted graph identity/label differs from the manifest")
            prior = compute_prior(graph, model.config)
            active = np.arange(len(graph.functions), dtype=np.int64)
            synchronize(device)
            t1 = time.perf_counter()
            row["parsing_seconds"] = t1 - t0
            stage = "encoding"
            features = model.encode_functions(graph, active)
            synchronize(device)
            t2 = time.perf_counter()
            row["encoding_seconds"] = t2 - t1
            stage = "fcg_readout"
            prediction = model.forward_from_features(graph, features, active=active, prior=prior)
            logit = float(prediction["logit"].detach().cpu())
            if not math.isfinite(logit):
                raise ValueError("Non-finite profiling logit")
            probability = float(expit(logit))
            decision = int(probability >= threshold)
            synchronize(device)
            t3 = time.perf_counter()
            row.update({"status": "ok", "fcg_readout_seconds": t3 - t2,
                        "serial_apk_total_seconds": t3 - t0, "logit": logit,
                        "probability": probability, "prediction": decision,
                        "functions": len(active),
                        "instructions": sum(len(block) for f in graph.functions for block in f.blocks),
                        "cfg_edges": sum(len(f.edges) for f in graph.functions),
                        "fcg_edges": len(graph.edges)})
            stage = "cleanup"
    except Exception as error:
        row.update({"status": "failed", "failed_stage": stage,
                    "error_type": type(error).__name__, "error": str(error),
                    "serial_apk_total_seconds": None,
                    "failed_attempt_seconds": time.perf_counter() - (t0 if t0 is not None else started)})
        # OOM can be sample-specific. Other CUDA runtime faults may poison the
        # context; record the attempt, then stop rather than continuing blindly.
        row["fatal_device_error"] = (torch.device(device).type == "cuda"
            and isinstance(error, RuntimeError) and not isinstance(error, torch.cuda.OutOfMemoryError)
            and any(word in str(error).lower() for word in ("cuda", "device-side", "cublas", "cudnn")))
    finally:
        features = prediction = graph = prior = None
    if row["status"] != "ok" and torch.device(device).type == "cuda" and not row["fatal_device_error"]:
        try:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        except RuntimeError as error:
            row["cleanup_error"] = str(error)
            row["fatal_device_error"] = True
    return row


def _timing_summary(rows, requested_attempts):
    successful = [row for row in rows if row["status"] == "ok"]
    return {"requested_attempts": requested_attempts, "attempted": len(rows),
            "successful": len(successful), "failed": len(rows) - len(successful),
            "not_attempted": requested_attempts - len(rows),
            "success_fraction_of_attempts": len(successful) / len(rows) if rows else None,
            "aggregation": "Successful attempts only; failures are retained in timing_attempts.jsonl",
            "mean_seconds": {key: float(np.mean([row[key] for row in successful])) if successful else None
                             for key in (*STAGES, "serial_apk_total_seconds")},
            "synthetic": any(row["synthetic"] for row in rows)}


def profile_apks(manifest_path, checkpoint, sensitive_apis_path, output, *, apktool="apktool",
                 repeats=3, device="cpu", timeout=600, ids=None, warmup=1):
    """Profile raw APKs serially with a loaded model and no learned-feature cache."""
    if type(repeats) is not int or repeats < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError("repeats must be positive and warmup must be nonnegative integers")
    if type(timeout) is not int or timeout < 1:
        raise ValueError("APK decoder timeout must be a positive integer")
    records = _manifest_records(manifest_path, ids)
    taxonomy = load_sensitive_apis(sensitive_apis_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but no CUDA device is available")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Raw-APK profiling supports CPU and CUDA devices")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new profiling output directory: {output}")
    model, saved = load_checkpoint(checkpoint, device)
    model.eval()
    threshold = float(saved["threshold"])
    if not math.isfinite(threshold):
        raise ValueError("Checkpoint decision threshold must be finite")
    threads = saved.get("train_config", {}).get("threads")
    if threads is not None:
        if type(threads) is not int or threads < 1:
            raise ValueError("Checkpoint threads must be a positive integer")
        torch.set_num_threads(threads)
    scope = {"mode": "serial_raw_apk_to_decision", "includes_apk_disassembly": True,
             "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
             "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
             "model_config": saved["model_config"], "threshold": threshold,
             "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(manifest_path),
             "taxonomy_file_sha256": sha256(sensitive_apis_path),
             "taxonomy_sha256": hashlib.sha256("\n".join(sorted(taxonomy)).encode()).hexdigest(),
             "taxonomy_matches_training_verified": False,
             "taxonomy_verification_note": "The checkpoint does not bind a training taxonomy; match the recorded input taxonomy to the experiment records.",
             "extractor": EXTRACTOR_VERSION, "call_resolution_profile": CALL_RESOLUTION_PROFILE,
             "apktool": str(apktool), "decoder_timeout_seconds": timeout,
             "timeout_scope": "apktool subprocess only, not graph parsing or model inference",
             "repeats": repeats, "warmup_requested": warmup,
             "selected_apk_ids": [record["apk_id"] for record in records],
             "parsing_scope": "APK hash verification, disassembly, CFG/FCG construction, graph validation and JSON I/O, fixed tokenization, priors; includes extractor-internal temporary-directory cleanup",
             "encoding_scope": "Instruction tensor transfer and trainable IE-CFG function encoding",
             "fcg_readout_scope": "Edge/prior tensor transfer, FCG propagation, readout, classifier, CPU score transfer and threshold decision",
             "excluded": ["model/manifest/taxonomy loading", "warmup", "result logging", "outer profiling temporary-directory setup/cleanup"],
             "stage_boundaries_synchronized": True, "fresh_extraction_per_attempt": True,
             "function_vector_cache": False, "os_file_cache_cleared": False,
             "provenance": provenance(), "status": "running"}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "timing_scope.json", scope)
    rows, warmup_rows = [], []
    requested = len(records) * repeats
    write_rows(output / "timing_attempts.jsonl", [])
    write_rows(output / "warmup_attempts.jsonl", [])

    def append_attempt(name, row):
        # Keep completed attempts available after interruption without rewriting
        # an ever-growing table after each APK. Logging is outside all timers.
        with (output / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def save_records(status):
        write_rows(output / "timing_attempts.jsonl", rows)
        write_rows(output / "warmup_attempts.jsonl", warmup_rows)
        successful = [row for row in rows if row["status"] == "ok"]
        if successful:
            write_rows(output / "timing.csv", successful)
        summary = _timing_summary(rows, requested)
        summary.update({"status": status, "warmup_attempted": len(warmup_rows),
                        "warmup_failed": sum(row["status"] != "ok" for row in warmup_rows)})
        write_json(output / "timing_summary.json", summary)
        scope["status"] = status
        write_json(output / "timing_scope.json", scope)

    if warmup:
        warmed = False
        for record in records:
            for index in range(warmup):
                row = _measure_apk(model, threshold, record, taxonomy, apktool=apktool,
                                   timeout=timeout, device=device, repeat=index)
                warmup_rows.append(row)
                append_attempt("warmup_attempts.jsonl", row)
                if row["fatal_device_error"]:
                    save_records("fatal_device_error")
                    raise RuntimeError("CUDA warmup failed; inspect warmup_attempts.jsonl")
                if row["status"] != "ok":
                    break
            else:
                warmed = True
                break
        if not warmed:
            save_records("warmup_failed")
            raise RuntimeError("No APK completed warmup; inspect warmup_attempts.jsonl")
    for record in records:
        for repeat in range(repeats):
            row = _measure_apk(model, threshold, record, taxonomy, apktool=apktool,
                               timeout=timeout, device=device, repeat=repeat)
            rows.append(row)
            append_attempt("timing_attempts.jsonl", row)
            if row["fatal_device_error"]:
                save_records("fatal_device_error")
                raise RuntimeError("CUDA profiling failed; inspect timing_attempts.jsonl")
    successful = sum(row["status"] == "ok" for row in rows)
    save_records("complete" if successful == requested else "partial" if successful else "failed")
    if not successful:
        raise RuntimeError("No raw APK profiling attempt succeeded; inspect timing_attempts.jsonl")
    return rows

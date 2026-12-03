"""Batch static preprocessing from a frozen, researcher-supplied APK manifest."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
from .data import build_index, load_graph
from .extract import extract_apk, load_sensitive_apis
from .callgraph import CALL_RESOLUTION_PROFILE, EXTRACTOR_VERSION
from .io import read_json, read_rows, sha256, write_json, write_rows
from .splits import deduplicate_entries, label_from_vt, validate_entries


def prepare_manifest(manifest_path, taxonomy_path, output, *, apktool="apktool", workers=2, timeout=600, resume=False):
    """No network labeling and no APK execution. Retained APK hashes verified.

    Every row supplies path, sha256, package, certificate, timestamp, family
    (malware), positive_retained_engines, vt_snapshot. Gray-zone rows and
    duplicates are logged. One version retained per package/certificate pair.
    """
    if workers < 1 or timeout <= 0:
        raise ValueError("workers and timeout must be positive")
    manifest = Path(manifest_path).resolve()
    taxonomy = load_sensitive_apis(taxonomy_path)
    output = Path(output).resolve()
    config = {"manifest_sha256": sha256(manifest), "taxonomy_sha256": hashlib.sha256("\n".join(sorted(taxonomy)).encode()).hexdigest(),
              "apktool": str(apktool), "timeout": timeout, "preparation_schema": 3,
              "extractor": EXTRACTOR_VERSION, "call_resolution_profile": CALL_RESOLUTION_PROFILE}
    if output.exists() and any(output.iterdir()):
        if not resume or not (output / "preparation_config.json").exists():
            raise FileExistsError("Use a new output directory, or --resume for a matching batch")
        if read_json(output / "preparation_config.json") != config:
            raise ValueError("Preparation resume config/manifest/taxonomy mismatch")
    output.mkdir(parents=True, exist_ok=True)
    (output / "graphs").mkdir(exist_ok=True)
    (output / "_pending").mkdir(exist_ok=True)
    write_json(output / "preparation_config.json", config)
    retained_input, exclusions = [], []
    for row_number, record in enumerate(read_rows(manifest)):
        if not record.get("vt_snapshot"):
            raise ValueError("Every APK needs its frozen VirusTotal snapshot identifier/date")
        count = record.get("positive_retained_engines")
        if isinstance(count, str) and count.isdigit():
            count = int(count)
        label = label_from_vt(count)
        if label is None:
            exclusions.append({"row": row_number, "sha256": record.get("sha256"), "reason": "VT_gray_zone"})
            continue
        if "label" in record and int(record["label"]) != label:
            raise ValueError("Provided label disagrees with frozen VT threshold rule")
        record = dict(record)
        path = (manifest.parent / record["path"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        record.update({"apk_id": str(record["sha256"]).lower() + f"-row-{row_number}", "label": label,
                       "sha256": str(record["sha256"]).lower(), "positive_retained_engines": count,
                       "source_apk": str(path), "synthetic": False})
        retained_input.append(record)
    retained, duplicates = deduplicate_entries(retained_input) if retained_input else ([], [])
    exclusions.extend(duplicates)
    write_rows(output / "excluded_manifest_rows.jsonl", exclusions)
    write_rows(output / "retained_manifest.jsonl", retained)
    previous_hashes = {}
    if resume and (output / "index.jsonl").is_file():
        previous_hashes = {row["apk_id"]: row.get("graph_sha256") for row in read_rows(output / "index.jsonl")}
    # An interrupted/failed rerun must not expose a stale successful index.
    (output / "index.jsonl").write_text("", encoding="utf-8")

    def check_graph(path, record, expected_hash=None):
        existing = load_graph(path, expected_sha256=expected_hash)
        digest = record["sha256"]
        if existing.apk_id != digest or existing.label != record["label"]:
            raise ValueError("Extracted graph identity/label mismatch")
        if existing.metadata.get("taxonomy_sha256") != config["taxonomy_sha256"]:
            raise ValueError("Extracted graph taxonomy mismatch")
        if (existing.metadata.get("extractor") != EXTRACTOR_VERSION or
                existing.metadata.get("call_resolution_profile") != CALL_RESOLUTION_PROFILE):
            raise ValueError("Extracted graph call-resolution version mismatch; re-extract with the current analyzer")
        for key in ("sha256", "package", "certificate", "timestamp", "family", "synthetic", "vt_snapshot", "positive_retained_engines"):
            if key in record and existing.metadata.get(key) != record[key]:
                raise ValueError(f"Extracted graph manifest metadata mismatch: {key}")
        return existing

    def work(record):
        digest = record["sha256"]
        dest = output / "graphs" / f"{digest}.json"
        pending = output / "_pending" / f"{digest}.json"
        started = time.perf_counter()
        repaired = None
        try:
            # Verify even on resume; an old graph cannot authenticate replaced
            # source bytes at the same path.
            if sha256(record["source_apk"]) != digest:
                raise ValueError("Source APK SHA-256 does not match frozen manifest")
            if resume and dest.exists():
                try:
                    check_graph(dest, record, previous_hashes.get(digest))
                    return {"apk_id": digest, "status": "resumed", "graph": str(dest)}
                except (ValueError, OSError, TypeError, KeyError) as error:
                    repaired = f"{type(error).__name__}: {error}"
            metadata = {key: value for key, value in record.items() if key not in {"path", "source_apk", "apk_id", "label"}}
            extract_apk(record["source_apk"], pending, label=record["label"], sensitive_apis=taxonomy,
                        apktool=str(apktool), metadata=metadata, timeout=timeout)
            check_graph(pending, record)
            pending.replace(dest)
            return {"apk_id": digest, "status": "ok", "graph": str(dest),
                    "static_extraction_seconds": time.perf_counter() - started,
                    **({"resume_repaired": repaired} if repaired else {})}
        except Exception as error:
            cleanup_error = None
            try:
                if pending.exists():
                    pending.unlink()
            except OSError as cleanup:
                cleanup_error = str(cleanup)
            return {"apk_id": digest, "status": "failed", "error": f"{type(error).__name__}: {error}",
                    "static_extraction_seconds": time.perf_counter() - started,
                    **({"pending_cleanup_error": cleanup_error} if cleanup_error else {})}

    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(work, row) for row in retained]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            write_rows(output / "extraction_log.jsonl", sorted(results, key=lambda row: row["apk_id"]))
            print(f"static extraction {len(results)}/{len(retained)}: {result['apk_id'][:12]} {result['status']}", flush=True)
    if not results:
        write_rows(output / "extraction_log.jsonl", [])
    successful = sorted(r["graph"] for r in results if r["status"] in {"ok", "resumed"})
    write_json(output / "preparation_summary.json", {"successful": len(successful), "attempted": len(retained),
               "failed": len(retained) - len(successful), "excluded_before_extraction": len(exclusions),
               "APK_execution_performed": False, "dataset_requires_new_prespecified_splits": True})
    if not successful:
        raise ValueError("No APK was successfully extracted; inspect extraction_log.jsonl and excluded_manifest_rows.jsonl")
    entries = build_index(output, successful)
    try:
        validate_entries(entries)
    except Exception:
        (output / "index.jsonl").write_text("", encoding="utf-8")
        raise
    return entries

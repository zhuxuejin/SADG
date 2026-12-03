import copy
import hashlib
import json
from pathlib import Path

import pytest

from sadg.data import GraphDataset, graph_from_dict, save_graph
from sadg.io import read_json, read_rows, write_rows
from sadg.prepare import prepare_manifest
from sadg.callgraph import CALL_RESOLUTION_PROFILE, EXTRACTOR_VERSION


def fixture_inputs(tmp_path, count=3):
    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text("Landroid/Test;->sensitive()V\n")
    rows = []
    for index in range(count):
        apk = tmp_path / f"source-{index}.apk"
        apk.write_bytes(f"NOT AN APK: mocked extraction fixture {index}".encode())
        rows.append({"path": apk.name, "sha256": hashlib.sha256(apk.read_bytes()).hexdigest(),
                     "package": f"test.package{index}", "certificate": f"certificate-{index}",
                     "timestamp": f"2024-01-{index + 1:02d}T00:00:00Z", "family": "family-a" if index % 2 else None,
                     "positive_retained_engines": 5 if index % 2 else 0, "vt_snapshot": "frozen-test-fixture"})
    manifest = tmp_path / "manifest.jsonl"
    write_rows(manifest, rows)
    return manifest, taxonomy, rows


def mocked_extractor(calls, failures=(), corrupt_successes=()):
    def extract(source, output, *, label, sensitive_apis, metadata, **kwargs):
        name = Path(source).name
        calls.append(name)
        if name in failures:
            Path(output).write_text("partially-written-invalid-json")
            raise RuntimeError("mock extraction failure")
        if name in corrupt_successes:
            Path(output).write_text("extractor-returned-but-invalid")
            return None
        meta = dict(metadata)
        meta.update(extractor=EXTRACTOR_VERSION, call_resolution_profile=CALL_RESOLUTION_PROFILE)
        meta["taxonomy_sha256"] = hashlib.sha256("\n".join(sorted(sensitive_apis)).encode()).hexdigest()
        obj = {"schema_version": 1, "apk_id": metadata["sha256"], "label": label, "metadata": meta,
               "functions": [{"function_id": "Ltest/A;->run()V", "blocks": [["return-void"]],
                              "edges": [], "sensitive": False}], "calls": []}
        graph = graph_from_dict(obj)
        save_graph(graph, output)
        return graph
    return extract


def test_prepare_partial_failures_dedup_and_gray_zone(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=4)
    rows[3]["positive_retained_engines"] = 3
    rows.append(copy.deepcopy(rows[0]))
    write_rows(manifest, rows)
    calls = []
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor(calls, failures={"source-2.apk"}))
    output = tmp_path / "prepared"
    entries = prepare_manifest(manifest, taxonomy, output)
    assert len(entries) == 2
    assert sorted(calls) == ["source-0.apk", "source-1.apk", "source-2.apk"]
    assert len(GraphDataset(output)) == 2
    assert len(read_rows(output / "excluded_manifest_rows.jsonl")) == 2
    statuses = [row["status"] for row in read_rows(output / "extraction_log.jsonl")]
    assert statuses.count("failed") == 1
    assert not list((output / "_pending").glob("*.json"))
    assert len(list((output / "graphs").glob("*.json"))) == 2


def test_prepare_valid_resume_skips_extraction_and_repairs_corrupt_graph(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=2)
    calls = []
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor(calls))
    output = tmp_path / "prepared"
    first = prepare_manifest(manifest, taxonomy, output)
    assert len(calls) == 2
    prepare_manifest(manifest, taxonomy, output, resume=True)
    assert len(calls) == 2
    assert all(row["status"] == "resumed" for row in read_rows(output / "extraction_log.jsonl"))
    target = output / first[0]["path"]
    target.write_text("broken-json")
    prepare_manifest(manifest, taxonomy, output, resume=True)
    assert len(calls) == 3
    assert len(GraphDataset(output)) == 2
    assert any("resume_repaired" in row for row in read_rows(output / "extraction_log.jsonl"))


def test_resume_rechecks_source_hash_and_invalidates_stale_index(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=1)
    calls = []
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor(calls))
    output = tmp_path / "prepared"
    prepare_manifest(manifest, taxonomy, output)
    (tmp_path / rows[0]["path"]).write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="No APK"):
        prepare_manifest(manifest, taxonomy, output, resume=True)
    assert len(calls) == 1
    assert not (output / "index.jsonl").read_text()
    log = read_rows(output / "extraction_log.jsonl")
    assert log[0]["status"] == "failed" and "SHA-256" in log[0]["error"]
    assert read_json(output / "preparation_summary.json")["failed"] == 1


def test_corrupt_extractor_success_not_indexed(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=2)
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor([], corrupt_successes={"source-0.apk"}))
    output = tmp_path / "prepared"
    entries = prepare_manifest(manifest, taxonomy, output)
    assert len(entries) == 1 and entries[0]["sha256"] == rows[1]["sha256"]
    assert len(list((output / "graphs").glob("*.json"))) == 1


def test_all_gray_zone_has_exclusions_and_no_usable_index(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=1)
    rows[0]["positive_retained_engines"] = 2
    write_rows(manifest, rows)
    calls = []
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor(calls))
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="No APK"):
        prepare_manifest(manifest, taxonomy, output)
    assert calls == []
    assert read_rows(output / "excluded_manifest_rows.jsonl")[0]["reason"] == "VT_gray_zone"
    assert not (output / "index.jsonl").read_text()


def test_resume_manifest_change_is_rejected(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=1)
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor([]))
    output = tmp_path / "prepared"
    prepare_manifest(manifest, taxonomy, output)
    rows[0]["vt_snapshot"] = "changed"
    write_rows(manifest, rows)
    with pytest.raises(ValueError, match="resume config"):
        prepare_manifest(manifest, taxonomy, output, resume=True)


def test_resume_old_extraction_profile_is_rejected_before_reading_graphs(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=1)
    calls = []
    monkeypatch.setattr("sadg.prepare.extract_apk", mocked_extractor(calls))
    output = tmp_path / "prepared"
    prepare_manifest(manifest, taxonomy, output)
    config_path = output / "preparation_config.json"
    config = read_json(config_path)
    config["extractor"] = "sadg-direct-smali-v1"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="resume config"):
        prepare_manifest(manifest, taxonomy, output, resume=True)
    assert len(calls) == 1


def test_extractor_cannot_return_a_graph_from_an_old_profile(tmp_path, monkeypatch):
    manifest, taxonomy, rows = fixture_inputs(tmp_path, count=1)
    current = mocked_extractor([])
    def stale(*args, **kwargs):
        graph = current(*args, **kwargs)
        graph.metadata["call_resolution_profile"] = "declared-target-only"
        save_graph(graph, args[1])
        return graph
    monkeypatch.setattr("sadg.prepare.extract_apk", stale)
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="No APK"):
        prepare_manifest(manifest, taxonomy, output)
    assert "version mismatch" in read_rows(output / "extraction_log.jsonl")[0]["error"]

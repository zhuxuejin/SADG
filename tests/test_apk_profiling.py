"""Raw-APK profiling contract tests using only mocked extraction and models.

No real APK, apktool process, checkpoint tensor, or CUDA device is needed.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sadg import apk_profiling as profiling
from sadg.cli import main


FIRST = "a" * 64
SECOND = "b" * 64
UNKNOWN = "c" * 64


def manifest_row(identity=FIRST, label=1, **extra):
    return {"sha256": identity, "path": f"raw/{identity}.apk", "label": label, **extra}


def write_manifest(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def forbid_external_execution_and_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Mock profiler tests must not start a subprocess or use CUDA")

    monkeypatch.setattr("subprocess.run", forbidden)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats",
                 "memory_allocated", "max_memory_allocated", "get_device_name"):
        monkeypatch.setattr(torch.cuda, name, forbidden)


@pytest.fixture
def pipeline(monkeypatch):
    state = SimpleNamespace(events=[], extracts=[], loaded_buckets=[], time=0.,
                            graphs={}, failed_ids=set(), fail_stage=None,
                            decisions=0, features=[], eval_calls=0)

    def advance(name, duration=0.):
        state.events.append(name)
        state.time += duration

    def clock():
        state.events.append("timer")
        return state.time

    class Scalar:
        def detach(self):
            advance("detach")
            return self

        def cpu(self):
            advance("cpu_transfer", 13.)
            return self

        def __float__(self):
            advance("cpu_scalar")
            return 0.

    class Model:
        config = SimpleNamespace(feature_buckets=113)

        def eval(self):
            state.eval_calls += 1
            return self

        def encode_functions(self, graph, active):
            assert not torch.is_grad_enabled()
            assert list(active) == [0, 1]
            advance("encoding", 7.)
            if state.fail_stage == "encoding":
                raise RuntimeError("mock encoding failure")
            features = object()
            state.features.append(features)
            return features

        def forward_from_features(self, graph, features, *, active, prior):
            assert not torch.is_grad_enabled()
            assert features is state.features[-1]
            assert list(active) == [0, 1]
            assert prior is state.prior
            advance("fcg_readout", 11.)
            if state.fail_stage == "fcg_readout":
                raise RuntimeError("mock classifier failure")
            return {"logit": Scalar()}

    state.model = Model()
    state.prior = object()

    def extract(path, destination, *, label, sensitive_apis, apktool, metadata, timeout):
        assert sensitive_apis == {"Lexample/Api;->sensitive()V"}
        assert apktool == "mock-apktool" and timeout == 19
        state.extracts.append({"path": Path(path), "destination": Path(destination),
                               "metadata": dict(metadata), "label": label})
        advance("extract", 2.)
        if metadata["sha256"] in state.failed_ids or state.fail_stage == "parsing":
            raise FileNotFoundError("mock missing APK")
        state.graphs[Path(destination)] = SimpleNamespace(
            apk_id=metadata["sha256"], label=label, edges=[(0, 1)],
            functions=[SimpleNamespace(blocks=[[[1], [2]], [[3]]], edges=[(0, 1)]),
                       SimpleNamespace(blocks=[[[4]]], edges=[])])

    def load_graph(path, feature_buckets):
        state.loaded_buckets.append(feature_buckets)
        advance("load_graph", 3.)
        return state.graphs[Path(path)]

    def prior(graph, config):
        assert config is state.model.config
        advance("prior", 5.)
        return state.prior

    def probability(logit):
        assert logit == 0.
        advance("probability")
        state.decisions += 1
        return .5

    def synchronize(device):
        assert torch.device(device).type == "cpu"
        advance("sync")

    monkeypatch.setattr(profiling, "extract_apk", extract)
    monkeypatch.setattr(profiling, "load_graph", load_graph)
    monkeypatch.setattr(profiling, "compute_prior", prior)
    monkeypatch.setattr(profiling, "synchronize", synchronize)
    monkeypatch.setattr(profiling, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(profiling, "expit", probability)
    monkeypatch.setattr(profiling, "load_checkpoint", lambda *_: (state.model, {
        "threshold": .5, "model_config": {"feature_buckets": 113}, "train_config": {}}))
    monkeypatch.setattr(profiling, "load_sensitive_apis", lambda _: {"Lexample/Api;->sensitive()V"})
    monkeypatch.setattr(profiling, "sha256", lambda _: "d" * 64)
    monkeypatch.setattr(profiling, "provenance", lambda: {"mock": True})
    return state


def run_profile(manifest, output, **options):
    return profiling.profile_apks(manifest, "mock-checkpoint.pt", "mock-taxonomy.txt", output,
                                  apktool="mock-apktool", timeout=19, device="cpu", **options)


def test_raw_extraction_repeats_include_warmup_and_never_reuse_graphs(tmp_path, pipeline):
    manifest = write_manifest(tmp_path / "manifest.jsonl", [manifest_row(), manifest_row(SECOND, 0)])
    output = tmp_path / "profile"
    rows = run_profile(manifest, output, repeats=3, warmup=2)

    assert len(rows) == 6
    assert len(pipeline.extracts) == 8
    assert [row["metadata"]["sha256"] for row in pipeline.extracts] == [FIRST] * 5 + [SECOND] * 3
    assert len({row["destination"] for row in pipeline.extracts}) == 8
    assert pipeline.loaded_buckets == [113] * 8
    assert pipeline.decisions == 8
    assert pipeline.eval_calls == 1
    assert all(row["status"] == "ok" for row in rows)
    for row in rows:
        assert row["parsing_seconds"] == 10.
        assert row["encoding_seconds"] == 7.
        assert row["fcg_readout_seconds"] == 24.
        assert row["serial_apk_total_seconds"] == sum(row[key] for key in profiling.STAGES) == 41.
        assert row["probability"] == .5 and row["prediction"] == 1
        assert (row["functions"], row["instructions"], row["cfg_edges"], row["fcg_edges"]) == (2, 4, 1, 1)
    summary = read_json(output / "timing_summary.json")
    assert (summary["attempted"], summary["successful"], summary["warmup_attempted"]) == (6, 6, 2)
    assert summary["status"] == "complete"
    assert len(read_jsonl(output / "warmup_attempts.jsonl")) == 2
    scope = read_json(output / "timing_scope.json")
    assert scope["selected_apk_ids"] == [FIRST, SECOND]
    assert scope["gpu"] is None
    assert scope["fresh_extraction_per_attempt"] is True
    assert scope["function_vector_cache"] is False


def test_stage_timers_include_cpu_probability_return_and_follow_sync(tmp_path, pipeline):
    record = {"apk_id": FIRST, "label": 1, "path": tmp_path / "unused.apk",
              "metadata": {"sha256": FIRST}}
    row = profiling._measure_apk(pipeline.model, .6, record, {"Lexample/Api;->sensitive()V"},
                                 apktool="mock-apktool", timeout=19, device="cpu", repeat=0)
    assert pipeline.events == [
        "timer", "sync", "timer", "extract", "load_graph", "prior", "sync", "timer",
        "encoding", "sync", "timer", "fcg_readout", "detach", "cpu_transfer", "cpu_scalar",
        "probability", "sync", "timer"]
    assert row["fcg_readout_seconds"] == 24.
    assert row["serial_apk_total_seconds"] == 41.
    assert row["probability"] == .5 and row["prediction"] == 0


@pytest.mark.parametrize("stage,elapsed,completed", [
    ("parsing", 2., []), ("encoding", 17., ["parsing_seconds"]),
    ("fcg_readout", 28., ["parsing_seconds", "encoding_seconds"])])
def test_failure_rows_preserve_completed_stages_without_success_total(tmp_path, pipeline, stage, elapsed, completed):
    pipeline.fail_stage = stage
    record = {"apk_id": FIRST, "label": 1, "path": tmp_path / "unused.apk",
              "metadata": {"sha256": FIRST}}
    row = profiling._measure_apk(pipeline.model, .5, record, {"Lexample/Api;->sensitive()V"},
                                 apktool="mock-apktool", timeout=19, device="cpu", repeat=0)
    assert row["status"] == "failed" and row["failed_stage"] == stage
    assert row["fatal_device_error"] is False
    assert row["failed_attempt_seconds"] == elapsed
    assert row["serial_apk_total_seconds"] is None
    assert row["prediction"] is None
    for key in profiling.STAGES:
        assert (row[key] is not None) == (key in completed)


def test_failed_apks_are_retained_and_warmup_can_choose_next_apk(tmp_path, pipeline):
    pipeline.failed_ids.add(FIRST)
    manifest = write_manifest(tmp_path / "manifest.jsonl", [manifest_row(), manifest_row(SECOND, 0)])
    output = tmp_path / "profile"
    rows = run_profile(manifest, output, repeats=2, warmup=2)
    assert len(pipeline.extracts) == 7
    assert [row["status"] for row in rows] == ["failed", "failed", "ok", "ok"]
    warmup = read_jsonl(output / "warmup_attempts.jsonl")
    assert [(row["apk_id"], row["status"]) for row in warmup] == [
        (FIRST, "failed"), (SECOND, "ok"), (SECOND, "ok")]
    assert len(read_jsonl(output / "timing_attempts.jsonl")) == 4
    summary = read_json(output / "timing_summary.json")
    assert summary["status"] == "partial"
    assert (summary["successful"], summary["failed"], summary["not_attempted"]) == (2, 2, 0)
    assert summary["warmup_attempted"] == 3 and summary["warmup_failed"] == 1
    assert summary["mean_seconds"]["serial_apk_total_seconds"] == 41.


@pytest.mark.parametrize("warmup,expected_attempts,expected_status", [(0, 2, "failed"), (1, 0, "warmup_failed")])
def test_all_failures_are_written_before_error_and_never_report_nan(tmp_path, pipeline, warmup, expected_attempts, expected_status):
    pipeline.failed_ids.add(FIRST)
    manifest = write_manifest(tmp_path / "manifest.jsonl", [manifest_row()])
    output = tmp_path / "profile"
    with pytest.raises(RuntimeError, match="No"):
        run_profile(manifest, output, repeats=2, warmup=warmup)
    summary = read_json(output / "timing_summary.json")
    assert summary["status"] == expected_status
    assert summary["attempted"] == expected_attempts
    assert summary["not_attempted"] == 2 - expected_attempts
    assert all(value is None for value in summary["mean_seconds"].values())
    assert len(read_jsonl(output / "timing_attempts.jsonl")) == expected_attempts
    assert "NaN" not in (output / "timing_summary.json").read_text(encoding="utf-8")


def test_manifest_hash_normalization_metadata_and_selection_preserve_input_order(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.jsonl", [
        manifest_row(FIRST.upper(), metadata={"family": "example", "sha256": "stale"}),
        manifest_row(SECOND, 0)])
    records = profiling._manifest_records(manifest, [SECOND, FIRST])
    assert [record["apk_id"] for record in records] == [FIRST, SECOND]
    assert records[0]["metadata"]["sha256"] == FIRST
    assert records[0]["metadata"]["family"] == "example"
    assert records[0]["path"] == (tmp_path / f"raw/{FIRST.upper()}.apk").resolve()


@pytest.mark.parametrize("ids", [[], [FIRST, FIRST], [UNKNOWN], [None]])
def test_invalid_selected_cohort_never_falls_back_to_entire_manifest(tmp_path, ids):
    manifest = write_manifest(tmp_path / "manifest.jsonl", [manifest_row()])
    with pytest.raises(ValueError):
        profiling._manifest_records(manifest, ids)


@pytest.mark.parametrize("rows", [
    [manifest_row(), manifest_row(FIRST.upper())],
    [{"path": "a.apk", "label": 1}],
    [manifest_row("z" * 64)],
    [manifest_row("a" * 63)],
    [manifest_row(label=True)],
    [manifest_row(label="malware")],
    [manifest_row(path="")],
    [manifest_row(metadata="not-an-object")],
    [manifest_row(apk_id="different")],
    []])
def test_bad_manifest_rows_are_rejected_before_extraction(tmp_path, pipeline, rows):
    manifest = write_manifest(tmp_path / "manifest.jsonl", rows)
    with pytest.raises(ValueError):
        run_profile(manifest, tmp_path / "profile", warmup=0)
    assert pipeline.extracts == []


def test_selected_cohort_controls_both_warmup_and_measured_attempts(tmp_path, pipeline):
    manifest = write_manifest(tmp_path / "manifest.jsonl", [manifest_row(), manifest_row(SECOND, 0)])
    output = tmp_path / "profile"
    rows = run_profile(manifest, output, ids=[SECOND], warmup=1, repeats=2)
    assert len(rows) == 2
    assert [row["metadata"]["sha256"] for row in pipeline.extracts] == [SECOND] * 3
    assert read_json(output / "timing_scope.json")["selected_apk_ids"] == [SECOND]


def test_cli_forwards_explicit_raw_apk_arguments_and_test_split(tmp_path, monkeypatch):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [FIRST], "validation": [], "test": [SECOND]}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(profiling, "profile_apks", lambda *args, **kwargs: calls.append((args, kwargs)))
    main(["profile-apks", "manifest.csv", "model.pt", "apis.txt", "results",
          "--split", str(split), "--device", "cpu", "--repeats", "4", "--warmup", "2",
          "--apktool", "mock-tool.jar", "--timeout", "27"])
    assert calls == [(("manifest.csv", "model.pt", "apis.txt", "results"), {
        "apktool": "mock-tool.jar", "timeout": 27, "device": "cpu", "repeats": 4,
        "warmup": 2, "ids": [SECOND]})]


def test_cli_default_raw_apk_arguments_do_not_select_a_cohort(monkeypatch):
    calls = []
    monkeypatch.setattr(profiling, "profile_apks", lambda *args, **kwargs: calls.append((args, kwargs)))
    main(["profile-apks", "manifest.csv", "model.pt", "apis.txt", "results"])
    assert calls[0][1] == {"apktool": "apktool", "timeout": 600, "device": "cpu",
                          "repeats": 3, "warmup": 1, "ids": None}

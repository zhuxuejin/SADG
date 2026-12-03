"""Training resource boundaries; CUDA is mocked and no GPU is required."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
import weakref

import numpy as np
import pytest
import torch

from sadg.config import ModelConfig, TrainConfig
import sadg.resources as resources
import sadg.train as training
from sadg.tokenize import TOKENIZER_VERSION


def test_cuda_peaks_are_reset_after_cache_cleanup_and_end_before_validation(monkeypatch):
    events = []

    class FakeCuda:
        allocated = 2_000_000_000
        reserved = 3_221_225_472

        def synchronize(self, device):
            events.append(("sync", str(device)))

        @contextmanager
        def device(self, device):
            events.append(("device", str(device)))
            yield

        def empty_cache(self):
            events.append("clear_inactive_cache")

        def reset_peak_memory_stats(self, device):
            events.append(("reset", str(device)))

        def max_memory_allocated(self, device):
            events.append("read_allocated")
            return self.allocated

        def max_memory_reserved(self, device):
            events.append("read_reserved")
            return self.reserved

    cuda = FakeCuda()
    monkeypatch.setattr(resources.torch, "cuda", cuda)
    ticks = iter((10., 12.5))

    def clock():
        events.append("clock")
        return next(ticks)

    monkeypatch.setattr(resources.time, "perf_counter", clock)
    start = resources.start_epoch_resources("cuda:1")
    events.append("training")
    row = resources.finish_epoch_resources("cuda:1", start)
    # Later validation usage must not change already captured training peaks.
    cuda.allocated = 9_000_000_000
    summary = resources.summarize_training_resources([row], "cuda:1")
    assert events == [
        ("sync", "cuda:1"), ("device", "cuda:1"), "clear_inactive_cache",
        ("reset", "cuda:1"), "clock", "training", ("sync", "cuda:1"),
        "clock", "read_allocated", "read_reserved",
    ]
    assert row["train_seconds"] == 2.5
    assert row["cuda_peak_allocated_bytes"] == 2_000_000_000
    assert row["cuda_peak_allocated_gb"] == 2.
    assert row["cuda_peak_reserved_gib"] == 3.
    assert summary["max_cuda_peak_allocated_bytes"] == 2_000_000_000
    scope = summary["measurement"]
    assert scope["gb_bytes"] == 10**9 and scope["gib_bytes"] == 2**30
    assert "outside the timer" in scope["cache_policy"]
    assert "not device-wide" in scope["memory_scope"]


def test_cpu_resource_values_are_null_and_never_query_cuda(monkeypatch):
    class NoCudaCalls:
        def __getattr__(self, name):
            raise AssertionError(f"CPU measurement called CUDA: {name}")

    monkeypatch.setattr(resources.torch, "cuda", NoCudaCalls())
    ticks = iter((1., 4., 10., 15.))
    monkeypatch.setattr(resources.time, "perf_counter", lambda: next(ticks))
    rows = []
    for _ in range(2):
        start = resources.start_epoch_resources("cpu")
        rows.append(resources.finish_epoch_resources("cpu", start))
    summary = resources.summarize_training_resources(rows, "cpu")
    assert summary["epochs_completed"] == 2
    assert summary["total_train_seconds"] == 8.
    assert summary["mean_epoch_train_seconds"] == 4.
    assert all(value is None for row in rows for key, value in row.items() if key.startswith("cuda_"))
    assert all(value is None for key, value in summary.items() if key.startswith("max_cuda_"))
    # JSON preserves missing measurements as null rather than a measured zero.
    assert '"max_cuda_peak_allocated_bytes": null' in json.dumps(summary)


def test_summary_uses_largest_training_peak_and_keeps_missing_measurements_unknown():
    rows = [
        {"train_seconds": 2., "cuda_peak_allocated_bytes": 100, "cuda_peak_reserved_bytes": 300},
        {"train_seconds": 4., "cuda_peak_allocated_bytes": 200, "cuda_peak_reserved_bytes": 250},
    ]
    summary = resources.summarize_training_resources(rows, "cuda")
    assert summary["max_cuda_peak_allocated_bytes"] == 200
    assert summary["max_cuda_peak_reserved_bytes"] == 300
    rows[1]["cuda_peak_allocated_bytes"] = None
    assert resources.summarize_training_resources(rows, "cuda")["max_cuda_peak_allocated_bytes"] is None
    with pytest.raises(ValueError, match="measured training epoch"):
        resources.summarize_training_resources([], "cpu")


def test_checkpoint_state_stays_on_cpu_when_model_uses_cuda(monkeypatch):
    calls = []
    checkpoint = {"model_config": {}, "state_dict": {"fixture": "cpu state"},
                  "tokenization_version": TOKENIZER_VERSION}

    def load(path, *, map_location, weights_only):
        calls.append((map_location, weights_only))
        return checkpoint

    class FakeModel:
        def to(self, device):
            calls.append(("model_device", device))
            return self

        def load_state_dict(self, state):
            assert state is checkpoint["state_dict"]

        def eval(self):
            return self

    monkeypatch.setattr(training.torch, "load", load)
    monkeypatch.setattr(training, "SADG", lambda config: FakeModel())
    _, returned = training.load_checkpoint("unused.pt", "cuda:1")
    assert calls == [("cpu", True), ("model_device", "cuda:1")]
    assert returned is checkpoint


def test_training_releases_batch_tensors_and_finishes_measurement_before_validation(tmp_path, monkeypatch):
    events, output_refs, model_refs, sampling_modes = [], [], [], []

    class Dataset:
        entries = [{"apk_id": f"g{i}", "label": i % 2, "synthetic": True} for i in range(6)]

        def __getitem__(self, index):
            return SimpleNamespace(apk_id=f"g{index}", label=index % 2, functions=[object()],
                                   edges=np.empty((0, 2), dtype=np.int64))

    class TinyModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.2))
            model_refs.append(weakref.ref(self))

        def forward(self, graph, **kwargs):
            assert all(ref() is None for ref in output_refs), "Previous batch output is still resident"
            logit = self.weight * 2
            output_refs.append(weakref.ref(logit))
            return {"logit": logit}

    def sample(graph, prior, rng, **kwargs):
        sampling_modes.append((kwargs["anchor_mode"], kwargs["neighbor_mode"]))
        return np.array([0])

    def start(device):
        assert all(ref() is None for ref in output_refs)
        assert model_refs[-1]().weight.grad is None
        events.append("train_start")
        return 0.

    def finish(device, started_at):
        assert all(ref() is None for ref in output_refs)
        events.append("train_end")
        return {"train_seconds": 2., "cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None}

    def predict(model, dataset, indices):
        assert events[-1] == "train_end"
        assert model.weight.grad is None
        assert all(ref() is None for ref in output_refs)
        events.append("validation")
        return []

    def finalize(*args):
        assert all(ref() is None for ref in model_refs), "Training model is resident beside evaluation model"
        events.append("finalize")
        return {"evaluation": {"synthetic": True}}

    monkeypatch.setattr(training, "SADG", TinyModel)
    monkeypatch.setattr(training, "checked_split", lambda *args: {"train": [0, 1], "validation": [2, 3], "test": [4, 5]})
    monkeypatch.setattr(training, "configure_runtime", lambda cfg: torch.device("cpu"))
    monkeypatch.setattr(training, "_cache_training_priors", lambda *args: None)
    monkeypatch.setattr(training, "_load_cached_prior", lambda *args: None)
    monkeypatch.setattr(training, "provenance", lambda *args: {})
    monkeypatch.setattr(training, "sample_nodes", sample)
    monkeypatch.setattr(training, "sadg_loss", lambda outputs, labels, *args: {"loss": (outputs[0]["logit"] - labels[0]) ** 2})
    monkeypatch.setattr(training, "start_epoch_resources", start)
    monkeypatch.setattr(training, "finish_epoch_resources", finish)
    monkeypatch.setattr(training, "predict", predict)
    scores = iter((.6, .7))
    monkeypatch.setattr(training, "validation_score", lambda rows: (next(scores), .5))
    monkeypatch.setattr(training, "_save_checkpoint", lambda *args: None)
    monkeypatch.setattr(training, "finalize", finalize)
    result = training.train_one(Dataset(), {}, tmp_path / "candidate", ModelConfig(neighbor_mode="uniform"),
                                TrainConfig(epochs=2, batch_size=1, fit_chunk_length=False, device="cpu"))
    assert events == ["train_start", "train_end", "validation", "train_start", "train_end", "validation", "finalize"]
    assert sampling_modes == [("sanr", "uniform")] * 4
    assert result["training_resources"]["epochs_completed"] == 2
    assert result["training_resources"]["total_train_seconds"] == 4.
    written_epochs = [json.loads(line) for line in (tmp_path / "candidate" / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(written_epochs) == 2
    assert all(row["cuda_peak_allocated_bytes"] is None for row in written_epochs)
    metadata = json.loads((tmp_path / "candidate" / "provenance.json").read_text(encoding="utf-8"))
    assert (metadata["anchor_mode"], metadata["neighbor_mode"]) == ("sanr", "uniform")
    assert metadata["training_resource_measurement"]["gb_bytes"] == 10**9


def test_top_level_resources_belong_only_to_selected_beta(tmp_path, monkeypatch):
    dataset = SimpleNamespace(entries=[])
    monkeypatch.setattr(training, "GraphDataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(training, "checked_split", lambda *args: {})
    monkeypatch.setattr(training, "_has_token_cache", lambda *args: True)
    monkeypatch.setattr(training, "provenance", lambda *args: {})
    monkeypatch.setattr(training, "configure_runtime", lambda cfg: torch.device("cpu"))
    monkeypatch.setattr(training, "finalize", lambda *args: {"evaluation": {"synthetic": True}})
    expected = {}

    def candidate(data, split, output, model, train, *, finalize_test):
        assert finalize_test is False
        output.mkdir(parents=True)
        checkpoint = output / "best.pt"
        checkpoint.write_text("synthetic checkpoint fixture", encoding="utf-8")
        measured = resources.summarize_training_resources(
            [{"train_seconds": model.beta * 100, "cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None}], "cpu")
        expected[model.beta] = measured
        return {"validation_macro_f1": .9 if model.beta == .1 else .7, "checkpoint": str(checkpoint),
                "synthetic": True, "training_resources": measured}

    monkeypatch.setattr(training, "train_one", candidate)
    result = training.train_selected(tmp_path, {}, tmp_path / "selected", ModelConfig(), TrainConfig(device="cpu"))
    assert result["selected_candidate_resources"] == expected[.1]
    assert result["selected_candidate_resources"]["total_train_seconds"] == 10.
    assert sum(run["training_resources"]["total_train_seconds"] for run in result["candidates"]) == 35.
    written = json.loads((tmp_path / "selected" / "summary.json").read_text(encoding="utf-8"))
    assert written["selected_candidate_resources"] == expected[.1]

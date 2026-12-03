"""Scientific boundaries: held-out isolation, reference controls and replay."""
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from sadg.config import ModelConfig, TrainConfig
from sadg.graph import compute_prior, sample_nodes
from sadg.io import stable_seed, write_json
from sadg.train import checked_split, fit_chunk_length, train_one
import sadg.train as training
from sadg.experiments import create_plan
from sadg.tokenize import TOKENIZER_VERSION


class MemoryDataset:
    def __init__(self):
        self.entries = [{"apk_id": f"g{i}", "label": i % 2,
                         "sha256": hashlib.sha256(f"g{i}".encode()).hexdigest(),
                         "package": f"test.package{i}", "certificate": f"cert{i}",
                         "family": f"family{i}" if i % 2 else None,
                         "timestamp": i + 1000, "synthetic": True,
                         "token_cache_feature_buckets": 32, "tokenization_version": TOKENIZER_VERSION}
                        for i in range(6)]
        self.id_to_index = {e["apk_id"]: i for i, e in enumerate(self.entries)}
        self.reads = []
        self.graphs = []
        for i, entry in enumerate(self.entries):
            length = 2 if i < 2 else 7 if i < 4 else 300
            functions = [SimpleNamespace(function_id=f"f{j}", blocks=[[[1 + (k+j) % 20] for k in range(length)]],
                                         edges=np.empty((0, 2), dtype=np.int64)) for j in range(2)]
            self.graphs.append(SimpleNamespace(apk_id=entry["apk_id"], label=entry["label"], functions=functions,
                                               edges=np.array([[0, 1]], dtype=np.int64), call_counts=np.array([1.]),
                                               seed_mask=np.array([False, True]), metadata=dict(entry)))

    def __getitem__(self, index):
        self.reads.append(index)
        return self.graphs[index]


def partition(protocol="random"):
    return {"protocol": protocol, "train": ["g0", "g1"], "validation": ["g2", "g3"], "test": ["g4", "g5"]}


def tiny_model_config(**kwargs):
    config = ModelConfig(token_dim=4, gru_hidden=2, feature_buckets=32, score_dim=4,
                         graph_dim=4, graph_score_dim=2, cfg_layers=1, graph_layers=1,
                         heads=1, dropout=0., encoding_batch_size=4)
    return replace(config, **kwargs)


def test_training_never_loads_test_graphs_before_finalization(tmp_path, monkeypatch):
    dataset = MemoryDataset()
    prior_calls = []
    actual_prior = training.compute_prior
    def counted_prior(graph, config):
        prior_calls.append(graph.apk_id)
        return actual_prior(graph, config)
    monkeypatch.setattr(training, "compute_prior", counted_prior)
    result = train_one(dataset, partition(), tmp_path / "run", tiny_model_config(),
                       TrainConfig(epochs=2, patience=2, batch_size=2, threads=1,
                                   beta_candidates=[.1], device="cpu"), finalize_test=False)
    assert result["validation_macro_f1"] >= 0
    assert set(dataset.reads) == {0, 1, 2, 3}
    assert prior_calls == ["g0", "g1"]  # one preparation per training APK, not per epoch
    checkpoint = torch.load(result["checkpoint"], weights_only=True)
    assert checkpoint["model_config"]["chunk_length"] == 2  # neither validation 7 nor test 300
    assert not (tmp_path / "run" / "test_predictions.jsonl").exists()
    metadata = json.loads((tmp_path / "run" / "provenance.json").read_text(encoding="utf-8"))
    assert metadata["tokenization_excluded_from_epoch_timing"] is True
    assert len(list((tmp_path / "run" / "cached_priors").glob("*.npz"))) == 2


def test_chunk_fit_matches_linear_percentile_and_only_reads_training():
    dataset = MemoryDataset()
    lengths = [1, 1, 2, 3, 6, 29, 83, 261]
    dataset.graphs[0].functions[0].blocks = [[[1]] * length for length in lengths]
    dataset.graphs[0].functions = dataset.graphs[0].functions[:1]
    actual = fit_chunk_length(dataset, [0])
    assert actual == min(256, math.ceil(np.percentile(lengths, 99)))
    assert dataset.reads == [0]


def test_checkpoint_records_tokenizer_and_reloads_identical_predictions(tmp_path):
    from sadg.model import SADG
    dataset, config = MemoryDataset(), tiny_model_config()
    model = SADG(config).eval()
    path = tmp_path / "current.pt"
    training._save_checkpoint(path, model, config, TrainConfig(), .5, 1, .5)
    restored, checkpoint = training.load_checkpoint(path)
    assert checkpoint["tokenization_version"] == TOKENIZER_VERSION
    with torch.no_grad():
        torch.testing.assert_close(restored(dataset[0])["logit"], model(dataset[0])["logit"], rtol=0, atol=0)


@pytest.mark.parametrize("version", [None, "incompatible-test-tokenizer"])
def test_checkpoint_rejects_missing_or_incompatible_tokenizer(tmp_path, version):
    # No parameters are needed: incompatible feature semantics must fail before
    # constructing a model or attempting to load any learned embedding weights.
    checkpoint = {} if version is None else {"tokenization_version": version}
    path = tmp_path / "old.pt"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="retrain with the current tokenizer"):
        training.load_checkpoint(path)


def test_beta_selection_uses_validation_and_finalizes_only_winner(tmp_path, monkeypatch):
    dataset = MemoryDataset()
    monkeypatch.setattr(training, "GraphDataset", lambda *a, **k: dataset)
    monkeypatch.setattr(training, "provenance", lambda *a, **k: {})
    events = []
    validation_scores = {.05: .71, .1: .93, .2: .85}
    def fake_train(data, split, destination, config, train_config, *, finalize_test):
        assert finalize_test is False
        events.append(("candidate", config.beta))
        destination.mkdir(parents=True)
        checkpoint = destination / "best.pt"
        checkpoint.write_text(str(config.beta), encoding="utf-8")
        return {"validation_macro_f1": validation_scores[config.beta], "checkpoint": str(checkpoint), "synthetic": True}
    def fake_finalize(data, split, checkpoint, destination, device):
        events.append(("test", float(Path(checkpoint).read_text(encoding="utf-8"))))
        return {"evaluation": {"synthetic": True}}
    monkeypatch.setattr(training, "train_one", fake_train)
    monkeypatch.setattr(training, "finalize", fake_finalize)
    result = training.train_selected(tmp_path, partition(), tmp_path / "selected", tiny_model_config(),
                                     TrainConfig(threads=1, device="cpu"))
    assert result["beta"] == .1 and result["selected_candidate"] == 1
    assert events == [("candidate", .05), ("candidate", .1), ("candidate", .2), ("test", .1)]
    assert result["test_used_for_selection"] is False


def test_sampling_replay_independent_of_gate_and_model_initialization():
    graph = MemoryDataset().graphs[0]
    graph.functions = [graph.functions[i % 2] for i in range(14)]
    graph.edges = np.array([[i, i + 1] for i in range(13)], dtype=np.int64)
    graph.call_counts = np.array([1 + i % 4 for i in range(13)], dtype=float)
    graph.seed_mask = np.array([False] * 13 + [True])
    config = tiny_model_config()
    reference = compute_prior(graph, config)
    seed = stable_seed(42, 3, graph.apk_id)
    expected = sample_nodes(graph, reference, np.random.default_rng(seed), anchors=2, budget=7)
    # Unrelated global NumPy draws / model parameter RNG must not alter replay.
    np.random.seed(934)
    np.random.normal(size=1000)
    for mode in ("normalization", "amplitude", "permuted", "none"):
        control = compute_prior(graph, replace(config, gate_mode=mode))
        actual = sample_nodes(graph, control, np.random.default_rng(seed), anchors=2, budget=7)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mutation", ["missing_metadata", "hash_case", "certificate_case", "overlap", "family"])
def test_manual_partitions_cannot_bypass_leakage_checks(mutation):
    dataset, split = MemoryDataset(), partition()
    if mutation == "missing_metadata":
        del dataset.entries[0]["sha256"]
    elif mutation == "hash_case":
        dataset.entries[2]["sha256"] = dataset.entries[0]["sha256"].upper()
    elif mutation == "certificate_case":
        dataset.entries[2]["package"] = dataset.entries[0]["package"]
        dataset.entries[2]["certificate"] = dataset.entries[0]["certificate"].upper()
    elif mutation == "overlap":
        split["validation"] = ["g0", "g3"]
    else:
        split["protocol"] = "family-disjoint"
        dataset.entries[3]["family"] = dataset.entries[1]["family"]
    with pytest.raises(ValueError):
        checked_split(dataset, split)


def test_rolling_origin_validates_unix_timestamps_and_rejects_future_leakage():
    dataset = MemoryDataset()
    assert checked_split(dataset, partition("rolling-origin"))["test"] == [4, 5]
    dataset.entries[0]["timestamp"] = 1005
    with pytest.raises(ValueError, match="time-ordered"):
        checked_split(dataset, partition("rolling-origin"))


def reference_fixture(tmp_path):
    folder = tmp_path / "reference"
    folder.mkdir()
    config, train = tiny_model_config(beta=.2), TrainConfig(seed=17, budget=512)
    checkpoint = folder / "best.pt"
    torch.save({"model_config": asdict(config), "train_config": asdict(train),
                "tokenization_version": TOKENIZER_VERSION}, checkpoint)
    split = folder / "split.json"
    write_json(split, partition())
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("synthetic fixture identity\n", encoding="utf-8")
    write_json(folder / "provenance.json", {"dataset_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest()})
    return checkpoint, split


def test_reference_plan_freezes_selected_beta_seed_budget_and_settings(tmp_path):
    checkpoint, split = reference_fixture(tmp_path)
    plan = create_plan(tmp_path, [split], tmp_path / "plan.json", seeds=[17],
                       variants=["sadg", "normalization-only", "without-cfg"], reference_checkpoint=checkpoint)
    assert plan["reference"]["selected_beta"] == .2
    for task in plan["tasks"]:
        assert task["config"]["train"]["beta_candidates"] == [.2]
        assert task["config"]["train"]["seed"] == 17
        assert task["config"]["train"]["budget"] == 512
        assert task["config"]["model"]["token_dim"] == 4


@pytest.mark.parametrize("version", [None, "sadg-typed-smali-v1"])
def test_reference_plan_rejects_old_feature_semantics(tmp_path, version):
    checkpoint, split = reference_fixture(tmp_path)
    saved = torch.load(checkpoint, weights_only=True)
    if version is None:
        saved.pop("tokenization_version")
    else:
        saved["tokenization_version"] = version
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="retrain with the current tokenizer"):
        create_plan(tmp_path, [split], tmp_path / "plan.json", seeds=[17],
                    reference_checkpoint=checkpoint)
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize("violation", ["seed", "budget", "split", "config", "fixed-beta", "dataset"])
def test_reference_plan_rejects_unmatched_control_settings(tmp_path, violation):
    checkpoint, split = reference_fixture(tmp_path)
    kwargs = {"seeds": [17], "reference_checkpoint": checkpoint}
    if violation == "seed":
        kwargs["seeds"] = [42]
    elif violation == "budget":
        kwargs["budgets"] = [1024]
    elif violation == "split":
        split = tmp_path / "other_split.json"
        changed = partition()
        changed["train"] = ["g0", "g3"]
        write_json(split, changed)
    elif violation == "config":
        kwargs["config"] = "unused.json"
    elif violation == "fixed-beta":
        kwargs["variants"] = ["fixed-beta"]
    else:
        (tmp_path / "index.jsonl").write_text("changed dataset\n", encoding="utf-8")
    with pytest.raises(ValueError):
        create_plan(tmp_path, [split], tmp_path / "plan.json", **kwargs)

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import expit

from sadg.config import ModelConfig
from sadg.diagnostics import _jaccard, _prob, _selected_ids, mask_graph, paired_audit


def graph(identity="original"):
    return SimpleNamespace(apk_id=identity, label=1, metadata={"synthetic": True},
        functions=[SimpleNamespace(function_id=f"f{i}", blocks=[[[i + 1]]], edges=np.empty((0, 2), int)) for i in range(3)],
        edges=np.array([[0, 1], [1, 2]]), call_counts=np.array([1., 2.]), seed_mask=np.array([False, False, True]))


class RecordingModel:
    def __init__(self):
        self.config = ModelConfig()
        self.calls = []

    def eval(self):
        return self

    def __call__(self, value, prior=None, mask_functions=None):
        selected = [] if mask_functions is None else list(map(int, mask_functions))
        self.calls.append((value, prior, selected))
        # Deliberately increases malware probability when content is removed,
        # proving the diagnostic retains signed rather than clipped changes.
        return {"logit": torch.tensor(-1. + .3 * len(selected), dtype=torch.float32),
                "omega": torch.tensor([.8, .1, .1])}


def test_masking_freezes_full_graph_prior_and_uses_matched_counts_and_signed_scores():
    model, value = RecordingModel(), graph()
    before = value.edges.copy()
    rows = mask_graph(model, value, fractions=(0, 1/3, 2/3), repeats=3, seed=7)
    prior = model.calls[0][1]
    assert all(call_graph is value and call_prior is prior for call_graph, call_prior, _ in model.calls)
    assert np.array_equal(before, value.edges)
    assert all(row["probability_decrease"] == 0 for row in rows if row["fraction"] == 0)
    assert all(row["probability_decrease"] < 0 for row in rows if row["fraction"] > 0)
    for fraction in (1/3, 2/3):
        selected = [row for row in rows if row["fraction"] == fraction]
        assert len({row["masked_functions"] for row in selected}) == 1
        assert all(row["synthetic"] for row in selected)
    random = [row for row in rows if row["method"] == "random"]
    assert all(row["random_repeats"] == 3 for row in random)
    assert rows == mask_graph(RecordingModel(), value, fractions=(0, 1/3, 2/3), repeats=3, seed=7)


def test_float32_logits_use_float64_probability_path():
    output = {"logit": torch.tensor(.1234567, dtype=torch.float32)}
    assert _prob(output) == float(expit(float(output["logit"])))


def test_unmapped_top_function_is_unknown_not_zero_jaccard():
    a, b = graph(), graph("modified")
    out = {"omega": torch.tensor([.8, .1, .1])}
    assert _jaccard(a, out, b, out, {"f0": "f0"}) == 1
    assert _jaccard(a, out, b, out, {"f1": "f1"}) is None


def manifest_row(pair="p1", condition="split", *, valid=True, clean="clean.json"):
    return {"pair_id": pair, "condition": condition, "intensity": .1, "label": 1,
            "clean_graph": clean, "modified_graph": "modified.json", "valid": valid,
            "checks": {key: valid for key in ("build", "sign", "install", "behavior")},
            "function_mapping": {"f0": "f0", "f1": "f1", "f2": "f2"}}


def write_manifest(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def mock_checkpoint(monkeypatch):
    monkeypatch.setattr("sadg.diagnostics.load_checkpoint", lambda *_: (RecordingModel(), {"threshold": .5}))
    monkeypatch.setattr("sadg.diagnostics.load_graph", lambda path, *_: graph(str(path)))


def test_paired_audit_includes_failed_attempts_in_yield_and_keeps_synthetic_labels(tmp_path, monkeypatch):
    mock_checkpoint(monkeypatch)
    rows = [manifest_row(), manifest_row("p2", valid=False, clean="clean2.json")]
    manifest = write_manifest(tmp_path / "pairs.jsonl", rows)
    result = paired_audit(manifest, "unused", tmp_path / "output", random_repeats=1)
    assert result[0]["attempted"] == 2 and result[0]["evaluated_pairs"] == 1
    assert result[0]["valid_yield"] == .5 and result[0]["synthetic"] is True
    assert result[0]["jaccard_at_10_percent"] == 1
    assert result[0]["n_jaccard_evaluable"] == 1


def test_paired_audit_rejects_forged_common_identity_and_missing_attempt_rows(tmp_path, monkeypatch):
    mock_checkpoint(monkeypatch)
    manifest = write_manifest(tmp_path / "pairs.jsonl", [manifest_row(), manifest_row(condition="reflection", clean="different.json")])
    with pytest.raises(ValueError, match="same clean APK"):
        paired_audit(manifest, "unused", tmp_path / "output", common_cohort=True)
    rows = [manifest_row(), manifest_row("p2", clean="clean2.json"), manifest_row(condition="reflection")]
    write_manifest(manifest, rows)
    with pytest.raises(ValueError, match="attempted pair"):
        paired_audit(manifest, "unused", tmp_path / "output", common_cohort=True)
    rows = [manifest_row()]
    rows[0]["checks"]["behavior"] = False
    write_manifest(manifest, rows)
    with pytest.raises(ValueError, match="check flags"):
        paired_audit(manifest, "unused", tmp_path / "output")


def test_explicit_empty_or_duplicate_cohort_never_falls_back_to_all_apks():
    dataset = SimpleNamespace(entries=[{"apk_id": "a"}], id_to_index={"a": 0})
    assert _selected_ids(dataset, None) == ["a"]
    for ids in ([], ["a", "a"], ["unknown"]):
        with pytest.raises(ValueError):
            _selected_ids(dataset, ids)

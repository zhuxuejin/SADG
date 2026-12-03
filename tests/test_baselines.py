from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from scipy.special import expit

from sadg.baselines import OpcodeNgrams, _predictions, canonical_csr, document, train_baseline
from sadg.io import read_rows
from sadg.synthetic import write_synthetic_dataset


def test_opcode_ngrams_do_not_cross_basic_block_boundaries():
    values = OpcodeNgrams(2)("move return\ninvoke goto")
    assert "move return" in values and "invoke goto" in values
    assert "return invoke" not in values
    assert len(values) == 6


def test_native_boundary_canonicalizes_unsorted_duplicate_csr_without_changing_values():
    from scipy.sparse import csr_matrix
    source = csr_matrix((np.array([1., 2., 3.]), np.array([2, 0, 2]), np.array([0, 3])), shape=(1, 3))
    target = canonical_csr(source)
    assert target.has_canonical_format
    assert target.data.flags.c_contiguous
    assert np.array_equal(target.toarray(), source.toarray())


def test_api_bag_includes_external_targets_but_not_resolved_application_methods():
    internal = "Lapp/Own;->helper()V"
    api = "Landroid/view/View;->getId()I"
    graph = SimpleNamespace(functions=[SimpleNamespace(function_id=internal,
        raw_blocks=[[f"invoke-static {{}}, {internal}", f"invoke-virtual {{v0}}, {api}", "return-void"]])])
    assert document(graph, "api-lr") == api


def test_prediction_selection_and_evaluation_use_same_probability_precision():
    dataset = SimpleNamespace(entries=[{"apk_id": f"a{i}", "label": i % 2, "synthetic": True} for i in range(4)])
    scores = np.array([0., .1, .99, 1.], dtype=np.float32)
    rows = _predictions(dataset, range(4), scores)
    for row in rows:
        assert row["probability"] == float(expit(row["logit"]))
        assert np.isfinite(row["logit"]) and row["synthetic"]
    with pytest.raises(ValueError, match="per APK"):
        _predictions(dataset, range(4), [.3])
    with pytest.raises(ValueError, match="finite"):
        _predictions(dataset, range(4), [0., .1, np.nan, 1.])


def test_api_lr_end_to_end_keeps_vocabulary_train_only_and_synthetic_marks(tmp_path):
    dataset = write_synthetic_dataset(tmp_path / "graphs", count=16, seed=53)
    ids = [f"synthetic-53-{i:05d}" for i in range(16)]
    split = {"protocol": "random", "train": ids[:8], "validation": ids[8:12], "test": ids[12:]}
    result = train_baseline(dataset, split, tmp_path / "run", method="api-lr")
    assert result["synthetic"] is True
    fitted = joblib.load(tmp_path / "run" / "baseline.joblib")
    vocabulary = fitted["vectorizer"].vocabulary_
    assert not any("Lsynthetic/app" in token for token in vocabulary)
    assert "Landroid/view/View;->getId()I" in vocabulary
    rows = read_rows(tmp_path / "run" / "test_predictions.jsonl")
    assert {row["apk_id"] for row in rows} == set(ids[12:])
    assert all(row["synthetic"] for row in rows)


def test_opcode_xgb_runs_real_search_and_persists_predictions(tmp_path):
    pytest.importorskip("xgboost")
    dataset = write_synthetic_dataset(tmp_path / "graphs", count=16, seed=54)
    ids = [f"synthetic-54-{i:05d}" for i in range(16)]
    split = {"protocol": "random", "train": ids[:8], "validation": ids[8:12], "test": ids[12:]}
    result = train_baseline(dataset, split, tmp_path / "xgb", method="opcode-xgb", trees=3)
    assert result["synthetic"] is True
    assert len(result["audit"]["test_apk_ids"]) == 4
    fitted = joblib.load(tmp_path / "xgb" / "baseline.joblib")
    assert fitted["method"] == "opcode-xgb"
    assert fitted["estimator"].n_estimators == 3

"""ISCMVD representation, ICFG and phase-boundary regression checks.

Written during a static-only edit; these tests have not been executed.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sadg.external import iscmvd


def graph_fixture():
    caller = SimpleNamespace(function_id="caller", raw_blocks=[[
        "const/4 v0, 0", "invoke-static {}, Lx;->callee()V", "move v0, v1", "return-void"
    ]], edges=np.empty((0, 2), dtype=np.int64))
    callee = SimpleNamespace(function_id="callee", raw_blocks=[["const/4 v0, 1", "return-void"]],
                             edges=np.empty((0, 2), dtype=np.int64))
    return SimpleNamespace(apk_id="example", functions=[caller, callee], call_sites=[{
        "source": "caller", "instruction_index": 1, "resolutions": [{"target": "callee"}]
    }])


def test_integrated_cfg_splits_invokes_and_adds_return_continuations():
    cfg = iscmvd.integrated_cfg(graph_fixture())
    assert cfg.sequences == [["const/4", "invoke-static"], ["move", "return-void"], ["const/4", "return-void"]]
    # Audited internal call, return to post-invoke continuation, and explicit
    # may-return bypass. No caller-entry -> callee-entry function-summary edge.
    assert set(map(tuple, cfg.edges.tolist())) == {(0, 1), (0, 2), (2, 1)}


def test_split_invokes_keep_unknown_exception_edges_without_callee_return_to_handler():
    graph = graph_fixture()
    graph.functions[0].raw_blocks = [
        ["invoke-static {}, Lx;->callee()V", "invoke-static {}, Lx;->callee()V", "return-void"],
        ["move-exception v0", "return-void"],
    ]
    graph.functions[0].edges = np.array([[0, 1]])  # In the input schema, an untyped catch edge.
    graph.call_sites = [{"source": "caller", "instruction_index": i,
                         "resolutions": [{"target": "callee"}]} for i in (0, 1)]
    cfg = iscmvd.integrated_cfg(graph)
    links = set(map(tuple, cfg.edges.tolist()))
    # Caller split segments 0/1/2, handler 3, callee 4.
    assert {(0, 3), (1, 3), (2, 3)} <= links
    assert {(4, 1), (4, 2)} <= links
    assert (4, 3) not in links
    assert cfg.flow_audit["original_cfg_edges"] == 1
    assert cfg.flow_audit["expanded_original_edges"] == 3


def test_block_end_call_never_guesses_normal_vs_exception_return_destination():
    graph = graph_fixture()
    graph.functions[0].raw_blocks = [
        ["invoke-static {}, Lx;->callee()V"],
        ["return-void"],
        ["move-exception v0", "return-void"],
    ]
    graph.functions[0].edges = np.array([[0, 1], [0, 2]])
    graph.call_sites[0]["instruction_index"] = 0
    cfg = iscmvd.integrated_cfg(graph)
    links = set(map(tuple, cfg.edges.tolist()))
    # Both original bypass edges are retained, but neither untyped edge is
    # sufficient evidence for a callee return edge (callee is node 3).
    assert {(0, 1), (0, 2), (0, 3)} <= links
    assert (3, 1) not in links and (3, 2) not in links
    assert cfg.flow_audit["resolved_calls_without_definite_continuation"] == 1
    assert cfg.flow_audit["definite_return_edges"] == 0


def test_representation_requires_raw_instruction_and_callsite_evidence():
    graph = graph_fixture()
    graph.call_sites = None
    with pytest.raises(ValueError, match="call_sites"):
        iscmvd.integrated_cfg(graph)
    graph = graph_fixture()
    graph.functions[0].raw_blocks = None
    with pytest.raises(ValueError, match="raw_blocks"):
        iscmvd.integrated_cfg(graph)


def test_dalvik_semantic_translation_is_not_x86_or_hashed_features():
    assert iscmvd.translate_opcode("invoke-virtual/range") == "invoke method virtual"
    assert iscmvd.translate_opcode("iget-object") == "load instance field object"
    assert iscmvd.translate_opcode("xor-int/2addr") == "bitwise exclusive or int"
    assert iscmvd.translate_opcode("const-string", {"const-string": "read constant string"}) == "read constant string"


def test_vocabulary_coverage_uses_training_frequency_and_stable_ties():
    vocab = iscmvd.opcode_vocabulary({"move": 990, "return": 5, "rare": 5}, .993)
    assert vocab[:4] == list(iscmvd.SPECIAL)
    assert vocab[4:] == ["move", "rare"]
    assert "unseen-test-opcode" not in vocab


def test_whitening_is_finite_on_rank_deficiency_and_does_not_expand_variance():
    values = np.array([[1., 0., 1.], [2., 2., 1.], [3., 1., 1.], [4., 4., 1.]])
    whitened = iscmvd.whiten_graph(values, 5)
    assert whitened.shape == (4, 5)
    assert np.isfinite(whitened).all()
    np.testing.assert_allclose(whitened.mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(whitened[:, :2].T @ whitened[:, :2] / 4, np.eye(2), atol=1e-5)
    np.testing.assert_array_equal(whitened[:, 2:], 0)
    np.testing.assert_array_equal(iscmvd.whiten_graph(np.ones((1, 768)), 128), np.zeros((1, 128)))


def test_mlm_targets_never_include_cls_padding_or_mask_tokens():
    tokens = torch.tensor([[1, 4, 5, 3, 0], [1, 6, 0, 0, 0]])
    corrupted, labels = iscmvd.masked_tokens(tokens, 7, .15, torch.Generator().manual_seed(42))
    assert torch.all(labels[tokens <= 2] == -100)
    assert torch.all(corrupted[tokens <= 2] == tokens[tokens <= 2])
    assert torch.all((labels != -100).sum(1) >= 1)


def test_spectral_normalization_is_undirected_with_actual_largest_eigenvalue():
    edges = np.array([[0, 1], [1, 2]])
    sym, weights, maximum, pool_edges, pool_weights = iscmvd.normalized_graph(edges, 3)
    assert set(map(tuple, sym.tolist())) == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert maximum == pytest.approx(2.0)
    assert len(pool_edges) == 7 and np.isfinite(pool_weights).all()
    np.testing.assert_allclose(weights, 1 / np.sqrt(2), atol=1e-6)


def model_feature():
    edges, weights, maximum, pool_edges, pool_weights = iscmvd.normalized_graph(np.array([[0, 1], [1, 2]]), 3)
    return {"x": torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]),
            "edges": torch.tensor(edges.T.copy()), "weights": torch.tensor(weights),
            "lambda_max": maximum, "pool_edges": torch.tensor(pool_edges.T.copy()),
            "pool_weights": torch.tensor(pool_weights), "apk_id": "fixture"}


def test_iscmvd_full_branches_receive_gradients_and_eval_freezes_kde():
    model = iscmvd.ISCMVD(2, {"local_depth": 2, "neighbors": 2, "chebyshev_order": 2,
                             "hidden_dim": 4, "dropout": 0.0})
    result = model([model_feature(), model_feature()])
    labels = torch.tensor([0, 1])
    nn.functional.cross_entropy(result["logits"], labels).backward()
    assert model.local.lstm[0].weight_ih_l0.grad is not None
    assert model.chebyshev.grad is not None
    assert model.attention.weight.grad is not None
    model.after_batch(result, labels)
    assert 0 <= model.local_weight.item() <= 1
    model.eval()
    before = model.local_weight.clone()
    model.after_batch(result, labels)
    assert torch.equal(before, model.local_weight)


def test_pretraining_only_reads_training_graphs(monkeypatch, tmp_path):
    accessed = []
    class Dataset:
        entries = [{"apk_id": "train"}, {"apk_id": "validation"}, {"apk_id": "test"}]
        def __getitem__(self, index):
            accessed.append(index)
            assert index == 0, "Representation fitting must not touch held-out graph content"
            return graph_fixture()
    context = SimpleNamespace(output=tmp_path, dataset=Dataset(), groups={"train": [0], "validation": [1], "test": [2]})
    class TinyEncoder(nn.Module):
        def __init__(self, vocabulary):
            super().__init__()
            self.embedding = nn.Embedding(len(vocabulary), 4)
            self.head = nn.Linear(4, len(vocabulary))
        def mlm(self, tokens):
            return self.head(self.embedding(tokens))
    monkeypatch.setattr(iscmvd, "initialize_opbert", lambda path, vocab, translations: (TinyEncoder(vocab), {}))
    monkeypatch.setattr(iscmvd, "_hash_model_files", lambda path: {})
    options = iscmvd.RepresentationOptions(mlm_epochs=1, max_sequence_length=4, mlm_batch_size=2)
    _, _, metadata = iscmvd.train_representation(context, options, {"codebert_dir": "unused-local-fixture"}, torch.device("cpu"), 42)
    assert accessed and set(accessed) == {0}
    assert metadata["training_apk_ids"] == ["train"]
    assert metadata["pretraining_resources"]["max_cuda_peak_allocated_bytes"] is None


def test_invalid_options_fail_instead_of_silent_generic_fallback():
    with pytest.raises(ValueError, match="Unknown"):
        iscmvd._options(iscmvd.ModelOptions, {"generic_gcn": True})
    with pytest.raises(ValueError, match="chebyshev_order"):
        iscmvd._options(iscmvd.ModelOptions, {"chebyshev_order": 0})

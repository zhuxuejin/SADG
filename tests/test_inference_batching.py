"""Inference batching preserves all functions, instruction pooling and full FCGs."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sadg.model as model_module
from sadg.config import ModelConfig
from sadg.graph import compute_prior
from sadg.model import SADG, _inference_function_batches


def config(**changes):
    values = dict(token_dim=8, gru_hidden=4, feature_buckets=64, score_dim=6,
                  graph_dim=8, graph_score_dim=3, cfg_layers=2, graph_layers=2,
                  heads=2, dropout=.25, chunk_length=7, encoding_batch_size=3)
    values.update(changes)
    return ModelConfig(**values)


def graph(with_edges=True):
    functions = []
    # Function 2 exceeds the forced test instruction budget. Functions 0 and 3
    # have an empty basic block, which still participates in CFG/function pooling.
    for index, length in enumerate([4, 9, 37, 5, 7, 6, 3]):
        first = [[1 + (index + position) % 50, 51 + index] for position in range(length)]
        second = [] if index in (0, 3) else [[60], [61]]
        edges = np.array([[0, 1], [1, 0]], dtype=np.int64) if with_edges else np.empty((0, 2), np.int64)
        functions.append(SimpleNamespace(function_id=f"f{index}", blocks=[first, second], edges=edges))
    edges = np.array([[0, 2], [2, 5], [5, 1], [1, 4], [4, 3], [3, 6], [6, 0]], dtype=np.int64)
    if not with_edges:
        edges = np.empty((0, 2), dtype=np.int64)
    return SimpleNamespace(apk_id="inference-batching-fixture", functions=functions,
                           edges=edges, call_counts=np.arange(1, len(edges) + 1, dtype=float),
                           seed_mask=np.array([True, False, False, False, True, False, False]))


@pytest.mark.parametrize("options", [{}, {"block_mode": "bag"}, {"function_pool": "mean"},
                                      {"cfg_mode": "nodewise"}, {"fcg_mode": "gcn"},
                                      {"gate_mode": "permuted"}])
@pytest.mark.parametrize("with_edges", [True, False])
@pytest.mark.parametrize("masked", [False, True])
def test_batched_embeddings_and_full_graph_outputs_equal_unbatched(monkeypatch, options, with_edges, masked):
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_FUNCTIONS", 2)
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_INSTRUCTIONS", 20)
    torch.manual_seed(61)
    model, apk = SADG(config(**options)).eval(), graph(with_edges)
    active = np.array([4, 0, 6, 1, 5, 2, 3])
    masks = [0, 2, 4] if masked else None
    prior = compute_prior(apk, model.config)
    with torch.no_grad():
        expected_features = model.encoder(apk, active, masks)
        expected = model.forward_from_features(apk, expected_features, active, prior)
        actual_features = model.encode_functions(apk, active, masks)
        actual = model(apk, active, prior, masks)
    torch.testing.assert_close(actual_features, expected_features, rtol=2e-5, atol=2e-6)
    for key in ("logit", "probability", "omega", "graph_vector", "node_states"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-6)
    assert actual["function_ids"] == expected["function_ids"]
    np.testing.assert_array_equal(actual["active"], active)


def test_inference_mode_batches_complete_functions_in_original_order(monkeypatch):
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_FUNCTIONS", 2)
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_INSTRUCTIONS", 20)
    model, apk = SADG(config()).eval(), graph()
    calls = []
    handle = model.encoder.register_forward_pre_hook(lambda _module, args: calls.append(tuple(args[1])))
    try:
        with torch.inference_mode():
            out = model(apk, mask_functions=(x for x in [0, 4]))
    finally:
        handle.remove()
    assert len(calls) > 1
    assert [int(index) for batch in calls for index in batch] == list(range(len(apk.functions)))
    assert (2,) in calls  # The oversized function is retained, alone and complete.
    for batch in calls:
        count = sum(len(block) for index in batch for block in apk.functions[index].blocks)
        assert len(batch) <= 2
        assert count <= 20 or len(batch) == 1
    assert out["omega"].shape == (len(apk.functions),)
    assert out["omega"].sum().item() == pytest.approx(1.)


@pytest.mark.parametrize("training,grad_enabled", [(True, True), (True, False), (False, True)])
def test_training_and_gradient_enabled_eval_keep_single_call_and_dropout(monkeypatch, training, grad_enabled):
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_FUNCTIONS", 1)
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_INSTRUCTIONS", 1)
    torch.manual_seed(19)
    model, apk = SADG(config()).train(training), graph()
    active = np.array([0, 2, 5])
    calls = []
    with torch.set_grad_enabled(grad_enabled):
        torch.manual_seed(38)
        expected = model.encoder(apk, active, [2])
        torch.manual_seed(38)
        handle = model.encoder.register_forward_pre_hook(lambda _module, args: calls.append(tuple(args[1])))
        try:
            actual = model.encode_functions(apk, active, [2])
        finally:
            handle.remove()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if grad_enabled:
            expected.square().sum().backward()
            expected_gradient = model.encoder.embedding.weight.grad.clone()
            model.zero_grad(set_to_none=True)
            actual.square().sum().backward()
            torch.testing.assert_close(model.encoder.embedding.weight.grad, expected_gradient, rtol=0, atol=0)
    assert len(calls) == 1


def test_manually_enabled_encoder_dropout_is_not_batched(monkeypatch):
    monkeypatch.setattr(model_module, "_INFERENCE_MAX_FUNCTIONS", 1)
    model, apk = SADG(config()).eval(), graph()
    model.encoder.dropout.train()
    calls = []
    handle = model.encoder.register_forward_pre_hook(lambda _module, args: calls.append(tuple(args[1])))
    try:
        with torch.no_grad():
            model.encode_functions(apk)
    finally:
        handle.remove()
    assert len(calls) == 1


def test_default_partition_limits_and_oversized_function_do_not_drop_nodes():
    small = SimpleNamespace(blocks=[[[1]]])
    large = SimpleNamespace(blocks=[[[1]]] * 8300)
    apk = SimpleNamespace(functions=[small] * 260 + [large, small])
    active = np.arange(len(apk.functions), dtype=np.int64)
    batches = list(_inference_function_batches(apk, active, model_module._INFERENCE_MAX_FUNCTIONS,
                                               model_module._INFERENCE_MAX_INSTRUCTIONS))
    np.testing.assert_array_equal(np.concatenate(batches), active)
    assert [len(batch) for batch in batches] == [128, 128, 4, 1, 1]


def test_partition_rejects_invalid_limits():
    with pytest.raises(ValueError, match="limits must be positive"):
        list(_inference_function_batches(graph(), np.arange(7), 0, 8192))

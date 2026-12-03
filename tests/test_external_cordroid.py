"""CorDroid feature/loss checks for later execution. No training fixture."""
import json

import numpy as np
import pytest
import torch

from sadg.external.cordroid import (
    E_SFCGClassifier, GraphConvolution, load_sensitive_apis, opcode_markov,
    sensitive_subgraph, smooth_cross_entropy,
)


def test_omm_counts_adjacent_transitions_after_nop_removal():
    matrix = opcode_markov([0x6E, 0, 0x62, 0x6E, 0x70])
    assert matrix.shape == (256, 256)
    assert matrix[0x6E, 0x62] == .5
    assert matrix[0x6E, 0x70] == .5
    assert matrix[0x62, 0x6E] == 1.
    assert not matrix[0].any()
    assert not matrix[0x70].any()
    np.testing.assert_allclose(matrix.sum(1)[[0x6E, 0x62]], 1.)
    assert not opcode_markov([0, 0]).any()
    with pytest.raises(ValueError):
        opcode_markov([256])


def test_sensitive_pruning_retains_ancestors_not_unrelated_branch():
    sensitive = "Landroid/telephony/SmsManager;->sendTextMessage()V"
    record = {"methods": [{"id": name, "external": name == sensitive} for name in ("entry", "helper", "unused", sensitive)],
              "calls": [{"source": "entry", "target": "helper", "count": 1},
                        {"source": "helper", "target": sensitive, "count": 1}]}
    graph = sensitive_subgraph(record, {sensitive})
    assert set(graph["nodes"]) == {"entry", "helper", sensitive}
    assert graph["edges"].shape == (2, 2)
    immediate = sensitive_subgraph(record, {sensitive}, "incident")
    assert set(immediate["nodes"]) == {"helper", sensitive}
    empty = sensitive_subgraph(record, {"missing"})
    assert empty["edges"].shape == (0, 2)
    assert empty["nodes"] == []


def test_paper_smoothing_is_epsilon_over_other_classes_only():
    logits = torch.tensor([[1., 4., 3.]], requires_grad=True)
    label = torch.tensor([1])
    expected = -(torch.tensor([[.1, .8, .1]]) * logits.log_softmax(1)).sum()
    loss = smooth_cross_entropy(logits, label, .2)
    torch.testing.assert_close(loss, expected)
    assert not torch.isclose(loss, torch.nn.functional.cross_entropy(logits, label, label_smoothing=.2))
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_graph_convolution_uses_both_neighbors_and_self_once():
    layer = GraphConvolution(1, 1)
    with torch.no_grad():
        layer.linear.weight.fill_(1.)
        layer.bias.zero_()
    values = torch.tensor([[2.], [4.]])
    # Duplicates and an existing loop must not count as extra topology weight.
    edges = torch.tensor([[0, 1], [0, 1], [0, 0]])
    torch.testing.assert_close(layer(values, edges), torch.tensor([[3.], [3.]]))


def test_empty_sensitive_graph_still_produces_one_prediction():
    model = E_SFCGClassifier(input_dim=3, hidden_dims=[4], dropout=0.)
    examples = [{"x": torch.zeros((0, 3)), "edges": torch.zeros((0, 2), dtype=torch.long)},
                {"x": torch.ones((1, 3)), "edges": torch.zeros((0, 2), dtype=torch.long)}]
    assert model(examples)["logits"].shape == (2, 2)


def test_taxonomy_checks_count_duplicates_and_full_signatures(tmp_path):
    signature = "Landroid/Foo;->bar()V"
    path = tmp_path / "sensitive.json"
    path.write_text(json.dumps({"apis": [signature], "source": "test"}), encoding="utf-8")
    apis, metadata = load_sensitive_apis(path, expected_count=1)
    assert apis == {signature}
    assert metadata["count"] == 1
    assert metadata["identity_with_authors_taxonomy_verified"] is False
    with pytest.raises(ValueError, match="Expected 420"):
        load_sensitive_apis(path)
    path.write_text(json.dumps([signature, signature]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_sensitive_apis(path, expected_count=2)

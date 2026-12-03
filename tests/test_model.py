from types import MethodType, SimpleNamespace
import numpy as np
import pytest
import torch
from sadg.config import ModelConfig
from sadg.graph import compute_prior
from sadg.model import SADG, EdgeAttentionHead, FunctionEncoder, segment_softmax


def tiny_config(**kwargs):
    values = dict(token_dim=8, gru_hidden=4, feature_buckets=64, score_dim=6,
                  graph_dim=8, graph_score_dim=3, cfg_layers=1, graph_layers=1,
                  heads=2, dropout=0., chunk_length=2, encoding_batch_size=2)
    values.update(kwargs)
    return ModelConfig(**values)


def tiny_graph():
    functions = [SimpleNamespace(function_id=f"f{i}", blocks=[[[1+i], [5+i], [8+i]], [[12+i]]],
                                edges=np.array([[0, 1]], dtype=np.int64)) for i in range(3)]
    return SimpleNamespace(apk_id="unit-fixture", functions=functions, edges=np.array([[0, 1], [1, 2]]),
                           call_counts=np.array([1., 3.]), seed_mask=np.array([False, False, True]))


def test_segment_softmax_stable_with_empty_groups():
    values = torch.tensor([1000., 1001., -1000.], requires_grad=True)
    weights = segment_softmax(values, torch.tensor([0, 0, 2]), 4)
    torch.testing.assert_close(weights, torch.tensor([.26894142, .73105858, 1.]))
    (weights * torch.tensor([1., 2., 3.])).sum().backward()
    assert torch.isfinite(values.grad).all()


def test_real_forward_backward_full_sampled_and_checkpoint():
    torch.manual_seed(9)
    cfg = tiny_config()
    graph = tiny_graph()
    model = SADG(cfg)
    out = model(graph)
    assert out["logit"].ndim == 0 and out["omega"].shape == (3,)
    assert out["omega"].sum().item() == pytest.approx(1.)
    out["logit"].backward()
    assert model.encoder.embedding.weight.grad.abs().sum() > 0
    assert model.graph_layers[0].heads[0].gate_slope.grad.abs() > 0
    duplicate = SADG(cfg)
    duplicate.load_state_dict(model.state_dict())
    torch.testing.assert_close(duplicate(graph)["logit"], out["logit"])
    prior = compute_prior(graph, cfg)
    sub = model(graph, active=[1, 2], prior=prior)
    assert sub["function_ids"] == ["f1", "f2"]


def test_mask_before_gru_removes_masked_token_gradients():
    model = SADG(tiny_config())
    out = model(tiny_graph(), mask_functions=[0])
    out["logit"].backward()
    gradient = model.encoder.embedding.weight.grad
    assert gradient[[1, 5, 8, 12]].abs().sum().item() == 0.
    assert gradient[[2, 6, 9, 13]].abs().sum().item() > 0.
    assert gradient[0].abs().sum().item() == 0.


def test_global_block_attention_across_unequal_chunks():
    cfg = tiny_config(cfg_layers=0, function_pool="mean")
    encoder = FunctionEncoder(cfg)
    for parameter in encoder.block_score.parameters():
        nn_zero = torch.zeros_like(parameter)
        parameter.data.copy_(nn_zero)
    def fake_states(self, chunks, masked):
        values = [instruction[0] for chunk in chunks for instruction in chunk]
        return torch.tensor(values, dtype=torch.float32)[:, None].expand(-1, 8)
    encoder._chunk_vectors = MethodType(fake_states, encoder)
    graph = tiny_graph()
    graph.functions = [SimpleNamespace(function_id="f", blocks=[[[1], [2], [6]]], edges=np.empty((0, 2), int))]
    output = encoder(graph, np.array([0]))
    torch.testing.assert_close(output, torch.full((1, 8), 3.))


def test_gate_monotonic_and_singleton_amplitude_matters():
    torch.manual_seed(11)
    head = EdgeAttentionHead(4, 2, .05)
    gate = head.gate(torch.tensor([0., .2, 1.]))
    assert torch.all(gate[1:] >= gate[:-1]) and torch.all((gate > .05) & (gate < 1))
    states = torch.tensor([[1., 2., -1., .5], [.2, -.7, 1.3, 3.]])
    edge = torch.tensor([[0, 1]])
    weak, strong = torch.tensor([.1]), torch.tensor([1.])
    torch.testing.assert_close(head(states, edge, weak, "normalization"),
                               head(states, edge, strong, "normalization"))
    assert not torch.allclose(head(states, edge, weak, "both"), head(states, edge, strong, "both"))


@pytest.mark.parametrize("options", [
    {"fcg_mode": "nodewise"}, {"fcg_mode": "none", "readout_prior": False},
    {"fcg_mode": "gat"}, {"fcg_mode": "gcn"}, {"cfg_mode": "nodewise"},
    {"block_mode": "bag"}, {"function_pool": "mean"}, {"gate_mode": "normalization"},
    {"gate_mode": "amplitude"}, {"gate_mode": "permuted"}, {"gate_mode": "constant"},
])
def test_control_variants_execute_and_backpropagate(options):
    model = SADG(tiny_config(**options))
    out = model(tiny_graph())
    out["logit"].backward()
    assert torch.isfinite(out["logit"])
    assert model.classifier[0].weight.grad is not None


def test_staged_forward_matches_whole_and_uses_full_prior():
    graph, model = tiny_graph(), SADG(tiny_config())
    active = np.array([0, 2])
    prior = compute_prior(graph, model.config)
    features = model.encode_functions(graph, active)
    staged = model.forward_from_features(graph, features, active, prior)
    whole = model(graph, active, prior)
    torch.testing.assert_close(staged["logit"], whole["logit"])
    with torch.no_grad():
        model.readout_score.weight.zero_()
    expected = torch.softmax(torch.tensor(model.config.delta * (prior.w[active] - 1)), 0).float()
    torch.testing.assert_close(model(graph, active, prior)["omega"], expected)

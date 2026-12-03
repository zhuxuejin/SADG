"""Independent numerical checks against the manuscript's graph equations.

These deliberately use small, artificial graphs and NumPy reference algebra;
they are software tests, not detection results or manuscript measurements.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch

from sadg.config import ModelConfig
from sadg.graph import compute_prior
from sadg.model import CFGLayer, FCGAttentionLayer


def _layer_norm(values, scale, bias, epsilon=1e-5):
    centered = values - values.mean(axis=1, keepdims=True)
    return centered / np.sqrt((centered ** 2).mean(axis=1, keepdims=True) + epsilon) * scale + bias


def test_sanr_matches_dense_fixed_point_with_cycle_multiple_seeds_and_sink():
    # For reverse propagation, node 2 splits toward callers in a 3:2:4 ratio:
    # log(1 + 7):log(1 + 3):log(1 + 15). Nodes 1 and 2 form a cycle.
    apk = SimpleNamespace(
        functions=[None] * 5,
        edges=np.array([[0, 1], [0, 2], [1, 2], [2, 1], [3, 2]]),
        call_counts=np.array([1, 7, 3, 1, 15]),
        seed_mask=np.array([False, True, True, False, False]),
    )
    reverse_transition = np.array([
        [1, 0, 0, 0, 0],
        [.5, 0, .5, 0, 0],
        [3 / 9, 2 / 9, 0, 4 / 9, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ])
    config = ModelConfig(tolerance=1e-13, max_iterations=500)
    seeds = np.array([0, .5, .5, 0, 0])
    diffusion = np.linalg.solve(
        np.eye(5) - (1 - config.alpha) * reverse_transition.T,
        config.alpha * seeds,
    )
    distance = np.array([1, 0, 0, 1, np.inf])
    proximity = np.exp(-config.distance_lambda * distance)
    proximity /= proximity.sum() + config.epsilon
    fused = config.gamma * diffusion + (1 - config.gamma) * proximity
    logits = config.beta * (fused - fused.mean()) / (np.std(fused, ddof=0) + config.epsilon)
    expected_pi = np.exp(logits) / np.exp(logits).sum()

    prior = compute_prior(apk, config)
    np.testing.assert_allclose(prior.r, diffusion, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(prior.distance, distance)
    np.testing.assert_allclose(prior.phi, proximity, atol=1e-13, rtol=0)
    np.testing.assert_allclose(prior.pi, expected_pi, atol=1e-12, rtol=0)
    np.testing.assert_allclose(prior.w, 5 * expected_pi, atol=1e-12, rtol=0)


def test_cfg_predecessor_mean_self_projection_and_identity_against_algebra():
    states = np.array([[1., 2., 3.], [-1., 1., .5], [.3, -.2, 1.2], [.6, 1.4, -1.1]])
    neighbor = np.array([[1., 0., .5], [0., -1., 0.], [.2, 0., 1.]])
    self_projection = np.diag([.2, -.3, .4])
    scale, bias = np.array([1.1, .7, 1.3]), np.array([.1, -.2, .3])
    messages = np.zeros_like(states)
    messages[2] = ((states[0] + states[1]) / 2) @ neighbor.T
    messages[3] = states[2] @ neighbor.T
    expected = _layer_norm(states + states @ self_projection.T + messages, scale, bias)

    layer = CFGLayer(3).double()
    with torch.no_grad():
        layer.neighbor.weight.copy_(torch.from_numpy(neighbor))
        layer.self_projection.weight.copy_(torch.from_numpy(self_projection))
        layer.norm.weight.copy_(torch.from_numpy(scale))
        layer.norm.bias.copy_(torch.from_numpy(bias))
    actual = layer(torch.from_numpy(states), torch.tensor([[0, 2], [1, 2], [2, 3]]))
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12, rtol=0)


def test_eagat_four_independent_heads_match_gated_attention_equations():
    states = np.array([[1., 2., 3.], [-1., 1., .5], [.3, -.2, 1.2], [.6, 1.4, -1.1]])
    edges = np.array([[0, 2], [1, 2], [2, 3]], dtype=np.int64)
    strengths = np.array([.2, .8, .5])
    layer = FCGAttentionLayer(ModelConfig(graph_dim=3, graph_score_dim=1, heads=4)).double()
    expected_heads = []
    for index, head in enumerate(layer.heads):
        # Distinct parameters prevent an accidentally shared or concatenated
        # head implementation from satisfying the four-head mean specification.
        source_coefficient, target_coefficient = 2. + .2 * index, -1. + .1 * index
        intercept, positive_slope = -.7 + .3 * index, .8 + .2 * index
        self_diagonal = np.array([.2, -.3, .4]) * (index + 1)
        message_diagonal = np.array([1., .7, 1.2]) + .1 * index
        scale = np.array([1.1, .7, 1.3])
        bias = np.array([.1, -.2, .3])
        with torch.no_grad():
            head.source_score.weight.copy_(torch.tensor([[1., 0., 0.]], dtype=torch.double))
            head.target_score.weight.copy_(torch.tensor([[0., 1., 0.]], dtype=torch.double))
            head.attention_vector.weight.copy_(torch.tensor([[source_coefficient, target_coefficient]], dtype=torch.double))
            head.gate_intercept.fill_(intercept)
            head.gate_slope.fill_(math.log(math.expm1(positive_slope)))
            head.self_projection.weight.copy_(torch.from_numpy(np.diag(self_diagonal)))
            head.message.weight.copy_(torch.from_numpy(np.diag(message_diagonal)))
            head.norm.weight.copy_(torch.from_numpy(scale))
            head.norm.bias.copy_(torch.from_numpy(bias))

        source, target = edges.T
        raw_scores = source_coefficient * states[source, 0] + target_coefficient * states[target, 1]
        scores = np.where(raw_scores >= 0, raw_scores, .2 * raw_scores)
        gates = .05 + .95 / (1 + np.exp(-(intercept + positive_slope * strengths)))
        messages = np.zeros_like(states)
        for node in (2, 3):
            members = np.flatnonzero(target == node)
            relative = gates[members] * np.exp(scores[members])
            relative /= relative.sum()
            messages[node] = (relative[:, None] * gates[members, None]
                              * states[source[members]] * message_diagonal).sum(axis=0)
        expected_heads.append(_layer_norm(states + states * self_diagonal + messages, scale, bias))

    actual = layer(torch.from_numpy(states), torch.from_numpy(edges), torch.from_numpy(strengths), "both")
    np.testing.assert_allclose(actual.detach().numpy(), np.mean(expected_heads, axis=0), atol=1e-12, rtol=0)

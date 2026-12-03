"""Sampling distributions, prior preservation, and legacy defaults."""
from types import SimpleNamespace

import numpy as np
import pytest

from sadg.config import ModelConfig, load_config
from sadg.graph import compute_prior, sample_nodes


def weighted_star():
    return SimpleNamespace(
        functions=[None] * 4,
        edges=np.array([[0, 3], [1, 3], [2, 3]], dtype=np.int64),
        call_counts=np.array([1., 3., 7.]),
        seed_mask=np.array([False, False, False, True]),
    )


class QuantileChoice:
    """Record draw probabilities and use a fixed quantile for singleton draws."""

    def __init__(self, quantile=.2):
        self.quantile = quantile
        self.probabilities = []

    def choice(self, population, size, replace, p):
        assert size == 1 and replace is False
        self.probabilities.append(np.array(p, copy=True))
        values = np.arange(population) if np.isscalar(population) else np.asarray(population)
        position = np.searchsorted(np.cumsum(p), self.quantile, side="right")
        return values[[position]]


@pytest.mark.parametrize(
    "neighbor_mode,expected_probabilities,expected_node",
    [("edge", [1 / 6, 1 / 3, 1 / 2], 1),
     ("uniform", [1 / 3, 1 / 3, 1 / 3], 0)],
)
def test_neighbor_mode_changes_restricted_fanout_distribution(
        neighbor_mode, expected_probabilities, expected_node):
    graph = weighted_star()
    prior = compute_prior(graph, ModelConfig())
    # Isolate the neighbor draw: the sole anchor is the callee, with three
    # differently weighted callers competing for one remaining node slot.
    prior.pi = np.array([0., 0., 0., 1.])
    rng = QuantileChoice()
    selected = sample_nodes(graph, prior, rng, anchors=1, fanouts=(1,), budget=2,
                            neighbor_mode=neighbor_mode)
    assert len(rng.probabilities) == 2
    np.testing.assert_array_equal(rng.probabilities[0], prior.pi)
    np.testing.assert_allclose(rng.probabilities[1], expected_probabilities)
    np.testing.assert_array_equal(selected, [expected_node, 3])


@pytest.mark.parametrize("neighbor_mode", ["edge", "uniform"])
@pytest.mark.parametrize("anchor_mode", ["sanr", "uniform"])
def test_sampling_leaves_full_graph_prior_and_edge_strengths_unchanged(neighbor_mode, anchor_mode):
    graph = weighted_star()
    prior = compute_prior(graph, ModelConfig())
    fields = ("pi", "w", "e", "distance", "r", "phi")
    before = {field: getattr(prior, field).copy() for field in fields}
    for field in fields:
        getattr(prior, field).flags.writeable = False
    sample_nodes(graph, prior, np.random.default_rng(11), anchors=1, fanouts=(1,),
                 budget=2, anchor_mode=anchor_mode, neighbor_mode=neighbor_mode)
    for field in fields:
        np.testing.assert_array_equal(getattr(prior, field), before[field])


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_omitted_neighbor_mode_preserves_edge_sampling_and_rng_stream(seed):
    graph = weighted_star()
    prior = compute_prior(graph, ModelConfig())
    prior.pi = np.array([0., 0., 0., 1.])
    legacy_rng, explicit_rng = np.random.default_rng(seed), np.random.default_rng(seed)
    legacy = sample_nodes(graph, prior, legacy_rng, anchors=1, fanouts=(2,), budget=3)
    explicit = sample_nodes(graph, prior, explicit_rng, anchors=1, fanouts=(2,),
                            budget=3, neighbor_mode="edge")
    np.testing.assert_array_equal(legacy, explicit)
    assert legacy_rng.random() == explicit_rng.random()


@pytest.mark.parametrize("neighbor_mode", ["weighted", "", None])
def test_invalid_neighbor_mode_is_rejected_even_without_expansion(neighbor_mode):
    graph = weighted_star()
    prior = compute_prior(graph, ModelConfig())
    with pytest.raises(ValueError, match="Unknown neighbor_mode"):
        sample_nodes(graph, prior, np.random.default_rng(3), anchors=1,
                     fanouts=(), budget=1, neighbor_mode=neighbor_mode)


def test_legacy_model_config_defaults_to_edge_neighbors(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"model": {"beta": 0.2}, "train": {}}', encoding="utf-8")
    model, _ = load_config(path)
    assert model.neighbor_mode == "edge"
    assert model.beta == .2

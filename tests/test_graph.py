from types import SimpleNamespace
import numpy as np
import pytest
from sadg.config import ModelConfig
from sadg.graph import calibrate_edges, compute_prior, induced_edges, sample_nodes


def graph(n=3, edges=((0, 1), (1, 2)), counts=(1, 1), seeds=(2,)):
    mask = np.zeros(n, dtype=bool)
    mask[list(seeds)] = True
    return SimpleNamespace(functions=[None] * n, edges=np.asarray(edges, dtype=np.int64).reshape(-1, 2),
                           call_counts=np.asarray(counts, dtype=float), seed_mask=mask)


def test_reverse_diffusion_chain_and_distance():
    p = compute_prior(graph(), ModelConfig(tolerance=1e-12))
    np.testing.assert_allclose(p.r, [.5625, .1875, .25], atol=1e-11)
    np.testing.assert_equal(p.distance, [2, 1, 0])
    assert p.pi.sum() == pytest.approx(1.)
    assert p.w.mean() == pytest.approx(1.)


def test_reverse_transition_uses_uncapped_log_counts():
    p = compute_prior(graph(edges=((0, 2), (1, 2)), counts=(1, 3)), ModelConfig(tolerance=1e-12))
    np.testing.assert_allclose(p.r, [.25, .5, .25], atol=1e-11)
    np.testing.assert_equal(p.distance, [1, 1, 0])


def test_seedless_and_unreachable_nodes():
    p = compute_prior(graph(seeds=()), ModelConfig())
    np.testing.assert_allclose(p.pi, [1/3] * 3)
    np.testing.assert_equal(p.w, [1, 1, 1])
    assert np.isinf(p.distance).all()
    p = compute_prior(graph(n=4), ModelConfig())
    assert np.isinf(p.distance[3]) and p.phi[3] == 0
    assert p.pi[3] > 0  # soft priority does not remove unreachable functions


def test_edge_calibration_nearest_rank_and_floor():
    np.testing.assert_allclose(calibrate_edges([1, 1]), np.log(2) / np.log(3))
    counts = [1] * 19 + [1000]
    result = calibrate_edges(counts)
    assert result[-1] == 1.
    assert result[0] == pytest.approx(np.log(2) / np.log(3))


def test_sampler_incoming_expansion_no_replacement_and_budget():
    g = graph(n=5, edges=((0, 1), (1, 2), (2, 3), (4, 3)), counts=(1, 1, 1, 1), seeds=(3,))
    p = compute_prior(g, ModelConfig())
    p.pi = np.array([0., 0., 0., 1., 0.])
    result = sample_nodes(g, p, np.random.default_rng(7), anchors=1, fanouts=(2, 2, 2), budget=4)
    assert set(result) == {1, 2, 3, 4}
    assert len(result) == len(set(result))
    np.testing.assert_equal(result, sample_nodes(g, p, np.random.default_rng(7), anchors=1,
                                                 fanouts=(2, 2, 2), budget=4))


def test_induced_edges_include_untraversed_calls():
    g = graph(edges=((0, 1), (1, 2), (0, 2)), counts=(1, 1, 1))
    local, ids = induced_edges(g, np.array([2, 0]))
    np.testing.assert_equal(local, [[1, 0]])
    np.testing.assert_equal(ids, [2])
    with pytest.raises(ValueError, match="distinct"):
        induced_edges(g, [0, 0])


def test_single_function_prior_and_empty_edges():
    p = compute_prior(graph(n=1, edges=(), counts=(), seeds=(0,)), ModelConfig())
    np.testing.assert_equal(p.pi, [1])
    np.testing.assert_equal(p.w, [1])
    assert p.e.size == 0

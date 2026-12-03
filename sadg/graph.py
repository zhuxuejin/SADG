"""APK-local sensitivity priors and sampled induced computation graphs.

All edges in the public data format point from caller to callee. SANR is the
only operation here that diffuses in the reverse direction. No dataset-level
statistics or labels enter the prior.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class Prior:
    pi: np.ndarray
    w: np.ndarray
    e: np.ndarray
    distance: np.ndarray
    r: np.ndarray | None = None
    phi: np.ndarray | None = None


def _structure(graph):
    n = len(graph.functions)
    if n < 1:
        raise ValueError("An APK must have at least one recovered function")
    edges = np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
    counts = np.asarray(graph.call_counts, dtype=np.float64).reshape(-1)
    if len(edges) != len(counts):
        raise ValueError("Each FCG edge must have one call-site count")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("FCG endpoint outside function range")
    if not np.all(np.isfinite(counts)) or np.any(counts < 1):
        raise ValueError("Call-site counts must be finite and >= 1")
    return n, edges, counts


def calibrate_edges(counts):
    """Nearest-rank 95th percentile, then the manuscript's log calibration."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if not len(counts):
        return counts.copy()
    if not np.all(np.isfinite(counts)) or np.any(counts < 1):
        raise ValueError("Call-site counts must be finite and >= 1")
    rank = int(np.ceil(.95 * len(counts))) - 1
    reference = max(2., float(np.partition(counts, rank)[rank]))
    return np.minimum(1., np.log1p(counts) / np.log1p(reference))


def compute_prior(graph, config):
    """Return full-APK prior and strengths; never renormalize on a sample."""
    n, edges, counts = _structure(graph)
    seed_mask = np.asarray(graph.seed_mask, dtype=bool)
    if seed_mask.shape != (n,):
        raise ValueError("seed_mask must have one entry per function")
    if not 0 < config.alpha < 1 or not 0 <= config.gamma <= 1:
        raise ValueError("Require 0 < alpha < 1 and 0 <= gamma <= 1")
    if config.beta < 0 or config.distance_lambda <= 0 or config.epsilon <= 0:
        raise ValueError("Invalid SANR concentration, distance decay, or epsilon")
    if config.max_iterations < 1 or config.tolerance <= 0:
        raise ValueError("SANR iteration limit and tolerance must be positive")
    e = calibrate_edges(counts)
    distance = np.full(n, np.inf, dtype=np.float64)
    if not seed_mask.any():
        return Prior(np.full(n, 1. / n), np.ones(n), e, distance,
                     np.zeros(n), np.zeros(n))
    src, dst = edges.T
    incoming = [[] for _ in range(n)]
    for u, v in edges:
        incoming[v].append(int(u))
    seeds = np.flatnonzero(seed_mask)
    queue = deque(seeds.tolist())
    distance[seeds] = 0
    while queue:
        v = queue.popleft()
        for u in incoming[v]:
            if not np.isfinite(distance[u]):
                distance[u] = distance[v] + 1
                queue.append(u)
    log_counts = np.log1p(counts)
    denominator = np.bincount(dst, weights=log_counts, minlength=n)
    probability = log_counts / denominator[dst]
    dangling = denominator == 0
    s = seed_mask.astype(np.float64) / len(seeds)
    r = s.copy()
    for _ in range(config.max_iterations):
        # NumPy returns an integer array for empty bincount inputs even when a
        # floating weight array was supplied (e.g. one isolated seed).
        propagated = np.bincount(src, weights=probability * r[dst], minlength=n).astype(np.float64, copy=False)
        propagated[dangling] += r[dangling]
        updated = (1. - config.alpha) * propagated + config.alpha * s
        difference = np.abs(updated - r).sum()
        r = updated
        if difference < config.tolerance:
            break
    r /= r.sum()
    phi = np.exp(-config.distance_lambda * distance)
    phi /= phi.sum() + config.epsilon
    mode = config.prior_mode
    if mode == "combined":
        q = config.gamma * r + (1. - config.gamma) * phi
    elif mode == "pwr":
        q = r
    elif mode == "distance":
        q = phi
    elif mode == "two_hop":
        q = (distance <= 2).astype(np.float64)
        q /= q.sum()
    else:
        raise ValueError(f"Unknown prior_mode: {mode}")
    logits = config.beta * (q - q.mean()) / (q.std(ddof=0) + config.epsilon)
    logits -= logits.max()
    pi = np.exp(logits)
    pi /= pi.sum()
    return Prior(pi, n * pi, e, distance, r, phi)


def sample_nodes(graph, prior, rng, anchors=32, fanouts=(10, 5, 5), budget=1024,
                 anchor_mode="sanr", neighbor_mode="edge"):
    """Sample anchors without replacement, then BFS over incoming callers.

    Initial anchor draw order and subsequent draw order are the frontier order.
    Candidate IDs are sorted, making results reproducible for a fixed RNG state.
    Returned IDs are sorted; callers must use *all* induced FCG edges.
    Neighbor draws use calibrated strengths in ``edge`` mode and equal weights
    in ``uniform`` mode. Neither mode modifies the full-APK prior or strengths.
    """
    n, edges, _ = _structure(graph)
    if anchors < 1 or budget < 1 or any(f < 0 for f in fanouts):
        raise ValueError("anchors/budget must be positive; fanouts nonnegative")
    if neighbor_mode not in {"edge", "uniform"}:
        raise ValueError(f"Unknown neighbor_mode: {neighbor_mode}")
    limit = min(int(budget), n)
    probability = np.asarray(prior.pi, dtype=np.float64).copy()
    if probability.shape != (n,) or len(prior.e) != len(edges):
        raise ValueError("Prior must refer to the complete APK graph")
    if anchor_mode == "uniform":
        probability.fill(1. / n)
    elif anchor_mode == "permuted":
        probability = rng.permutation(probability)
    elif anchor_mode != "sanr":
        raise ValueError(f"Unknown anchor_mode: {anchor_mode}")
    probability /= probability.sum()
    frontier = rng.choice(n, size=min(int(anchors), limit), replace=False,
                          p=probability).tolist()
    selected = set(frontier)
    incoming = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        incoming[v].append((int(u), float(prior.e[i])))
    for neighbors in incoming:
        neighbors.sort(key=lambda pair: pair[0])
    for fanout in fanouts:
        next_frontier = []
        for v in frontier:
            if len(selected) >= limit:
                break
            candidates = [(u, strength) for u, strength in incoming[v] if u not in selected]
            if not candidates or not fanout:
                continue
            nodes, weights = zip(*candidates)
            take = min(int(fanout), len(nodes), limit - len(selected))
            weights = np.asarray(weights, dtype=np.float64)
            if neighbor_mode == "uniform":
                weights = np.ones_like(weights)
            drawn = rng.choice(np.asarray(nodes), size=take, replace=False,
                               p=weights / weights.sum()).tolist()
            selected.update(drawn)
            next_frontier.extend(drawn)
        frontier = next_frontier
        if not frontier or len(selected) >= limit:
            break
    return np.asarray(sorted(selected), dtype=np.int64)


def induced_edges(graph, active):
    """Return local edge endpoints and original edge indices in original order."""
    n, edges, _ = _structure(graph)
    active = np.asarray(active, dtype=np.int64)
    if active.ndim != 1 or not len(active) or len(np.unique(active)) != len(active):
        raise ValueError("active must be a nonempty vector of distinct function IDs")
    if active.min() < 0 or active.max() >= n:
        raise ValueError("active function index out of range")
    mapping = np.full(n, -1, dtype=np.int64)
    mapping[active] = np.arange(len(active))
    local = mapping[edges]
    keep = np.flatnonzero(np.all(local >= 0, axis=1))
    return local[keep], keep

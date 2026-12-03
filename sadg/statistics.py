"""Uncertainty over folds or matched partitions, never pooled seed replicates."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def fold_summary(values: Sequence[float]) -> dict[str, Any]:
    """Equal-weight mean and sample SD (ddof=1); SD is null for one fold."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("Fold values must be a nonempty finite one-dimensional vector.")
    return {"n": len(array), "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else None,
            "minimum": float(array.min()), "maximum": float(array.max()),
            "standard_deviation": "sample (ddof=1); folds weighted equally"}


def paired_bootstrap(
    rows: Iterable[dict], method_a: str = "SADG", method_b: str = "AndroAnalyzer",
    metric: str = "macro_f1", *, replicates: int = 10000, seed: int = 42,
    confidence: float = .95, expected_seeds: int | Sequence[int] | None = 3,
    partition_key: str = "partition", method_key: str = "method", seed_key: str = "seed",
) -> dict[str, Any]:
    """Bootstrap paired partition means after averaging common fit seeds.

    Required rows: {method, partition, seed, <metric>}. Only the two requested
    methods are considered. Every method must contain exactly the same
    partitions and the same seed identities in each partition, with no
    duplicate runs. At least two partitions are required. ``expected_seeds``
    may be a count (default 3), exact sequence of seed IDs, or None; matching
    across both methods and all partitions is enforced in every case.

    Call separately for each protocol. The caller must not combine unrelated
    chronological and family-disjoint partitions into one uncertainty estimate.
    Values and differences retain the input scale (normally fractions).
    """
    if method_a == method_b:
        raise ValueError("Two distinct methods are required for paired comparison.")
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)) or replicates < 1:
        raise ValueError("replicates must be a positive integer.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")
    records: dict[str, dict[str, dict[str, float]]] = {method_a: {}, method_b: {}}
    protocols = set()
    for row in rows:
        method = str(row[method_key])
        if method not in records:
            continue
        if "protocol" in row:
            protocols.add(str(row["protocol"]))
        partition, run_seed = str(row[partition_key]), str(row[seed_key])
        value = float(row[metric])
        if not partition or not run_seed or not np.isfinite(value):
            raise ValueError("Run identities and finite metric values are required.")
        group = records[method].setdefault(partition, {})
        if run_seed in group:
            raise ValueError(f"Duplicate run: method={method}, partition={partition}, seed={run_seed}.")
        group[run_seed] = value
    if len(protocols) > 1:
        raise ValueError("Call paired_bootstrap separately for each protocol.")
    a_partitions, b_partitions = set(records[method_a]), set(records[method_b])
    if a_partitions != b_partitions or not a_partitions:
        raise ValueError("Methods must have exactly matching, nonempty partition identities.")
    partitions = sorted(a_partitions)
    if len(partitions) < 2:
        raise ValueError("At least two matched partitions are required to estimate between-partition uncertainty.")
    seeds = set(records[method_a][partitions[0]])
    if expected_seeds is not None:
        if isinstance(expected_seeds, (int, np.integer)):
            if expected_seeds < 1 or len(seeds) != expected_seeds:
                raise ValueError(f"Expected {expected_seeds} common seeds per partition; found {len(seeds)}.")
        elif seeds != {str(value) for value in expected_seeds}:
            raise ValueError("Run seed identities do not match expected_seeds.")
    for method in (method_a, method_b):
        for partition in partitions:
            if set(records[method][partition]) != seeds:
                raise ValueError(f"Missing or mismatched seeds for method={method}, partition={partition}.")
    ordered_seeds = sorted(seeds)
    a = np.array([np.mean([records[method_a][p][s] for s in ordered_seeds]) for p in partitions])
    b = np.array([np.mean([records[method_b][p][s] for s in ordered_seeds]) for p in partitions])
    delta = a - b
    rng = np.random.default_rng(seed)
    # Chunking avoids huge allocations for unusually large partition sets.
    samples = np.empty(replicates, dtype=np.float64)
    batch = max(1, min(1000, 1_000_000 // len(partitions)))
    for start in range(0, replicates, batch):
        count = min(batch, replicates - start)
        selection = rng.integers(0, len(partitions), size=(count, len(partitions)))
        samples[start:start + count] = delta[selection].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail], method="linear")
    return {
        "metric": metric, "method_a": method_a, "method_b": method_b,
        "method_a_summary": fold_summary(a), "method_b_summary": fold_summary(b),
        "mean_difference": float(delta.mean()), "confidence_interval": [float(low), float(high)],
        "confidence": confidence, "replicates": replicates, "bootstrap_seed": seed,
        "n_partitions": len(partitions), "n_seeds": len(seeds),
        "partition_ids": partitions, "seed_ids": ordered_seeds,
        "partition_differences": dict(zip(partitions, delta.tolist())),
        "resampling_unit": "paired partition identity after arithmetic seed averaging",
        "interval_method": "percentile bootstrap; input metric units retained",
    }

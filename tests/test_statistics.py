import numpy as np
import pytest

from sadg.statistics import fold_summary, paired_bootstrap


def records():
    rows = []
    for p, base in enumerate([.5, .7, .8]):
        for seed in (11, 22, 33):
            for method, extra in [("SADG", .05), ("AndroAnalyzer", 0)]:
                rows.append({"method": method, "partition": f"p{p}", "seed": seed,
                             "macro_f1": base + extra + (seed - 22) / 10000})
    return rows


def test_partition_means_are_resampling_units():
    result = paired_bootstrap(records(), replicates=1000)
    assert result["n_partitions"] == 3 and result["n_seeds"] == 3
    assert result["mean_difference"] == pytest.approx(.05)
    assert result["confidence_interval"] == pytest.approx([.05, .05])
    assert result["method_a_summary"]["std"] == pytest.approx(np.std([.55, .75, .85], ddof=1))
    assert result == paired_bootstrap(list(reversed(records())), replicates=1000)


def test_missing_seed_duplicate_and_unmatched_partition_rejected():
    rows = records()
    with pytest.raises(ValueError, match="seed"):
        paired_bootstrap(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        paired_bootstrap(rows + [rows[0]])
    altered = [dict(row, partition="extra") if i == 0 else row for i, row in enumerate(rows)]
    with pytest.raises(ValueError, match="partition"):
        paired_bootstrap(altered)
    with pytest.raises(ValueError, match="expected_seeds"):
        paired_bootstrap(rows, expected_seeds=[11, 22, 99])


def test_protocols_cannot_be_accidentally_pooled():
    rows = [dict(row, protocol="chronological" if row["partition"] == "p0" else "family") for row in records()]
    with pytest.raises(ValueError, match="separately"):
        paired_bootstrap(rows)


def test_equal_fold_weighting_and_sample_standard_deviation():
    summary = fold_summary([.6, .8])
    assert summary["mean"] == pytest.approx(.7)
    assert summary["std"] == pytest.approx(np.std([.6, .8], ddof=1))
    assert fold_summary([.6])["std"] is None
    with pytest.raises(ValueError):
        fold_summary([float("nan")])

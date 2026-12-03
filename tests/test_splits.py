import copy
import hashlib

import pytest

from sadg.data import GraphDataset
from sadg.splits import (deduplicate_entries, label_from_vt, make_split, repeated_family_splits,
                         rolling_origin_splits, validate_split)
from sadg.synthetic import write_synthetic_dataset


@pytest.fixture
def entries(tmp_path):
    write_synthetic_dataset(tmp_path, count=120)
    return GraphDataset(tmp_path).entries


def test_all_protocols_and_repeated_partitions(entries):
    for protocol in ("random", "chronological", "family-disjoint"):
        split = make_split(entries, protocol)
        validate_split(entries, split)
        assert split == make_split(entries, protocol)
        assert len(set(split["train"] + split["validation"] + split["test"])) == len(entries)
    family = repeated_family_splits(entries, allocations=3)
    assert len(family) == 3
    temporal = rolling_origin_splits(entries, windows=8)
    assert len(temporal) == 8
    previous = set()
    for split in temporal:
        assert not previous.intersection(split["test"])
        previous.update(split["test"])
        validate_split(entries, split, require_all=False)


def test_random_test_folds_cover_once(entries):
    tests = [apk_id for fold in range(10) for apk_id in make_split(entries, fold=fold)["test"]]
    assert len(tests) == len(set(tests)) == len(entries)


def test_duplicate_rejection_and_dedup_log(entries):
    duplicate = copy.deepcopy(entries[0])
    duplicate["apk_id"] = "duplicate"
    with pytest.raises(ValueError, match="duplicates"):
        make_split(entries + [duplicate])
    retained, log = deduplicate_entries(entries + [duplicate])
    assert len(retained) == len(entries)
    assert len(log) == 1
    duplicate["label"] = 1 - entries[0]["label"]
    with pytest.raises(ValueError, match="Conflicting"):
        deduplicate_entries(entries + [duplicate])


def test_unknown_family_and_time_leakage_rejected(entries):
    malicious = next(entry for entry in entries if entry["label"] == 1)
    malicious["family"] = "unknown"
    with pytest.raises(ValueError, match="known family"):
        make_split(entries, "family-disjoint")
    split = make_split(entries, "chronological")
    split["train"][0], split["test"][0] = split["test"][0], split["train"][0]
    with pytest.raises(ValueError, match="time-ordered"):
        validate_split(entries, split)


def test_snapshot_thresholds():
    assert [label_from_vt(i) for i in range(6)] == [0, 0, None, None, None, 1]

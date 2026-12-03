"""Leakage-checked, metadata-only evaluation partitions.

Calendar boundaries and family allocations are controlled by explicit settings
and saved with the resulting APK identities.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def timestamp_value(value) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value):
            return float(value)
    if isinstance(value, str) and value:
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            return stamp.timestamp()
        except ValueError:
            pass
    raise ValueError(f"Invalid timestamp {value!r}; use UTC ISO-8601 or Unix seconds")


def label_from_vt(positive_retained_engines: int) -> int | None:
    """Frozen snapshot only: >=5 positive, <=1 negative, 2..4 excluded."""
    if type(positive_retained_engines) is not int or positive_retained_engines < 0:
        raise ValueError("positive_retained_engines must be a nonnegative integer")
    return 1 if positive_retained_engines >= 5 else 0 if positive_retained_engines <= 1 else None


def _cluster(entry: dict) -> tuple[str, str]:
    package, certificate = entry.get("package"), entry.get("certificate")
    if not isinstance(package, str) or not package or not isinstance(certificate, str) or not certificate:
        raise ValueError(f"{entry.get('apk_id')}: package and certificate are required for leakage control")
    return package, certificate.lower()


def validate_entries(entries: list[dict], *, require_unique: bool = True) -> None:
    if not entries:
        raise ValueError("Empty metadata list")
    identifiers, hashes, clusters = set(), set(), set()
    for entry in entries:
        apk_id = entry.get("apk_id")
        if not isinstance(apk_id, str) or not apk_id or apk_id in identifiers:
            raise ValueError("Duplicate or missing apk_id")
        identifiers.add(apk_id)
        if type(entry.get("label")) is not int or entry["label"] not in (0, 1):
            raise ValueError(f"{apk_id}: binary integer label required")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"{apk_id}: valid SHA-256 required")
        digest = digest.lower()
        cluster = _cluster(entry)
        if require_unique and (digest in hashes or cluster in clusters):
            raise ValueError("Dataset contains hash/application-cluster duplicates; deduplicate before splitting")
        hashes.add(digest)
        clusters.add(cluster)


def deduplicate_entries(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep earliest timestamp (then SHA, then ID); reject conflicting labels.

    Returns retained entries and a traceable exclusions log. No files deleted.
    """
    validate_entries(entries, require_unique=False)
    ordered = sorted(entries, key=lambda entry: (timestamp_value(entry.get("timestamp")), entry["sha256"].lower(), entry["apk_id"]))
    hash_labels, cluster_labels, hash_clusters = {}, {}, {}
    for entry in entries:
        digest, cluster = entry["sha256"].lower(), _cluster(entry)
        if digest in hash_clusters and hash_clusters[digest] != cluster:
            raise ValueError("The same APK SHA-256 has inconsistent package/certificate metadata")
        hash_clusters[digest] = cluster
        for key, mapping in ((digest, hash_labels), (cluster, cluster_labels)):
            if key in mapping and mapping[key] != entry["label"]:
                raise ValueError("Conflicting labels in a duplicate SHA/application cluster; resolve explicitly")
            mapping[key] = entry["label"]
    hashes, clusters, retained, excluded = {}, {}, [], []
    for entry in ordered:
        digest, cluster = entry["sha256"].lower(), _cluster(entry)
        if digest in hashes or cluster in clusters:
            kept = hashes.get(digest, clusters.get(cluster))
            excluded.append({"apk_id": entry["apk_id"], "retained_apk_id": kept,
                             "reason": "sha256_duplicate" if digest in hashes else "application_cluster_duplicate"})
        else:
            retained.append(entry)
            hashes[digest] = clusters[cluster] = entry["apk_id"]
    return retained, excluded


def validate_split(entries: list[dict], split: dict, *, require_all: bool = True) -> None:
    validate_entries(entries)
    mapping = {entry["apk_id"]: entry for entry in entries}
    subsets = []
    for name in ("train", "validation", "test"):
        identifiers = split.get(name)
        if not isinstance(identifiers, list) or not identifiers or len(set(identifiers)) != len(identifiers):
            raise ValueError(f"{name} must be a nonempty unique APK ID list")
        if not set(identifiers).issubset(mapping):
            raise ValueError(f"{name} contains IDs not in the dataset")
        if {mapping[apk_id]["label"] for apk_id in identifiers} != {0, 1}:
            raise ValueError(f"{name} must contain both classes; obtain more data or explicit feasible boundaries")
        subsets.append(set(identifiers))
    if any(subsets[i] & subsets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Train/validation/test overlap")
    if require_all and set.union(*subsets) != set(mapping):
        raise ValueError("Partition does not cover every retained dataset APK")
    protocol = split.get("protocol", "")
    if protocol in ("chronological", "temporal", "rolling-origin"):
        times = [[timestamp_value(mapping[apk_id].get("timestamp")) for apk_id in group] for group in subsets]
        if not (max(times[0]) < min(times[1]) and max(times[1]) < min(times[2])):
            raise ValueError("Chronological partitions must be strictly time-ordered (no equal timestamps across partitions)")
    if protocol in ("family-disjoint", "family", "family_disjoint"):
        families = []
        for group in subsets:
            tags = set()
            for apk_id in group:
                entry = mapping[apk_id]
                if entry["label"] == 1:
                    family = entry.get("family")
                    if not isinstance(family, str) or not family or family.lower() in ("unknown", "unclassified", "none"):
                        raise ValueError("Known normalized family tags required for all malware")
                    tags.add(family)
            families.append(tags)
        if any(families[i] & families[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Malware family leakage between partitions")


def _chronological_parts(entries: list[dict], train_fraction: float, validation_fraction: float) -> list[list[str]]:
    ordered = sorted(entries, key=lambda entry: (timestamp_value(entry.get("timestamp")), entry["apk_id"]))
    times = [timestamp_value(entry.get("timestamp")) for entry in ordered]
    boundaries = [i for i in range(1, len(ordered)) if times[i - 1] < times[i]]
    if len(boundaries) < 2:
        raise ValueError("At least three distinct time groups are required")
    # Closest available cuts while keeping timestamp groups together.
    first = min(boundaries[:-1], key=lambda i: (abs(i - len(ordered) * train_fraction), i))
    second = min((i for i in boundaries if i > first),
                 key=lambda i: (abs(i - len(ordered) * (train_fraction + validation_fraction)), i))
    return [[entry["apk_id"] for entry in part] for part in (ordered[:first], ordered[first:second], ordered[second:])]


def make_split(entries: list[dict], protocol: str = "random", seed: int = 42, fold: int = 0,
               folds: int = 10, train_fraction: float = .7, validation_fraction: float = .1,
               test_fraction: float = .2) -> dict:
    validate_entries(entries)
    if not all(0 < fraction < 1 for fraction in (train_fraction, validation_fraction, test_fraction)):
        raise ValueError("Split fractions must lie strictly in (0,1)")
    if not math.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("train/validation/test fractions must sum to one")
    entries = sorted(entries, key=lambda entry: entry["apk_id"])
    ids = np.array([entry["apk_id"] for entry in entries], dtype=object)
    labels = np.array([entry["label"] for entry in entries])
    protocol = {"family": "family-disjoint", "family_disjoint": "family-disjoint", "temporal": "chronological"}.get(protocol, protocol)
    result = {"protocol": protocol, "seed": seed}
    if protocol == "random":
        if folds < 2 or fold < 0 or fold >= folds or min(np.bincount(labels, minlength=2)) < folds:
            raise ValueError("Each class must have at least folds samples, with 0 <= fold < folds")
        outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        development, test = list(outer.split(ids, labels))[fold]
        try:
            inner_train, inner_val = next(StratifiedShuffleSplit(n_splits=1, test_size=.1, random_state=seed + fold + 1).split(
                development, labels[development]))
        except ValueError as error:
            raise ValueError("Too few development APKs for a stratified 10% validation split") from error
        parts = [ids[development[inner_train]].tolist(), ids[development[inner_val]].tolist(), ids[test].tolist()]
        result.update({"fold": fold, "folds": folds, "validation_fraction_of_development": .1})
    elif protocol == "chronological":
        parts = _chronological_parts(entries, train_fraction, validation_fraction)
    elif protocol == "family-disjoint":
        by_family: dict[str, list[str]] = {}
        benign = []
        for entry in entries:
            if entry["label"] == 0:
                benign.append(entry["apk_id"])
                continue
            family = entry.get("family")
            if not isinstance(family, str) or not family or family.lower() in ("unknown", "unclassified", "none"):
                raise ValueError("Family-disjoint evaluation requires normalized, known family tags")
            by_family.setdefault(family, []).append(entry["apk_id"])
        if len(by_family) < 3 or len(benign) < 3:
            raise ValueError("Need >=3 malware families and >=3 distinct benign application clusters")
        rng = np.random.default_rng(seed)
        families = rng.permutation(sorted(by_family)).tolist()
        n_test = max(1, round(len(families) * test_fraction))
        n_val = max(1, round(len(families) * validation_fraction))
        if n_test + n_val >= len(families):
            raise ValueError("Fractions leave no training malware families")
        family_parts = [families[n_test + n_val:], families[n_test:n_test + n_val], families[:n_test]]
        benign = rng.permutation(benign).tolist()
        b_test = max(1, round(len(benign) * test_fraction))
        b_val = max(1, round(len(benign) * validation_fraction))
        if b_test + b_val >= len(benign):
            raise ValueError("Fractions leave no benign training cluster")
        benign_parts = [benign[b_test + b_val:], benign[b_test:b_test + b_val], benign[:b_test]]
        parts = [[apk_id for family in family_group for apk_id in by_family[family]] + benign_group
                 for family_group, benign_group in zip(family_parts, benign_parts)]
        result["families"] = dict(zip(("train", "validation", "test"), family_parts))
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    result.update(zip(("train", "validation", "test"), [sorted(part) for part in parts]))
    validate_split(entries, result)
    return result


def repeated_family_splits(entries: list[dict], allocations: int = 10, seed: int = 42) -> list[dict]:
    if allocations < 1:
        raise ValueError("allocations must be positive")
    output = []
    for index in range(allocations):
        split = make_split(entries, "family-disjoint", seed=seed + index)
        split["partition_id"] = f"family-{index:02d}"
        output.append(split)
    return output


def rolling_origin_splits(entries: list[dict], windows: int = 8, seed: int = 42) -> list[dict]:
    """Expanding training; preceding validation block; later disjoint test windows.

    Equal timestamp groups stay together. Initial training uses ~40% of groups,
    validation ~10%, remaining groups form windows; these are explicit defaults.
    """
    validate_entries(entries)
    if windows < 1:
        raise ValueError("windows must be positive")
    groups: dict[float, list[str]] = {}
    for entry in entries:
        groups.setdefault(timestamp_value(entry.get("timestamp")), []).append(entry["apk_id"])
    times = sorted(groups)
    train_end = max(1, round(.4 * len(times)))
    validation_size = max(1, round(.1 * len(times)))
    first_test = train_end + validation_size
    if len(times) - first_test < windows:
        raise ValueError("Insufficient distinct timestamp groups for rolling windows")
    test_chunks = np.array_split(np.arange(first_test, len(times)), windows)
    output = []
    for index, chunk in enumerate(test_chunks):
        start, end = int(chunk[0]), int(chunk[-1]) + 1
        index_parts = [range(0, start - validation_size), range(start - validation_size, start), range(start, end)]
        split = {"protocol": "rolling-origin", "partition_id": f"temporal-{index:02d}", "seed": seed}
        split.update(zip(("train", "validation", "test"),
                         [[apk_id for position in positions for apk_id in sorted(groups[times[position]])]
                          for positions in index_parts]))
        validate_split(entries, split, require_all=False)
        output.append(split)
    return output


def write_split(split: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

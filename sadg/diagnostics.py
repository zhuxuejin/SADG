"""Function masking, sampling coverage, stage timing and paired-transform audits.

No APK is executed here. Transformation inputs must already have been generated
and checked in the researcher's isolated analysis environment.
"""
import math
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from .data import GraphDataset, load_graph
from .graph import compute_prior, sample_nodes
from .io import read_json, read_rows, write_json, write_rows, stable_seed
from .metrics import compute_metrics
from .train import load_checkpoint, synchronize


def _prob(output):
    return float(expit(float(output["logit"].detach().cpu())))


def _rank(graph, scores):
    return np.array(sorted(range(len(graph.functions)), key=lambda i: (-float(scores[i]), graph.functions[i].function_id)), dtype=np.int64)


def _selected_ids(dataset, ids):
    chosen = [entry["apk_id"] for entry in dataset.entries] if ids is None else list(ids)
    if not chosen or len(chosen) != len(set(chosen)):
        raise ValueError("Choose a nonempty set of unique APK identities")
    unknown = set(chosen) - dataset.id_to_index.keys()
    if unknown:
        raise ValueError(f"Unknown APK identities: {sorted(unknown)[:3]}")
    return chosen


@torch.no_grad()
def mask_graph(model, graph, fractions=(0., .05, .1, .2, .3), repeats=20, seed=42):
    fractions = tuple(fractions)
    if (not isinstance(repeats, (int, np.integer)) or isinstance(repeats, bool) or repeats < 1
            or not fractions or len(fractions) != len(set(fractions))
            or any(not math.isfinite(q) or q < 0 or q > 1 for q in fractions)):
        raise ValueError("Invalid masking fractions/repetitions")
    model.eval()
    prior = compute_prior(graph, model.config)
    clean = model(graph, prior=prior)
    clean_prob = _prob(clean)
    degree = np.zeros(len(graph.functions))
    if len(graph.edges):
        np.add.at(degree, graph.edges.ravel(), 1)
    ranks = {"readout": _rank(graph, clean["omega"].detach().cpu().numpy()),
             "prior": _rank(graph, prior.w), "degree": _rank(graph, degree)}
    rng = np.random.default_rng(stable_seed(seed, graph.apk_id, "mask"))
    random_ranks = [rng.permutation(len(graph.functions)) for _ in range(repeats)]
    rows = []
    for method in ("readout", "prior", "degree", "random"):
        orders = random_ranks if method == "random" else [ranks[method]]
        for q in fractions:
            count = math.ceil(q * len(graph.functions))
            drops, instructions = [], []
            for order in orders:
                selected = order[:count]
                masked = model(graph, prior=prior, mask_functions=selected) if count else clean
                drops.append(clean_prob - _prob(masked))  # signed; never clip
                instructions.append(sum(sum(len(block) for block in graph.functions[i].blocks) for i in selected))
            rows.append({"apk_id": graph.apk_id, "label": graph.label, "method": method,
                         "fraction": q, "masked_functions": count, "masked_instructions": float(np.mean(instructions)),
                         "clean_probability": clean_prob, "probability_decrease": float(np.mean(drops)),
                         "random_repeats": len(orders), "synthetic": bool(graph.metadata.get("synthetic", False))})
    return rows


def run_masking(dataset_path, checkpoint, output, ids=None, fractions=(0., .05, .1, .2, .3), repeats=20, seed=42, device="cpu"):
    model, _ = load_checkpoint(checkpoint, device)
    dataset = GraphDataset(dataset_path, model.config.feature_buckets)
    ids = _selected_ids(dataset, ids)
    rows = []
    for apk_id in ids:
        rows.extend(mask_graph(model, dataset[dataset.id_to_index[apk_id]], fractions, repeats, seed))
    write_rows(Path(output) / "masking_per_apk.csv", rows)
    means = []
    for method in ("readout", "prior", "degree", "random"):
        for q in fractions:
            values = [r["probability_decrease"] for r in rows if r["method"] == method and r["fraction"] == q]
            means.append({"method": method, "fraction": q, "probability_decrease": float(np.mean(values)), "n_apks": len(values),
                          "synthetic": any(r["synthetic"] for r in rows)})
    write_rows(Path(output) / "masking_summary.csv", means)
    return means


def sampling_coverage(dataset_path, model_cfg, train_cfg, output, draws=20, ids=None):
    if draws < 1:
        raise ValueError("draws must be positive")
    dataset = GraphDataset(dataset_path, model_cfg.feature_buckets)
    ids = _selected_ids(dataset, ids)
    rows = []
    for apk_id in ids:
        graph = dataset[dataset.id_to_index[apk_id]]
        prior = compute_prior(graph, model_cfg)
        target = (prior.distance >= 2) & (prior.distance <= 3)
        for mode in ("sanr", "uniform", "permuted"):
            for draw in range(draws):
                active = sample_nodes(graph, prior, np.random.default_rng(stable_seed(train_cfg.seed, apk_id, draw)),
                                      anchors=train_cfg.anchors, fanouts=tuple(train_cfg.fanouts), budget=train_cfg.budget,
                                      anchor_mode=mode, neighbor_mode="edge")
                rows.append({"apk_id": apk_id, "draw": draw, "mode": mode, "active_functions": len(active),
                             "eligible_distance_2_3": int(target.sum()),
                             "covered_distance_2_3": int(target[active].sum()),
                             "coverage": float(target[active].sum() / target.sum()) if target.any() else None,
                             "synthetic": bool(graph.metadata.get("synthetic", False))})
    write_rows(Path(output) / "coverage_per_draw.jsonl", rows)
    counts = {mode: {r["active_functions"] for r in rows if r["mode"] == mode and r["coverage"] is not None} for mode in ("sanr", "uniform", "permuted")}
    common = set.intersection(*counts.values())
    strata = []
    for count in sorted(common):
        for mode in counts:
            values = [r["coverage"] for r in rows if r["mode"] == mode and r["active_functions"] == count and r["coverage"] is not None]
            strata.append({"active_functions": count, "mode": mode, "coverage": float(np.mean(values)), "draws": len(values),
                           "synthetic": any(r["synthetic"] for r in rows)})
    result = {"common_realized_count_strata": strata,
              "empty_distance_sets_excluded": True,
              "warning": "No common realized-count strata" if not strata else None,
              "synthetic": any(r["synthetic"] for r in rows)}
    write_json(Path(output) / "coverage_summary.json", result)
    return result


@torch.no_grad()
def profile_graphs(dataset_path, checkpoint, output, ids=None, repeats=3, device="cpu"):
    """Cache-load, trainable instruction encoding, graph inference: nonoverlapping timers.

    Cache load is NOT disassembly/static APK recovery. Report that limitation in
    output rather than silently replacing the paper's parsing-stage measurement.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    model, _ = load_checkpoint(checkpoint, device)
    dataset = GraphDataset(dataset_path, model.config.feature_buckets)
    ids = _selected_ids(dataset, ids)
    rows = []
    # Warm up kernels separately from measured passes.
    model(dataset[dataset.id_to_index[ids[0]]])
    synchronize(device)
    for apk_id in ids:
        index = dataset.id_to_index[apk_id]
        for repeat in range(repeats):
            synchronize(device)
            t0 = time.perf_counter()
            graph = dataset[index]
            prior = compute_prior(graph, model.config)
            synchronize(device)
            t1 = time.perf_counter()
            active = np.arange(len(graph.functions), dtype=np.int64)
            features = model.encode_functions(graph, active)
            synchronize(device)
            t2 = time.perf_counter()
            model.forward_from_features(graph, features, active=active, prior=prior)
            synchronize(device)
            t3 = time.perf_counter()
            rows.append({"apk_id": apk_id, "repeat": repeat, "functions": len(active),
                         "instructions": sum(len(b) for f in graph.functions for b in f.blocks), "fcg_edges": len(graph.edges),
                         "cached_graph_load_and_prior_seconds": t1 - t0, "encoding_seconds": t2 - t1,
                         "fcg_readout_seconds": t3 - t2, "serial_cached_total_seconds": t3 - t0,
                         "synthetic": bool(graph.metadata.get("synthetic", False))})
    write_rows(Path(output) / "timing.csv", rows)
    write_json(Path(output) / "timing_scope.json", {"includes_apk_disassembly": False, "includes_graph_file_loading_and_tokenization": True,
               "device": str(device), "warmup_excluded": True, "repeats": repeats,
               "synthetic": any(r["synthetic"] for r in rows),
               "note": "Use profile-apks for serial raw-APK-to-decision timing including static extraction. This command measures cached graphs only."})
    return rows


def _jaccard(graph_a, output_a, graph_b, output_b, mapping):
    k_a, k_b = math.ceil(.1 * len(graph_a.functions)), math.ceil(.1 * len(graph_b.functions))
    a = _rank(graph_a, output_a["omega"].cpu().numpy())[:k_a]
    b = _rank(graph_b, output_b["omega"].cpu().numpy())[:k_b]
    # A missing correspondence is unknown evidence stability, not a measured
    # disagreement. Newly introduced transformed functions still enter the
    # transformed top set and can reduce overlap legitimately.
    if any(graph_a.functions[i].function_id not in mapping for i in a):
        return None
    original = {mapping[graph_a.functions[i].function_id] for i in a}
    modified = {graph_b.functions[i].function_id for i in b}
    return len(original & modified) / len(original | modified)


@torch.no_grad()
def paired_audit(manifest_path, checkpoint, output, device="cpu", common_cohort=False, random_repeats=20):
    """Manifest rows: pair_id,condition,intensity,label,clean_graph,modified_graph,
    valid(bool), checks{build,sign,install,behavior}, function_mapping{old:new}.
    Invalid rows are retained for the yield denominator. Paths relative to manifest.
    A common cohort intersects valid pair IDs over ALL conditions/intensities.
    """
    manifest = Path(manifest_path)
    records = read_rows(manifest)
    if not records:
        raise ValueError("The transformation-pair manifest is empty")
    model, state = load_checkpoint(checkpoint, device)
    threshold = float(state["threshold"])
    for r in records:
        if any(not isinstance(r.get(key), str) or not r[key] for key in ("pair_id", "condition", "clean_graph")):
            raise ValueError("Pair identity, condition and clean_graph must be nonempty strings")
        if type(r.get("label")) is not int or r["label"] not in (0, 1):
            raise ValueError("Pair labels must be integer 0 or 1")
        intensity = float(r.get("intensity", 0))
        if not math.isfinite(intensity) or intensity < 0:
            raise ValueError("Transformation intensity must be finite and nonnegative")
    keys = [(r["pair_id"], r["condition"], float(r.get("intensity", 0))) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate pair/condition/intensity rows")
    groups, clean_identities, pair_for_clean = {}, {}, {}
    for r in records:
        if not isinstance(r["valid"], bool):
            raise ValueError("valid must be a JSON boolean")
        key = (r["condition"], float(r.get("intensity", 0)))
        groups.setdefault(key, []).append(r)
        identity = (str((manifest.parent / r["clean_graph"]).resolve()), r["label"])
        if r["pair_id"] in clean_identities and clean_identities[r["pair_id"]] != identity:
            raise ValueError("The same pair_id must refer to the same clean APK path and label across conditions")
        if identity[0] in pair_for_clean and pair_for_clean[identity[0]] != r["pair_id"]:
            raise ValueError("The same clean APK cannot be counted under multiple pair identities")
        clean_identities[r["pair_id"]] = identity
        pair_for_clean[identity[0]] = r["pair_id"]
        if r["valid"] and not all(r.get("checks", {}).get(k) is True for k in ("build", "sign", "install", "behavior")):
            raise ValueError("Valid pairs require all four independently obtained check flags")
    if common_cohort:
        attempted_sets = [{r["pair_id"] for r in group} for group in groups.values()]
        if any(attempted != attempted_sets[0] for attempted in attempted_sets[1:]):
            raise ValueError("Common-cohort conditions require the same attempted pair identities; record failed attempts as valid=false")
    common = set.intersection(*[{r["pair_id"] for r in rs if r["valid"]} for rs in groups.values()]) if groups else set()
    if common_cohort and not common:
        raise ValueError("No valid common cohort across the requested conditions")
    pairs, summaries = [], []
    for (condition, intensity), group in groups.items():
        clean_y, clean_p, modified_p = [], [], []
        group_rows = []
        for r in group:
            if not r["valid"] or (common_cohort and r["pair_id"] not in common):
                continue
            a = load_graph(manifest.parent / r["clean_graph"], model.config.feature_buckets)
            b = load_graph(manifest.parent / r["modified_graph"], model.config.feature_buckets)
            if a.label != b.label or a.label != int(r["label"]):
                raise ValueError("Clean/modified labels disagree")
            mapping = r["function_mapping"]
            if not isinstance(mapping, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
                raise ValueError("Function mapping must be a string-to-string object")
            if len(set(mapping.values())) != len(mapping):
                raise ValueError("Function mapping must be one-to-one")
            if not set(mapping) <= {f.function_id for f in a.functions} or not set(mapping.values()) <= {f.function_id for f in b.functions}:
                raise ValueError("Function mapping references unknown functions")
            a_out, b_out = model(a), model(b)
            pa, pb = _prob(a_out), _prob(b_out)
            mask_a = mask_graph(model, a, (.1,), random_repeats)
            mask_b = mask_graph(model, b, (.1,), random_repeats)
            jaccard = _jaccard(a, a_out, b, b_out, mapping)
            row = {"pair_id": r["pair_id"], "condition": condition, "intensity": intensity, "label": a.label,
                   "clean_probability": pa, "modified_probability": pb,
                   "agreement": int((pa >= threshold) == (pb >= threshold)),
                   "jaccard_at_10_percent": jaccard,
                   "mapped_original_fraction": len(mapping) / len(a.functions),
                   "jaccard_note": None if jaccard is not None else "At least one top-ranked original function has no supplied correspondence",
                   "clean_ranked_drop": next(x["probability_decrease"] for x in mask_a if x["method"] == "readout"),
                   "clean_random_drop": next(x["probability_decrease"] for x in mask_a if x["method"] == "random"),
                   "modified_ranked_drop": next(x["probability_decrease"] for x in mask_b if x["method"] == "readout"),
                   "modified_random_drop": next(x["probability_decrease"] for x in mask_b if x["method"] == "random"),
                   "synthetic": bool(a.metadata.get("synthetic", False) or b.metadata.get("synthetic", False))}
            pairs.append(row)
            group_rows.append(row)
            clean_y.append(a.label); clean_p.append(pa); modified_p.append(pb)
        summary = {"condition": condition, "intensity": intensity, "attempted": len(group),
                   "valid_pairs": sum(r["valid"] for r in group), "evaluated_pairs": len(group_rows),
                   "valid_yield": sum(r["valid"] for r in group) / len(group), "threshold": threshold,
                   "common_cohort": common_cohort, "synthetic": any(r["synthetic"] for r in group_rows)}
        if group_rows:
            summary["clean_metrics"] = compute_metrics(clean_y, clean_p, threshold)
            summary["modified_metrics"] = compute_metrics(clean_y, modified_p, threshold)
            for field in ("agreement", "jaccard_at_10_percent", "clean_ranked_drop", "clean_random_drop", "modified_ranked_drop", "modified_random_drop"):
                values = [r[field] for r in group_rows if r[field] is not None]
                summary[field] = float(np.mean(values)) if values else None
                if field == "jaccard_at_10_percent":
                    summary["n_jaccard_evaluable"] = len(values)
        summaries.append(summary)
    write_rows(Path(output) / "paired_audit.jsonl", pairs)
    write_json(Path(output) / "paired_summary.json", {"groups": summaries, "synthetic": any(r["synthetic"] for r in pairs),
               "checks_are_supplied_not_independently_revalidated": True})
    return summaries

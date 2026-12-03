"""Concrete, auditable run plans for ablations, budgets and repeated protocols."""
from dataclasses import asdict, replace
from pathlib import Path
from .config import ModelConfig, TrainConfig, load_config, save_config
from .io import read_json, write_json, sha256


VARIANTS = {
    "sadg": {},
    "no-readout-prior": {"readout_prior": False},
    "uniform-anchors": {"anchor_mode": "uniform"},
    "uniform-sampling": {"anchor_mode": "uniform", "neighbor_mode": "uniform"},
    "permuted-anchors": {"anchor_mode": "permuted"},
    "no-edge-gate": {"gate_mode": "none"},
    "normalization-only": {"gate_mode": "normalization"},
    "amplitude-only": {"gate_mode": "amplitude"},
    "permuted-gate-input": {"gate_mode": "permuted"},
    "uniform-edge-input": {"gate_mode": "constant"},
    "pwr-only": {"prior_mode": "pwr"},
    "distance-only": {"prior_mode": "distance"},
    "two-hop-prior": {"prior_mode": "two_hop"},
    "mean-cfg-readout": {"function_pool": "mean"},
    "instruction-bag": {"block_mode": "bag"},
    "without-cfg": {"cfg_mode": "nodewise"},
    "without-fcg": {"fcg_mode": "nodewise"},
    "function-only": {"fcg_mode": "none", "readout_prior": False, "anchor_mode": "uniform"},
    "gat-on-fcg": {"fcg_mode": "gat", "gate_mode": "none", "readout_prior": False, "anchor_mode": "uniform"},
    "edge-weighted-gcn": {"fcg_mode": "gcn", "readout_prior": False, "anchor_mode": "uniform"},
    "norm-only-gcn": {"fcg_mode": "gcn"},
    "fixed-beta": {"beta": .1},
}
BUDGETS = [256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048]


def create_plan(dataset, splits, output, config=None, variants=("sadg",), seeds=(42,), budgets=None,
                reference_checkpoint=None, external_configs=None, external_inputs=None):
    """Write a plan only. Actual executions are explicit via the run-plan command."""
    reference = None
    reference_split = None
    from .external import METHODS
    from .external.common import load_spec
    external_config_map = load_spec(external_configs)
    input_spec = load_spec(external_inputs, paths=True)
    if set(external_config_map) - set(METHODS):
        raise ValueError("external_configs keys must be implemented external method names")
    if any(method in METHODS for method in variants) and (budgets is not None or reference_checkpoint is not None):
        raise ValueError("External methods have their own graph/image budgets; use a separate non-reference plan without --budgets")
    if reference_checkpoint is None:
        model, train = load_config(config)
    else:
        if config is not None:
            raise ValueError("Use a reference checkpoint or an explicit config, not both")
        import torch
        from .train import validate_checkpoint_tokenizer
        checkpoint = Path(reference_checkpoint).resolve()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_checkpoint_tokenizer(saved)
        model, train = ModelConfig(**saved["model_config"]), TrainConfig(**saved["train_config"])
        split_file = checkpoint.parent / "split.json"
        if not split_file.is_file():
            raise FileNotFoundError(f"Reference checkpoint requires its original split.json: {split_file}")
        reference_split = read_json(split_file)
        if any(int(seed) != train.seed for seed in seeds):
            raise ValueError("A matched reference plan must use exactly the reference training seed")
        if budgets is not None and any(int(budget) != train.budget for budget in budgets):
            raise ValueError("A matched reference plan must use the reference node budget")
        if "fixed-beta" in variants:
            raise ValueError("fixed-beta changes the selected reference prior; use a separate non-reference plan")
        expected_hashes = set()
        provenance_paths = [checkpoint.parent / "provenance.json"]
        if checkpoint.parent.name.startswith("candidate_"):
            provenance_paths.append(checkpoint.parent.parent / "provenance.json")
        for provenance_path in provenance_paths:
            if provenance_path.is_file():
                digest = read_json(provenance_path).get("dataset_index_sha256")
                if digest:
                    expected_hashes.add(digest)
        index_path = Path(dataset) / "index.jsonl"
        if not expected_hashes or not index_path.is_file() or sha256(index_path) not in expected_hashes:
            raise ValueError("Reference controls require the unchanged dataset index recorded in reference provenance.json")
        train.beta_candidates = [model.beta]
        reference = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                     "selected_beta": model.beta, "seed": train.seed, "budget": train.budget,
                     "dataset_index_sha256": sha256(index_path),
                     "sampling_replay": "same full-APK prior, seed, epoch and APK ID for variants retaining prior, anchor and neighbor settings"}
    tasks = []
    for split_path in splits:
        split = read_json(split_path)
        if reference_split is not None and split != reference_split:
            raise ValueError("Each reference-control plan must use the reference checkpoint's exact split.json")
        for variant in variants:
            if variant not in VARIANTS and variant not in {"api-lr", "opcode-xgb"} and variant not in METHODS:
                raise ValueError(f"Unknown or unimplemented method: {variant}")
            for seed in seeds:
                if variant in METHODS:
                    tasks.append({"name": f"{Path(split_path).stem}/{variant}/seed_{seed}",
                                  "method": variant, "split": str(Path(split_path).resolve()),
                                  "partition": split.get("partition_id", Path(split_path).stem),
                                  "config": {"train": {"seed": int(seed), "budget": None},
                                             "external": external_config_map.get(variant, {})},
                                  "inputs": input_spec})
                    continue
                for budget in (budgets or [train.budget]):
                    m = replace(model, **VARIANTS.get(variant, {}))
                    t = replace(train, seed=int(seed), budget=int(budget))
                    if variant == "fixed-beta":
                        t.beta_candidates = [m.beta]
                    tasks.append({"name": f"{Path(split_path).stem}/{variant}/seed_{seed}/budget_{budget}",
                                  "method": variant, "split": str(Path(split_path).resolve()),
                                  "partition": split.get("partition_id", Path(split_path).stem),
                                  "config": {"model": asdict(m), "train": asdict(t)}})
    plan = {"dataset": str(Path(dataset).resolve()), "tasks": tasks,
            "selection": "validation only; test evaluated after beta selection",
            "external_methods": "Five independent method modules; see docs/EXTERNAL_BASELINES.md for required resources and declared adaptations."}
    if reference is not None:
        plan["reference"] = reference
    write_json(output, plan)
    return plan


def run_plan(plan_path, output, resume=False):
    from .config import ModelConfig, TrainConfig
    from .train import train_selected
    from .baselines import train_baseline
    from .external import METHODS, train_external
    plan, root = read_json(plan_path), Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    statuses = []
    for task in plan["tasks"]:
        dest = (root / task["name"]).resolve()
        if not dest.is_relative_to(root):
            raise ValueError("Run name must remain under output directory")
        completion = dest / "run_complete.json"
        if resume and completion.exists():
            saved = read_json(completion)
            if saved["task"] != task or saved["dataset"] != plan["dataset"]:
                raise ValueError(f"Existing task configuration differs: {dest}")
            statuses.append(saved)
            continue
        print(f"Running {task['name']}", flush=True)
        if task["method"] in METHODS:
            train_external(plan["dataset"], task["split"], dest, task["method"], task["config"]["external"],
                           task.get("inputs"), task["config"]["train"]["seed"])
        else:
            model = ModelConfig(**task["config"]["model"])
            train = TrainConfig(**task["config"]["train"])
            if task["method"] in {"api-lr", "opcode-xgb"}:
                train_baseline(plan["dataset"], task["split"], dest, task["method"], train.seed)
            else:
                train_selected(plan["dataset"], task["split"], dest, model, train)
        status = {"dataset": plan["dataset"], "task": task, "metrics": read_json(dest / "metrics.json")}
        write_json(completion, status)
        statuses.append(status)
    write_json(root / "run_plan_results.json", statuses)
    return statuses

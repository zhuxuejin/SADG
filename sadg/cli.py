"""Command-line entry points. Run ``python -m sadg --help``."""
import argparse
import json
from pathlib import Path
from .io import read_json, read_rows, write_json


def parser():
    p = argparse.ArgumentParser(description="SADG Android malware detection experiments")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("synthetic", help="Generate labelled SYNTHETIC pipeline-test fixtures")
    s.add_argument("output"); s.add_argument("--count", type=int, default=40); s.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("index", help="Build a lazy dataset index from graph JSON files")
    s.add_argument("dataset"); s.add_argument("--pattern", default="graphs/*.json")
    s = sub.add_parser("cache-tokens", help="Cache fixed instruction features once before training")
    s.add_argument("dataset"); s.add_argument("output"); s.add_argument("--feature-buckets", type=int, default=32768)
    s = sub.add_parser("prepare", help="Batch static extraction from a frozen, deduplicated APK manifest")
    s.add_argument("manifest"); s.add_argument("sensitive_apis"); s.add_argument("output")
    s.add_argument("--apktool", default="apktool"); s.add_argument("--workers", type=int, default=2)
    s.add_argument("--timeout", type=int, default=600); s.add_argument("--resume", action="store_true")
    s = sub.add_parser("split", help="Prespecify one dataset split without model predictions")
    s.add_argument("dataset"); s.add_argument("output")
    s.add_argument("--protocol", choices=["random", "chronological", "family-disjoint"], default="random")
    s.add_argument("--seed", type=int, default=42); s.add_argument("--fold", type=int, default=0); s.add_argument("--folds", type=int, default=10)
    s.add_argument("--train-fraction", type=float, default=.7); s.add_argument("--validation-fraction", type=float, default=.1)
    s.add_argument("--test-fraction", type=float, default=.2)
    s = sub.add_parser("splits", help="Generate ten random folds and repeated shift partitions")
    s.add_argument("dataset"); s.add_argument("output"); s.add_argument("--seed", type=int, default=42)
    for name in ("extract-smali", "extract-apk"):
        s = sub.add_parser(name, help="Static extraction only; requires a frozen sensitive-API file")
        s.add_argument("source"); s.add_argument("output"); s.add_argument("--label", type=int, choices=[0, 1], required=True)
        s.add_argument("--sensitive-apis", required=True); s.add_argument("--metadata", help="JSON metadata file")
        if name == "extract-smali":
            s.add_argument("--apk-id", required=True)
        else:
            s.add_argument("--apktool", default="apktool"); s.add_argument("--timeout", type=int, default=600)
    s = sub.add_parser("train", help="Train all beta candidates; select on validation, evaluate once on test")
    s.add_argument("dataset"); s.add_argument("split"); s.add_argument("output"); s.add_argument("--config")
    s = sub.add_parser("baseline", help="Feature and paper-specific external baselines")
    s.add_argument("dataset"); s.add_argument("split"); s.add_argument("output")
    s.add_argument("--method", choices=["api-lr", "opcode-xgb", "appdna", "cordroid", "androanalyzer", "iscmvd", "ace"], required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--config", help="Method-specific JSON configuration for an external baseline")
    s.add_argument("--inputs", help="JSON paths to raw APK manifest and method-specific resources")
    s = sub.add_parser("plan", help="Write a concrete run plan, without starting training")
    s.add_argument("dataset"); s.add_argument("output"); s.add_argument("--splits", nargs="+", required=True)
    s.add_argument("--variants", nargs="+", default=["sadg"]); s.add_argument("--seeds", nargs="+", type=int, default=[42])
    s.add_argument("--budgets", nargs="+", type=int); s.add_argument("--config")
    s.add_argument("--reference-checkpoint", help="Freeze the matched complete-model configuration/beta for replay controls")
    s.add_argument("--external-configs", help="JSON object mapping external method names to configuration objects")
    s.add_argument("--external-inputs", help="Shared external input specification JSON; paths resolve relative to this file")
    s = sub.add_parser("run-plan", help="Execute a saved plan")
    s.add_argument("plan"); s.add_argument("output"); s.add_argument("--resume", action="store_true", help="Skip completed tasks with exactly matching configs; does not resume partial fits")
    s = sub.add_parser("evaluate", help="Score validation/test prediction files, including external methods")
    s.add_argument("validation"); s.add_argument("test"); s.add_argument("output")
    s.add_argument("--dataset", help="Check prediction identities and labels against this dataset")
    s.add_argument("--split", help="Require exactly the fixed validation/test APK IDs (use with --dataset)")
    s = sub.add_parser("collect", help="Collect completed plan metrics for tables/bootstrap")
    s.add_argument("runs"); s.add_argument("output")
    s = sub.add_parser("bootstrap", help="Paired partition bootstrap after averaging common seeds")
    s.add_argument("source"); s.add_argument("output"); s.add_argument("--method-a", default="sadg"); s.add_argument("--method-b", default="AndroAnalyzer")
    s.add_argument("--replicates", type=int, default=10000); s.add_argument("--seeds", type=int, default=3); s.add_argument("--seed", type=int, default=42)
    for name in ("mask", "profile"):
        s = sub.add_parser(name, help="Full-graph function masking" if name == "mask" else "Synchronized cached-graph stage timing")
        s.add_argument("dataset"); s.add_argument("checkpoint"); s.add_argument("output")
        s.add_argument("--split", help="Use only this split's test IDs"); s.add_argument("--device", default="cpu")
        s.add_argument("--repeats", type=int, default=20 if name == "mask" else 3)
        if name == "mask":
            s.add_argument("--fractions", type=float, nargs="+", default=[0., .05, .1, .2, .3])
    s = sub.add_parser("profile-apks", help="Serial raw-APK disassembly, encoding and full-graph decision timing")
    s.add_argument("manifest"); s.add_argument("checkpoint"); s.add_argument("sensitive_apis"); s.add_argument("output")
    s.add_argument("--split", help="Use only this split's test APK SHA-256 identities")
    s.add_argument("--apktool", default="apktool"); s.add_argument("--timeout", type=int, default=600)
    s.add_argument("--device", default="cpu"); s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--warmup", type=int, default=1, help="Excluded full-pipeline warmup repeats on the first successful APK")
    s = sub.add_parser("coverage", help="SANR/uniform/permuted upstream coverage with realized-size strata")
    s.add_argument("dataset"); s.add_argument("output"); s.add_argument("--config"); s.add_argument("--split")
    s.add_argument("--draws", type=int, default=20)
    s = sub.add_parser("audit", help="Evaluate externally validated clean/transformed graph pairs")
    s.add_argument("manifest"); s.add_argument("checkpoint"); s.add_argument("output"); s.add_argument("--device", default="cpu")
    s.add_argument("--common-cohort", action="store_true"); s.add_argument("--random-repeats", type=int, default=20)
    s = sub.add_parser("plot", help="Plot measured CSV values to PDF and PNG")
    s.add_argument("source"); s.add_argument("output"); s.add_argument("--kind", choices=["line", "bar"], default="line")
    s.add_argument("--x", default="x"); s.add_argument("--y", default="value"); s.add_argument("--series", default="method")
    s.add_argument("--facet"); s.add_argument("--error"); s.add_argument("--synthetic", action="store_true")
    s = sub.add_parser("table", help="Export measured rows as CSV, JSON or LaTeX")
    s.add_argument("source"); s.add_argument("output"); s.add_argument("--columns", nargs="+")
    s = sub.add_parser("smoke", help="Run small CPU training and diagnostics on SYNTHETIC data")
    s.add_argument("output"); s.add_argument("--epochs", type=int, default=2)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    command = args.command
    if command == "synthetic":
        from .synthetic import write_synthetic_dataset
        write_synthetic_dataset(args.output, count=args.count, seed=args.seed)
    elif command == "index":
        from .data import build_index
        build_index(args.dataset, sorted(Path(args.dataset).glob(args.pattern)))
    elif command == "cache-tokens":
        from .data import cache_tokenized_dataset
        cache_tokenized_dataset(args.dataset, args.output, args.feature_buckets)
    elif command == "prepare":
        from .prepare import prepare_manifest
        prepare_manifest(args.manifest, args.sensitive_apis, args.output, apktool=args.apktool,
                         workers=args.workers, timeout=args.timeout, resume=args.resume)
    elif command == "split":
        from .data import GraphDataset
        from .splits import make_split
        split = make_split(GraphDataset(args.dataset).entries, protocol=args.protocol, seed=args.seed,
                           fold=args.fold, folds=args.folds, train_fraction=args.train_fraction,
                           validation_fraction=args.validation_fraction, test_fraction=args.test_fraction)
        write_json(args.output, split)
    elif command == "splits":
        from .data import GraphDataset
        from .splits import make_split, repeated_family_splits, rolling_origin_splits
        entries = GraphDataset(args.dataset).entries
        for fold in range(10):
            write_json(Path(args.output) / f"random_{fold:02d}.json", make_split(entries, protocol="random", seed=args.seed, fold=fold))
        for protocol in ("chronological", "family-disjoint"):
            write_json(Path(args.output) / f"{protocol}.json", make_split(entries, protocol=protocol, seed=args.seed))
        for split in repeated_family_splits(entries, seed=args.seed) + rolling_origin_splits(entries, seed=args.seed):
            write_json(Path(args.output) / f"{split['partition_id']}.json", split)
    elif command.startswith("extract-"):
        from .extract import extract_smali, extract_apk, load_sensitive_apis
        taxonomy = load_sensitive_apis(args.sensitive_apis)
        metadata = read_json(args.metadata) if args.metadata else {}
        if command == "extract-smali":
            raw = extract_smali(args.source, args.apk_id, args.label, taxonomy, metadata)
            write_json(args.output, raw)
        else:
            extract_apk(args.source, args.output, label=args.label, sensitive_apis=taxonomy,
                        apktool=args.apktool, metadata=metadata, timeout=args.timeout)
    elif command == "train":
        from .config import load_config
        from .train import train_selected
        train_selected(args.dataset, args.split, args.output, *load_config(args.config))
    elif command == "baseline":
        from .external import METHODS, train_external
        if args.method in METHODS:
            train_external(args.dataset, args.split, args.output, args.method, args.config, args.inputs, args.seed)
        else:
            if args.config or args.inputs:
                raise ValueError("--config/--inputs apply to the five external baselines")
            from .baselines import train_baseline
            train_baseline(args.dataset, args.split, args.output, args.method, args.seed)
    elif command == "plan":
        from .experiments import create_plan
        plan = create_plan(args.dataset, args.splits, args.output, args.config, args.variants, args.seeds, args.budgets,
                           reference_checkpoint=args.reference_checkpoint, external_configs=args.external_configs,
                           external_inputs=args.external_inputs)
        print(f"Wrote {len(plan['tasks'])} training tasks (not started).")
    elif command == "run-plan":
        from .experiments import run_plan
        run_plan(args.plan, args.output, args.resume)
    elif command == "evaluate":
        from .metrics import evaluate_predictions
        validation, test = read_rows(args.validation), read_rows(args.test)
        if bool(args.dataset) != bool(args.split):
            raise ValueError("Provide both --dataset and --split for identity verification")
        if args.dataset:
            from .data import GraphDataset
            from .splits import validate_split
            dataset, split = GraphDataset(args.dataset), read_json(args.split)
            validate_split(dataset.entries, split, require_all=False)
            for role, rows in (("validation", validation), ("test", test)):
                if {row["apk_id"] for row in rows} != set(split[role]):
                    raise ValueError(f"{role} prediction identities differ from the fixed split")
                for row in rows:
                    entry = dataset.entries[dataset.id_to_index[row["apk_id"]]]
                    if row["label"] != entry["label"]:
                        raise ValueError("Prediction label differs from dataset metadata")
                    if entry.get("synthetic", False):
                        row["synthetic"] = True
        write_json(args.output, evaluate_predictions(validation, test))
    elif command == "collect":
        from .io import write_rows
        rows = []
        for path in sorted(Path(args.runs).rglob("run_complete.json")):
            result = read_json(path)
            task, metrics = result["task"], result["metrics"]
            split = read_json(path.parent / "split.json")
            row = {"method": task["method"], "partition": task["partition"], "protocol": split["protocol"],
                   "seed": task["config"]["train"]["seed"], "budget": task["config"]["train"]["budget"],
                   "synthetic": metrics["synthetic"]}
            row.update({key: metrics["metrics"][key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "mcc", "auroc", "auprc", "ece")})
            rows.append(row)
        if not rows:
            raise ValueError("No completed runs were found")
        write_rows(args.output, rows)
    elif command == "bootstrap":
        from .statistics import paired_bootstrap
        write_json(args.output, paired_bootstrap(read_rows(args.source), args.method_a, args.method_b,
                   replicates=args.replicates, expected_seeds=args.seeds, seed=args.seed))
    elif command in {"mask", "profile"}:
        from .diagnostics import run_masking, profile_graphs
        ids = read_json(args.split)["test"] if args.split else None
        if command == "mask":
            run_masking(args.dataset, args.checkpoint, args.output, ids, args.fractions, args.repeats, device=args.device)
        else:
            profile_graphs(args.dataset, args.checkpoint, args.output, ids, args.repeats, args.device)
    elif command == "coverage":
        from .config import load_config
        from .diagnostics import sampling_coverage
        ids = read_json(args.split)["train"] if args.split else None
        sampling_coverage(args.dataset, *load_config(args.config), args.output, args.draws, ids)
    elif command == "profile-apks":
        from .apk_profiling import profile_apks
        ids = read_json(args.split)["test"] if args.split else None
        profile_apks(args.manifest, args.checkpoint, args.sensitive_apis, args.output,
                     apktool=args.apktool, timeout=args.timeout, device=args.device,
                     repeats=args.repeats, warmup=args.warmup, ids=ids)
    elif command == "audit":
        from .diagnostics import paired_audit
        paired_audit(args.manifest, args.checkpoint, args.output, args.device, args.common_cohort, args.random_repeats)
    elif command == "plot":
        from .reporting import plot_csv
        plot_csv(args.source, args.output, kind=args.kind, x=args.x, y=args.y, series=args.series,
                 facet=args.facet, error=args.error, synthetic=args.synthetic)
    elif command == "table":
        from .reporting import export_table
        export_table(read_rows(args.source), args.output, columns=args.columns)
    elif command == "smoke":
        from .smoke import run_smoke
        run_smoke(args.output, args.epochs)
    print(f"Completed: {command}", flush=True)


if __name__ == "__main__":
    main()

"""Small end-to-end verification; outputs are synthetic, never paper results."""
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig, TrainConfig, save_config
from .data import GraphDataset
from .synthetic import write_synthetic_dataset
from .splits import make_split
from .train import train_selected, load_checkpoint, predict
from .diagnostics import run_masking, profile_graphs, sampling_coverage
from .baselines import train_baseline
from .io import write_json, read_rows


def run_smoke(output, epochs=2):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Smoke output must be new/empty; no previous run will be overwritten")
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = output / "SYNTHETIC_DATA"
    write_synthetic_dataset(dataset_path, count=40, seed=42)
    dataset = GraphDataset(dataset_path, feature_buckets=512)
    split = make_split(dataset.entries, protocol="random", seed=42, fold=0, folds=5)
    write_json(output / "split.json", split)
    model_cfg = ModelConfig(token_dim=12, gru_hidden=8, graph_dim=16, graph_score_dim=8,
                            score_dim=8, heads=2, feature_buckets=512, encoding_batch_size=32)
    train_cfg = TrainConfig(epochs=epochs, patience=2, batch_size=4, anchors=2, fanouts=[2, 1, 1],
                            budget=5, beta_candidates=[.1], device="cpu", threads=2)
    save_config(output / "smoke_config.json", model_cfg, train_cfg)
    result = train_selected(dataset_path, split, output / "model", model_cfg, train_cfg)
    checkpoint = output / "model" / "best.pt"
    model, state = load_checkpoint(checkpoint)
    selected_ids = split["test"][:2]
    rerun = predict(model, dataset, [dataset.id_to_index[x] for x in split["test"]])
    saved = read_rows(output / "model" / "test_predictions.jsonl")
    if not np.allclose([r["logit"] for r in rerun], [r["logit"] for r in saved], rtol=0, atol=1e-6):
        raise AssertionError("Checkpoint roundtrip changed full-graph predictions")
    run_masking(dataset_path, checkpoint, output / "mask", selected_ids, fractions=[0, .1, .5], repeats=2)
    profile_graphs(dataset_path, checkpoint, output / "profile", selected_ids, repeats=1)
    sampling_coverage(dataset_path, model_cfg, train_cfg, output / "coverage", draws=2, ids=selected_ids)
    train_baseline(dataset_path, split, output / "api_lr", method="api-lr")
    from .reporting import plot_csv, export_table
    plot_csv(output / "mask" / "masking_summary.csv", output / "masking_demo",
             x="fraction", y="probability_decrease", series="method", synthetic=True)
    export_table(read_rows(output / "mask" / "masking_summary.csv"), output / "masking_demo.tex")
    write_json(output / "SMOKE_VERIFIED.json", {"synthetic": True,
               "checks": ["training/backpropagation", "sampled training/full graph evaluation", "validation beta and threshold selection",
                          "checkpoint reload", "prediction equality", "content masking", "stage timing", "coverage", "API-LR baseline", "PDF/PNG/LaTeX export"],
               "paper_results_reproduced": False, "selected_epoch": state["epoch"]})
    print("Synthetic smoke run passed. These are not manuscript experimental results.", flush=True)
    return result

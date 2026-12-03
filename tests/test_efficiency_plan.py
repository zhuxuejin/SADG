"""Resource controls change sampling while keeping the reference settings."""
from dataclasses import asdict
import hashlib
import json

import torch

from sadg.config import ModelConfig, TrainConfig
from sadg.experiments import create_plan
from sadg.tokenize import TOKENIZER_VERSION


def test_reference_efficiency_plan_changes_only_sampling_and_freezes_beta(tmp_path):
    folder = tmp_path / "reference"
    folder.mkdir()
    model = ModelConfig(beta=.2, delta=4., gate_floor=.1, dropout=.15)
    train = TrainConfig(seed=17, budget=512, anchors=16, fanouts=[7, 3, 2], batch_size=4)
    # A checkpoint written before neighbor_mode existed must retain edge
    # sampling when used as the reference for the new resource control.
    legacy_model = asdict(model)
    legacy_model.pop("neighbor_mode")
    checkpoint = folder / "best.pt"
    torch.save({"model_config": legacy_model, "train_config": asdict(train),
                "tokenization_version": TOKENIZER_VERSION}, checkpoint)
    split = folder / "split.json"
    split.write_text(json.dumps({"protocol": "random", "train": ["train-apk"],
                                 "validation": ["validation-apk"], "test": ["test-apk"]}),
                     encoding="utf-8")
    index = tmp_path / "index.jsonl"
    index.write_text("synthetic plan fixture\n", encoding="utf-8")
    (folder / "provenance.json").write_text(
        json.dumps({"dataset_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest()}),
        encoding="utf-8")

    plan = create_plan(tmp_path, [split], tmp_path / "plan.json", seeds=[17],
                       variants=["sadg", "uniform-anchors", "uniform-sampling"],
                       reference_checkpoint=checkpoint)
    tasks = {task["method"]: task["config"] for task in plan["tasks"]}
    assert plan["reference"]["selected_beta"] == .2
    expected_train = asdict(train)
    expected_train["beta_candidates"] = [.2]
    for task in tasks.values():
        assert task["train"] == expected_train

    reference_model = asdict(model)
    assert tasks["sadg"]["model"] == reference_model
    assert tasks["uniform-anchors"]["model"] == {
        **reference_model, "anchor_mode": "uniform"}
    assert tasks["uniform-sampling"]["model"] == {
        **reference_model, "anchor_mode": "uniform", "neighbor_mode": "uniform"}

"""External dispatch/plan regressions. These tests have not been executed."""
import json
from pathlib import Path

import pytest

from sadg.cli import parser
from sadg.experiments import create_plan
from sadg.external import METHODS
from sadg.external.common import load_spec


@pytest.mark.parametrize("method", METHODS)
def test_cli_accepts_method_specific_inputs_and_configuration(method):
    args = parser().parse_args(["baseline", "dataset", "split.json", "out", "--method", method,
                                "--config", "method.json", "--inputs", "inputs.json"])
    assert args.method == method and args.config == "method.json" and args.inputs == "inputs.json"


def test_external_plan_does_not_reuse_sadg_encoder_or_budget(tmp_path):
    split = tmp_path / "random.json"
    split.write_text(json.dumps({"partition_id": "random_0"}), encoding="utf-8")
    plan = create_plan(tmp_path / "dataset", [split], tmp_path / "plan.json",
                       variants=METHODS, seeds=[42, 43], external_configs={"ace": {"training": {"epochs": 3}}})
    assert len(plan["tasks"]) == 10
    for task in plan["tasks"]:
        assert "model" not in task["config"]
        assert task["config"]["train"]["budget"] is None
        assert "budget_" not in task["name"]
    with pytest.raises(ValueError, match="budgets"):
        create_plan(tmp_path, [split], tmp_path / "bad.json", variants=["ace"], budgets=[1024])


def test_input_paths_are_relative_to_spec_file(tmp_path):
    spec = tmp_path / "inputs.json"
    spec.write_text(json.dumps({"apk_manifest": "raw.jsonl", "codebert_dir": "models/codebert"}), encoding="utf-8")
    result = load_spec(spec, paths=True)
    assert result["apk_manifest"] == str((tmp_path / "raw.jsonl").resolve())
    assert result["codebert_dir"] == str((tmp_path / "models/codebert").resolve())

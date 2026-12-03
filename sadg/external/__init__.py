"""Paper-specific external baselines; implementations are loaded only on request."""
from importlib import import_module

METHODS = ("appdna", "cordroid", "androanalyzer", "iscmvd", "ace")


def train_external(dataset, split, output, method, config=None, inputs=None, seed=42):
    if method not in METHODS:
        raise ValueError(f"Unknown external baseline: {method}")
    from pathlib import Path
    from .common import load_spec
    from ..io import read_json, write_json
    config, inputs = load_spec(config), load_spec(inputs, paths=True)
    result = import_module(f".{method}", __name__).train(
        dataset, split, output, config=config, inputs=inputs, seed=seed)
    saved_split = read_json(Path(output) / "split.json")
    task = {"method": method, "partition": saved_split.get("partition_id", "single"),
            "config": {"train": {"seed": seed, "budget": None}, "external": config}, "inputs": inputs}
    write_json(Path(output) / "run_complete.json",
               {"dataset": str(Path(dataset).resolve()), "task": task, "metrics": result})
    return result

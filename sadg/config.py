"""Serializable configuration. Defaults follow the manuscript where specified."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass
class ModelConfig:
    token_dim: int = 128
    gru_hidden: int = 128
    feature_buckets: int = 32768
    score_dim: int = 128
    graph_dim: int = 256
    graph_score_dim: int = 64
    cfg_layers: int = 2
    graph_layers: int = 3
    heads: int = 4
    dropout: float = .2
    gate_floor: float = .05
    alpha: float = .25
    distance_lambda: float = math.log(2) / 2
    gamma: float = .6
    beta: float = .1
    delta: float = 6.
    tolerance: float = 1e-6
    max_iterations: int = 100
    epsilon: float = 1e-8
    chunk_length: int = 256
    encoding_batch_size: int = 128
    anchor_mode: str = "sanr"
    neighbor_mode: str = "edge"
    gate_mode: str = "both"
    cfg_mode: str = "graph"
    fcg_mode: str = "eagat"
    block_mode: str = "gru"
    function_pool: str = "attention"
    prior_mode: str = "combined"
    readout_prior: bool = True


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 100
    patience: int = 10
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 5.
    rank_weight: float = .1
    entropy_weight: float = .01
    anchors: int = 32
    fanouts: list = field(default_factory=lambda: [10, 5, 5])
    budget: int = 1024
    beta_candidates: list = field(default_factory=lambda: [.05, .1, .2])
    device: str = "auto"
    threads: int = 4
    deterministic: bool = True
    fit_chunk_length: bool = True


def load_config(path=None):
    raw = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    unknown = set(raw) - {"model", "train"}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    configs = []
    for name, cls in (("model", ModelConfig), ("train", TrainConfig)):
        values = raw.get(name, {})
        extra = set(values) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Unknown {name} settings: {sorted(extra)}")
        configs.append(cls(**values))
    return tuple(configs)


def save_config(path, model, train):
    Path(path).write_text(json.dumps({"model": asdict(model), "train": asdict(train)}, indent=2), encoding="utf-8")

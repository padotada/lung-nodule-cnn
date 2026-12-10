"""Validated experiment settings; no editing of the training loop is needed."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import json
import math

MODEL_NAMES = ("single2d", "multiview2d", "cnn3d")


@dataclass(frozen=True)
class ExperimentConfig:
    model: str = "cnn3d"
    seed: int = 7
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 30
    patience: int = 7
    dropout: float = 0.0
    positive_weight: float = 1.0

    def __post_init__(self):
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        for name in ("batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for name in ("learning_rate", "weight_decay", "dropout", "positive_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.positive_weight <= 0 or (self.model == "cnn3d" and self.dropout != 0):
            raise ValueError("positive_weight must be positive; cnn3d has no dropout")
        if self.learning_rate <= 0 or self.weight_decay < 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid learning rate, weight decay, or dropout")

    def to_dict(self):
        return asdict(self)


def load_plan(path):
    """Expand models x seeds using identical shared training settings."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(plan) != {"stage", "models", "seeds", "training"}:
        raise ValueError("Plan requires exactly stage, models, seeds, training")
    if plan["stage"] not in ("pilot", "final"):
        raise ValueError("stage must be pilot or final")
    for key in ("models", "seeds"):
        if not isinstance(plan[key], list) or not plan[key] or len(set(plan[key])) != len(plan[key]):
            raise ValueError(f"{key} must be a nonempty list without duplicates")
    allowed = {f.name for f in fields(ExperimentConfig)} - {"model", "seed"}
    if not isinstance(plan["training"], dict) or set(plan["training"]) - allowed:
        raise ValueError("Unknown training settings")
    configs = [ExperimentConfig(model=model, seed=seed, **plan["training"])
               for model in plan["models"] for seed in plan["seeds"]]
    return plan["stage"], configs

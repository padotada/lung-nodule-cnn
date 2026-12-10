"""Synthetic checks of full-volume input, branch fidelity, resume and final testing."""
import importlib.util
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn3d_core import engine, experiments
from cnn3d_core.config import ExperimentConfig
from cnn3d_core.data import NoduleDataset, make_representation
from cnn3d_core.logging_utils import read_json
from cnn3d_core.models import build_model, parameter_count


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def raw():
    rng = np.random.default_rng(52)
    return {split: (rng.integers(0, 256, (n, 28, 28, 28), dtype=np.uint8),
                    (np.arange(n) % 2).astype(np.uint8).reshape(-1, 1))
            for split, n in (("train", 8), ("val", 4), ("test", 4))}


def test_full_volume_scaling_and_label_index(raw):
    volume = raw["train"][0][3]
    x, y, index = NoduleDataset(*raw["train"])[3]
    assert x.shape == (1, 28, 28, 28) and x.dtype == torch.float32
    np.testing.assert_array_equal(x[0].numpy(), volume.astype(np.float32) / np.float32(255))
    assert index == 3 and y.item() == raw["train"][1][3, 0]
    assert make_representation(np.full_like(volume, 255), "cnn3d").min() == 1
    with pytest.raises(ValueError, match="raw uint8"):
        make_representation(volume.astype(np.float32), "cnn3d")


def test_architecture_matches_original_branch():
    path = Path(__file__).resolve().parents[1] / "branch_original/train_3d.py"
    spec = importlib.util.spec_from_file_location("original_branch_3d", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    branch_model = original.make_model().eval()
    model = build_model("cnn3d").eval()
    model.load_state_dict(branch_model.state_dict(), strict=True)
    assert parameter_count(model) == parameter_count(branch_model)
    for batch in (1, 3):
        x = torch.rand(batch, 1, 28, 28, 28)
        with torch.no_grad():
            torch.testing.assert_close(model(x), branch_model(x).reshape(-1), rtol=0, atol=0)


def test_weighted_loss_matches_torch(raw):
    model = build_model("cnn3d").eval()
    batch = next(iter(torch.utils.data.DataLoader(NoduleDataset(*raw["val"]), batch_size=4)))
    predictions, loss = engine.predict_probabilities(model, [batch], torch.device("cpu"), 2.5)
    with torch.no_grad():
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            model(batch[0]), batch[1], pos_weight=torch.tensor(2.5)).item()
    assert loss == pytest.approx(expected, abs=1e-7)
    assert predictions.split_index.tolist() == [0, 1, 2, 3]


def test_resume_and_final_evaluation(raw, tmp_path, monkeypatch):
    cfg = ExperimentConfig(max_epochs=2, batch_size=4, positive_weight=2.5)
    manifest = {"archive_sha256": "synthetic-only"}
    cpu = torch.device("cpu")
    plan = experiments.freeze_plan([cfg], manifest, tmp_path / "resumed")
    with pytest.raises(RuntimeError, match="Finish every"):
        experiments.evaluate_plan(plan, tmp_path, cpu)
    save = engine.save_checkpoint

    def interrupt(path, state):
        save(path, state)
        if path.name == "last_checkpoint.pt" and state["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(engine, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.run_experiment(cfg, raw, manifest, tmp_path / "resumed", cpu, "final")
    monkeypatch.setattr(engine, "save_checkpoint", save)
    resumed = engine.run_experiment(cfg, raw, manifest, tmp_path / "resumed", cpu, "final")
    control = engine.run_experiment(cfg, raw, manifest, tmp_path / "control", cpu, "final")
    a = torch.load(resumed / "last_checkpoint.pt", weights_only=True)
    b = torch.load(control / "last_checkpoint.pt", weights_only=True)
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
    for ra, rb in zip(a["history"], b["history"]):
        assert ra["train_loss"] == rb["train_loss"] and ra["val_roc_auc"] == rb["val_roc_auc"]
    monkeypatch.setattr(experiments, "load_raw_splits", lambda *a, **k: ({"test": raw["test"]}, manifest))
    summary, aggregate = experiments.evaluate_plan(plan, tmp_path, cpu)
    assert len(summary) == len(aggregate) == 1
    threshold = read_json(resumed / "threshold.json")["threshold"]
    predictions = pd.read_csv(resumed / "test_predictions.csv")
    assert predictions.split_index.tolist() == list(range(4))
    assert summary.iloc[0].test_selected_threshold == threshold
    with pytest.raises(RuntimeError, match="different final plan"):
        experiments.freeze_plan([replace(cfg, learning_rate=.01)], manifest, tmp_path / "resumed")

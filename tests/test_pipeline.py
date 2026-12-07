"""Engineering checks use synthetic arrays, never real test-set scores."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from nodule_cnn.config import ExperimentConfig, load_plan
from nodule_cnn.data import (NoduleDataset, extract_perpendicular_views, make_loaders,
                             make_multiview, make_representation, normalize_volume)
from nodule_cnn import engine, experiments
from nodule_cnn.logging_utils import read_json
from nodule_cnn.metrics import choose_threshold, compute_metrics
from nodule_cnn.models import build_model


@pytest.fixture(autouse=True)
def limit_cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def raw():
    rng = np.random.default_rng(52)
    return {split: (rng.integers(0, 256, (n, 28, 28, 28), dtype=np.uint8),
                    (np.arange(n) % 2).astype(np.uint8).reshape(-1, 1))
            for split, n in (("train", 12), ("val", 8), ("test", 8))}


def test_known_coordinates_and_scaling():
    d, h, w = np.indices((28, 28, 28))
    planes = extract_perpendicular_views((10000 * d + 100 * h + w).astype(np.float32))
    assert planes[0, 3, 5] == 140305
    assert planes[1, 3, 5] == 31405
    assert planes[2, 3, 5] == 30514
    raw = np.full((28, 28, 28), 255, dtype=np.uint8)
    normalized = normalize_volume(raw)
    assert normalized.dtype == np.float32 and normalized.min() == normalized.max() == 1
    with pytest.raises(ValueError, match="raw uint8"):
        normalize_volume(normalized)


@pytest.mark.parametrize("mode,channels", [("single2d", 1), ("multiview2d", 3)])
def test_dataset_and_seeded_batching(raw, mode, channels):
    config = ExperimentConfig(model=mode, batch_size=4)
    ds = NoduleDataset(*raw["train"], mode=mode)
    x, y, index = ds[3]
    assert tuple(x.shape) == (channels, 28, 28) and x.dtype == torch.float32
    assert y.shape == torch.Size([]) and y.item() == raw["train"][1][3, 0] and index == 3
    assert np.array_equal(make_representation(raw["train"][0][0], "single2d")[0],
                          make_multiview(raw["train"][0][0])[0])
    loaders1, _ = make_loaders(raw, config, torch.device("cpu"))
    loaders2, _ = make_loaders(raw, config, torch.device("cpu"))
    assert next(iter(loaders1["train"]))[2].tolist() == next(iter(loaders2["train"]))[2].tolist()
    assert [i for _, _, indices in loaders1["val"] for i in indices.tolist()] == list(range(8))


@pytest.mark.parametrize("mode,channels", [("single2d", 1), ("multiview2d", 3)])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_forward_backward_checkpoint(raw, tmp_path, mode, channels, batch_size):
    model = build_model(mode)
    loader = DataLoader(NoduleDataset(*raw["train"], mode=mode), batch_size=batch_size)
    x, y, _ = next(iter(loader))
    assert model(x).shape == (batch_size,)
    before = next(model.parameters()).detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = engine.train_one_epoch(model, [next(iter(loader))], optimizer, torch.device("cpu"))
    assert np.isfinite(loss)
    assert not torch.equal(before, next(model.parameters()).detach())
    frame, _ = engine.predict_probabilities(model, [next(iter(loader))], torch.device("cpu"))
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    restored = build_model(mode)
    restored.load_state_dict(torch.load(tmp_path / "weights.pt", weights_only=True))
    actual, _ = engine.predict_probabilities(restored, [next(iter(loader))], torch.device("cpu"))
    np.testing.assert_allclose(frame.probability, actual.probability, rtol=0, atol=0)


def test_metrics_and_threshold_ties():
    result = compute_metrics([0, 0, 1, 1], [.1, .8, .3, .9], .5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["f1"] == result["accuracy"] == result["specificity"] == .5
    assert result["roc_auc"] == .75
    assert compute_metrics([0, 0], [.1, .2], .5)["roc_auc"] is None
    labels, probabilities = [1, 0, 0, 1], [.1, .2, .3, .4]
    # F1 = 2/3 at both 0.1 and 0.4; choose the larger threshold.
    assert choose_threshold(labels, probabilities)["threshold"] == .4


def test_exact_resume_and_skip(raw, tmp_path, monkeypatch):
    cfg = ExperimentConfig(max_epochs=2, batch_size=4, seed=21)
    manifest = {"archive_sha256": "synthetic-test-fixture"}
    cpu = torch.device("cpu")
    save = engine.save_checkpoint

    def interrupt(path, state):
        save(path, state)
        if path.name == "last_checkpoint.pt" and state["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(engine, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.run_experiment(cfg, raw, manifest, tmp_path / "resumed", cpu)
    monkeypatch.setattr(engine, "save_checkpoint", save)
    resumed = engine.run_experiment(cfg, raw, manifest, tmp_path / "resumed", cpu)
    control = engine.run_experiment(cfg, raw, manifest, tmp_path / "control", cpu)
    a = torch.load(resumed / "last_checkpoint.pt", weights_only=True)
    b = torch.load(control / "last_checkpoint.pt", weights_only=True)
    for name in a["model_state"]:
        torch.testing.assert_close(a["model_state"][name], b["model_state"][name], rtol=0, atol=0)
    for row_a, row_b in zip(a["history"], b["history"]):
        for field in ("train_loss", "val_loss", "val_roc_auc", "val_ap"):
            assert row_a[field] == row_b[field]
    assert engine.run_experiment(cfg, raw, manifest, tmp_path / "control", cpu) == control
    assert len(pd.read_csv(control / "history.csv")) == 2
    assert (control / "learning_curves.png").exists()


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        ExperimentConfig(learning_rate=-1)
    with pytest.raises(ValueError):
        ExperimentConfig(model="unknown")
    plan = {"stage": "pilot", "models": ["single2d", "multiview2d"], "seeds": [7, 21],
            "training": {"max_epochs": 2}}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    stage, configs = load_plan(path)
    assert stage == "pilot" and len(configs) == 4
    assert replace(configs[0], model="multiview2d") == configs[2]


def test_frozen_final_pipeline_synthetic_only(raw, tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    manifest = {"archive_sha256": "synthetic-test-fixture"}
    configs = [ExperimentConfig(model=model, seed=seed, batch_size=4, max_epochs=1)
               for model in ("single2d", "multiview2d") for seed in (7, 21, 42)]
    plan = experiments.freeze_plan(configs, manifest, tmp_path)
    with pytest.raises(RuntimeError, match="Finish every"):
        experiments.evaluate_plan(plan, tmp_path, cpu)
    with pytest.raises(RuntimeError, match="different final plan"):
        experiments.freeze_plan([replace(configs[0], learning_rate=.01)], manifest, tmp_path)
    paths = [engine.run_experiment(cfg, raw, manifest, tmp_path, cpu, stage="final") for cfg in configs]
    monkeypatch.setattr(experiments, "load_raw_splits", lambda *args, **kwargs: ({"test": raw["test"]}, manifest))
    summary, aggregate = experiments.evaluate_plan(plan, tmp_path, cpu)
    assert len(summary) == 6 and len(aggregate) == 2
    for path in paths:
        predictions = pd.read_csv(path / "test_predictions.csv")
        assert predictions.split_index.tolist() == list(range(8))
        threshold = read_json(path / "threshold.json")["threshold"]
        assert read_json(path / "metrics.json")["test_selected"]["threshold"] == threshold
    assert (tmp_path / "test_summary.csv").exists() and (tmp_path / "test_aggregate.csv").exists()

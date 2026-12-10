"""Synthetic verification before the nine real-data experiments."""
from pathlib import Path
import importlib.util
from dataclasses import replace
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation_core import engine, experiments
from ablation_core.config import ExperimentConfig
from ablation_core.data import NoduleDataset
from ablation_core.logging_utils import read_json
from ablation_core.models import build_model, parameter_count
from train import load_study, verify_baseline_settings, verify_loss_policies

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def original_module(path):
    spec = importlib.util.spec_from_file_location("baseline_architecture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("model,dropout,shape,count", [
    ("single2d", .2, (1,28,28), 25409),
    ("multiview2d", .2, (3,28,28), 25697),
    ("cnn3d", 0, (1,28,28,28), 69953)])
def test_model_and_input_match_prior_implementation(model, dropout, shape, count):
    module = original_module(ROOT / ("cnn3d/cnn3d_core/models.py" if model == "cnn3d" else "nodule_cnn/models.py"))
    baseline = module.build_model(model, dropout).eval()
    current = build_model(model, dropout).eval()
    current.load_state_dict(baseline.state_dict(), strict=True)
    assert parameter_count(current) == count
    images = np.random.default_rng(4).integers(0,256,(2,28,28,28),dtype=np.uint8)
    labels = np.array([[0],[1]], dtype=np.uint8)
    ds = NoduleDataset(images, labels, model)
    x, y, index = ds[1]
    assert tuple(x.shape) == shape and y.item() == 1 and index == 1
    for batch in (1,2):
        x = torch.stack([ds[i][0] for i in range(batch)])
        with torch.no_grad():
            torch.testing.assert_close(current(x), baseline(x), rtol=0, atol=0)


@pytest.mark.parametrize("weight", [1., 863/295])
def test_training_loss_and_update_match_reference(weight):
    model = torch.nn.Linear(2,1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[.3,-.2]]))
    class Flatten(torch.nn.Module):
        def forward(self,x):
            return model(x).reshape(-1)
    x = torch.tensor([[1.,2.],[3.,4.]])
    y = torch.tensor([0.,1.])
    reference = torch.nn.functional.binary_cross_entropy_with_logits(
        model(x).reshape(-1), y, pos_weight=torch.tensor(weight))
    grad, = torch.autograd.grad(reference, model.weight)
    expected_weight = model.weight.detach().clone() - .1*grad
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    loss = engine.train_one_epoch(Flatten(), [(x,y,torch.arange(2))], optimizer, torch.device("cpu"), weight)
    assert loss == pytest.approx(reference.item(), abs=1e-8)
    torch.testing.assert_close(model.weight, expected_weight)
    if weight == 1:
        ordinary = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor([-.1,.1]), y)
        weighted_one = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor([-.1,.1]), y, pos_weight=torch.tensor(1.))
        assert ordinary.item() == weighted_one.item()


def test_study_changes_only_loss_and_verifies_training_weight():
    study, runs = load_study(ROOT / "loss_ablation/study.json")
    assert len(runs) == 9
    verify_baseline_settings(study, runs)
    labels = np.array([0]*863 + [1]*295).reshape(-1,1)
    assert verify_loss_policies(runs, labels) == 863/295
    config, threads = runs[0]
    with pytest.raises(ValueError, match="weighted 2D"):
        verify_loss_policies([(replace(config,positive_weight=1.),threads)],labels)


def test_frozen_pipeline_uses_saved_threshold(tmp_path, monkeypatch):
    rng = np.random.default_rng(9)
    raw = {split:(rng.integers(0,256,(4,28,28,28),dtype=np.uint8),
                  np.array([[0],[1],[0],[1]],dtype=np.uint8)) for split in ("train","val","test")}
    configs = [ExperimentConfig(model="single2d",dropout=.2,positive_weight=2.5,max_epochs=1,batch_size=2),
               ExperimentConfig(model="cnn3d",dropout=0,positive_weight=1,max_epochs=1,batch_size=2)]
    manifest = {"archive_sha256":"synthetic-only"}
    cpu = torch.device("cpu")
    plan = experiments.freeze_plan(configs, manifest, tmp_path)
    with pytest.raises(RuntimeError, match="Finish every"):
        experiments.evaluate_plan(plan,tmp_path,cpu)
    paths=[engine.run_experiment(c,raw,manifest,tmp_path,cpu,"final") for c in configs]
    monkeypatch.setattr(experiments,"load_raw_splits",lambda *a,**k: ({"test":raw["test"]},manifest))
    summary,_ = experiments.evaluate_plan(plan,tmp_path,cpu)
    assert len(summary) == 2
    for path in paths:
        predictions=pd.read_csv(path/"test_predictions.csv")
        assert predictions.split_index.tolist() == [0,1,2,3]
        assert read_json(path/"metrics.json")["test_selected"]["threshold"] == read_json(path/"threshold.json")["threshold"]

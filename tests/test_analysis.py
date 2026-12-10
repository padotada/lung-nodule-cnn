"""Check post-training analyses against small, manually checkable saved artifacts."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis_tools.reporting import generate_report, read_runs, select_examples
from nodule_cnn.config import ExperimentConfig
from nodule_cnn.data import file_sha256
from nodule_cnn.engine import run_spec
from nodule_cnn.logging_utils import source_hash


@pytest.fixture
def saved_study(tmp_path):
    data = tmp_path / "data"
    root = tmp_path / "outputs"
    data.mkdir()
    root.mkdir()
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8).reshape(-1, 1)
    images = np.zeros((8, 28, 28, 28), dtype=np.uint8)
    for index in range(8):
        images[index] = index * 30
    archive_path = data / "nodulemnist3d.npz"
    np.savez_compressed(archive_path, test_images=images, test_labels=labels,
                        val_images=images, val_labels=labels)
    archive_hash = file_sha256(archive_path)
    entries, paths = [], []
    for model in ("single2d", "multiview2d"):
        run = root / f"{model}_seed7"
        run.mkdir()
        spec = run_spec(ExperimentConfig(model=model, max_epochs=3), archive_hash, "final")
        (run / "config.json").write_text(json.dumps(spec))
        (run / "training_complete.json").write_text(json.dumps({"best_epoch": 2, "epochs_completed": 3}))
        (run / "threshold.json").write_text(json.dumps({"threshold": 0.5}))
        history = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [.7, .5, .4],
                                "val_loss": [.7, .5, .6], "val_roc_auc": [.5, .8, .7]})
        history.to_csv(run / "history.csv", index=False)
        predictions = pd.DataFrame({"split_index": np.arange(8), "label": labels[:, 0],
                                    "probability": [.1, .9, .8, .2, .3, .7, .6, .4]})
        predictions.to_csv(run / "test_predictions.csv", index=False)
        predictions.to_csv(run / "validation_predictions.csv", index=False)
        paths.append(run)
        entries.append({"path": run.name, "spec": spec})
    plan_path = root / "final_plan.json"
    plan_path.write_text(json.dumps({"entries": entries}))
    return plan_path, data, paths


def test_full_report_matches_known_predictions_and_keeps_inputs(saved_study):
    plan, data, paths = saved_study
    before = {str(path): file_sha256(path) for run in paths for path in run.iterdir()}
    training_hash = source_hash()
    output, metrics, aggregate = generate_report(plan, data, examples_per_category=1)
    for metric in ["accuracy", "precision", "recall", "specificity", "f1", "f1_at_0_5"]:
        assert metrics[metric].tolist() == [.5, .5]
    assert metrics[["tn", "fp", "fn", "tp"]].to_numpy().tolist() == [[2, 2, 2, 2], [2, 2, 2, 2]]
    assert aggregate.n_seeds.tolist() == [1, 1]
    assert aggregate.f1_std.isna().all()
    for name in ["learning_curves.png", "confusion_matrices.png", "roc_pr_curves.png", "seed_comparison.png"]:
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    examples = pd.read_csv(output / "error_examples.csv")
    for model, group in examples.groupby("model"):
        assert group.category.tolist() == ["TN", "TP", "FP", "FN"]
        assert group.split_index.tolist() == [0, 1, 2, 3]
        assert (output / f"{model}_seed7/error_examples.png").is_file()
    pr = pd.read_csv(output / "pr_curve_points.csv")
    assert pr.threshold.isna().sum() == 2  # One final endpoint without threshold per run.
    assert before == {str(path): file_sha256(path) for run in paths for path in run.iterdir()}
    assert training_hash == source_hash()
    manifest = json.loads((output / "analysis_manifest.json").read_text())
    assert manifest["n_examples"] == 8 and manifest["n_runs"] == 2


def test_example_rule_uses_saved_threshold_and_lowest_indices(saved_study):
    plan, _, paths = saved_study
    (paths[0] / "threshold.json").write_text(json.dumps({"threshold": .8}))
    runs = read_runs(plan, "test")
    run = next(run for run in runs if run.model == "single2d")
    examples = select_examples(run, 1)
    assert examples.category.tolist() == ["TN", "TP", "FP", "FN"]
    assert examples.split_index.tolist() == [0, 1, 2, 3]
    row = examples[examples.split_index == 2].iloc[0]
    assert row.predicted_label == 1  # Equality uses p >= threshold.
    assert (examples.threshold == .8).all()


@pytest.mark.parametrize("problem", ["duplicate_index", "probability", "label_alignment"])
def test_invalid_predictions_fail_before_any_report(saved_study, problem):
    plan, data, paths = saved_study
    path = paths[0] / "test_predictions.csv"
    frame = pd.read_csv(path)
    if problem == "duplicate_index":
        frame.loc[1, "split_index"] = 0
    elif problem == "probability":
        frame.loc[1, "probability"] = 1.1
    else:
        frame.loc[1, "label"] = 0
    frame.to_csv(path, index=False)
    output = plan.parent / "report"
    with pytest.raises(ValueError):
        generate_report(plan, data, output)
    assert not output.exists()


def test_missing_test_predictions_requires_prior_evaluation(saved_study):
    plan, _, paths = saved_study
    (paths[0] / "test_predictions.csv").unlink()
    with pytest.raises(FileNotFoundError, match="only reads existing predictions"):
        read_runs(plan, "test")
    assert len(read_runs(plan, "val")) == 2


def test_archive_identity_and_label_alignment_are_verified(saved_study):
    plan, data, paths = saved_study
    with np.load(data / "nodulemnist3d.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["test_labels"] = 1 - arrays["test_labels"]
    np.savez_compressed(data / "nodulemnist3d.npz", **arrays)
    with pytest.raises(ValueError, match="archive does not match"):
        generate_report(plan, data)
    archive_hash = file_sha256(data / "nodulemnist3d.npz")
    plan_data = json.loads(plan.read_text())
    for entry, path in zip(plan_data["entries"], paths):
        entry["spec"]["archive_sha256"] = archive_hash
        (path / "config.json").write_text(json.dumps(entry["spec"]))
    plan.write_text(json.dumps(plan_data))
    with pytest.raises(ValueError, match="indices/labels do not match"):
        generate_report(plan, data)


def test_report_cannot_write_into_a_training_run(saved_study):
    plan, data, paths = saved_study
    with pytest.raises(ValueError, match="outside saved training"):
        generate_report(plan, data, paths[0] / "report")


def test_absent_outcome_categories_remain_empty(saved_study):
    plan, data, paths = saved_study
    for run_path in paths:
        path = run_path / "test_predictions.csv"
        frame = pd.read_csv(path)
        frame["probability"] = .1
        frame.to_csv(path, index=False)
    for run in read_runs(plan, "test"):
        examples = select_examples(run, 2)
        assert examples.category.tolist() == ["TN", "TN", "FN", "FN"]
    output, metrics, _ = generate_report(plan, data)
    assert (metrics.tp == 0).all() and (metrics.fp == 0).all()
    assert set(pd.read_csv(output / "error_examples.csv").category) == {"TN", "FN"}

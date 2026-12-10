"""Freeze final experiments before testing; write honest per-seed summaries."""
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .config import ExperimentConfig
from .data import NoduleDataset, load_raw_splits
from .engine import load_best, predict_probabilities, run_directory, run_spec
from .logging_utils import read_json, source_hash, write_csv, write_json
from .metrics import compute_metrics


def freeze_plan(configs, data_manifest, output_root):
    root = Path(output_root)
    entries = []
    for config in configs:
        spec = run_spec(config, data_manifest["archive_sha256"], "final")
        entries.append({"spec": spec, "path": str(run_directory(root, spec).relative_to(root))})
    plan = {"entries": entries,
            "threshold_policy": "Maximize validation F1; largest threshold among ties; also report 0.5"}
    path = root / "final_plan.json"
    if path.exists() and read_json(path) != plan:
        raise RuntimeError("A different final plan already exists. Use a new output folder for a new study.")
    if not path.exists():
        write_json(path, plan)
    return path


def evaluate_plan(plan_path, data_root, device):
    """Explicit final-only entry point; no tuning or threshold fitting happens here."""
    plan_path = Path(plan_path).resolve()
    root, plan = plan_path.parent, read_json(plan_path)
    if not plan.get("entries"):
        raise ValueError("Empty final plan")
    for entry in plan["entries"]:
        run = (root / entry["path"]).resolve()
        if not run.is_relative_to(root):
            raise ValueError("Run path is outside output folder")
        if not (run / "training_complete.json").exists():
            raise RuntimeError(f"Finish every frozen run before final testing. Missing: {run}")
        if read_json(run / "config.json") != entry["spec"]:
            raise RuntimeError("Run differs from frozen plan")
        if entry["spec"]["source_sha256"] != source_hash():
            raise RuntimeError("Source code changed after freezing")
    raw, manifest = load_raw_splits(data_root, splits=("test",))
    rows = []
    for entry in plan["entries"]:
        run, spec = root / entry["path"], entry["spec"]
        if manifest["archive_sha256"] != spec["archive_sha256"]:
            raise RuntimeError("Dataset archive changed after freezing")
        config = ExperimentConfig(**spec["config"])
        if (run / "metrics.json").exists():
            result = read_json(run / "metrics.json")
        else:
            model, checkpoint = load_best(run, device)
            if checkpoint["spec"] != spec:
                raise RuntimeError("Checkpoint differs from frozen configuration")
            loader = DataLoader(NoduleDataset(*raw["test"], mode=config.model),
                                batch_size=config.batch_size, shuffle=False, num_workers=0)
            predictions, loss = predict_probabilities(model, loader, device, config.positive_weight)
            threshold = read_json(run / "threshold.json")["threshold"]
            result = {"model": config.model, "seed": config.seed, "test_loss": loss,
                      "test_selected": compute_metrics(predictions.label, predictions.probability, threshold),
                      "test_0_5": compute_metrics(predictions.label, predictions.probability, 0.5)}
            write_csv(run / "test_predictions.csv", predictions)
            write_json(run / "metrics.json", result)
        row = {key: value for key, value in result.items() if not isinstance(value, dict)}
        for policy in ("test_selected", "test_0_5"):
            row.update({policy + "_" + key: value for key, value in result[policy].items()})
        training = read_json(run / "training_complete.json")
        for key in ("best_epoch", "epochs_completed", "trainable_parameters", "train_validation_seconds", "mean_epoch_seconds"):
            row[key] = training[key]
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["model", "seed"])
    write_csv(root / "test_summary.csv", summary)
    columns = ["test_selected_roc_auc", "test_selected_ap", "test_selected_accuracy",
               "test_selected_precision", "test_selected_recall", "test_selected_specificity",
               "test_selected_f1", "test_0_5_f1", "trainable_parameters", "mean_epoch_seconds"]
    aggregate = summary.groupby("model")[columns].agg(["mean", "std"])
    aggregate.columns = ["_".join(col) for col in aggregate.columns]
    write_csv(root / "test_aggregate.csv", aggregate.reset_index())
    return summary, aggregate

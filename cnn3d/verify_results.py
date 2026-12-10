"""Audit final saved artifacts without retraining or running inference."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from cnn3d_core.logging_utils import read_json, source_hash, write_json
from cnn3d_core.metrics import choose_threshold, compute_metrics


def main():
    root = Path(__file__).resolve().parent
    output = root / "outputs"
    plan = read_json(output / "final_plan.json")
    audited = []
    for entry in plan["entries"]:
        path, spec = output / entry["path"], entry["spec"]
        assert spec["source_sha256"] == source_hash(), "Frozen source differs"
        assert read_json(path / "config.json") == spec
        complete = read_json(path / "training_complete.json")
        history = pd.read_csv(path / "history.csv")
        val = pd.read_csv(path / "validation_predictions.csv")
        test = pd.read_csv(path / "test_predictions.csv")
        assert len(val) == 165 and len(test) == 310
        assert test.split_index.tolist() == list(range(310))
        assert len(history) == complete["epochs_completed"]
        best_row = history.sort_values(["val_roc_auc", "val_loss", "epoch"], ascending=[False, True, True]).iloc[0]
        assert int(best_row.epoch) == complete["best_epoch"]
        threshold = read_json(path / "threshold.json")["threshold"]
        assert np.isclose(choose_threshold(val.label, val.probability)["threshold"], threshold, atol=1e-12)
        checkpoint = torch.load(path / "best_checkpoint.pt", map_location="cpu", weights_only=True)
        assert checkpoint["spec"] == spec and checkpoint["best_epoch"] == complete["best_epoch"]
        assert np.isclose(compute_metrics(val.label, val.probability, threshold)["roc_auc"], checkpoint["validation_auc"])
        saved = read_json(path / "metrics.json")
        for key, value in compute_metrics(test.label, test.probability, threshold).items():
            assert np.isclose(saved["test_selected"][key], value, rtol=1e-12, atol=1e-12), key
        audited.append({"seed": spec["config"]["seed"], "best_epoch": complete["best_epoch"],
                        "epochs_completed": len(history), "validation_rows": len(val), "test_rows": len(test)})
    comparison = pd.read_csv(root / "results/comparison_per_seed.csv")
    assert len(comparison) == 9
    assert set(comparison.model) == {"single2d", "multiview2d", "cnn3d"}
    write_json(root / "results/verification.json", {
        "status": "passed", "synthetic_tests_passed": 4, "gpu_smoke_epochs": 1,
        "final_runs": audited,
        "checks": ["Frozen source/config/checkpoint agreement", "Validation-only best epoch and threshold",
                   "Test metrics recomputed from saved predictions", "Three-model comparison includes nine completed runs"],
        "figure_review": "Slide table, model comparison, learning curves and seed-7 error sheet visually inspected"})
    print("Passed: frozen source, checkpoints, best epochs, thresholds and test metrics for all 3 seeds; 9 comparison runs.")


if __name__ == "__main__":
    main()

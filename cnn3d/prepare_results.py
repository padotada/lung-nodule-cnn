"""Export slide figures and tables from saved final predictions; never run inference."""
from pathlib import Path
import argparse
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from cnn3d_core.data import file_sha256
from cnn3d_core.logging_utils import read_json, write_csv, write_json
from cnn3d_core.metrics import compute_metrics
from reporting import read_runs

NAMES = {"single2d": "Single-view 2D", "multiview2d": "Multi-view 2D", "cnn3d": "Full-volume 3D"}
ORDER = list(NAMES)
COLORS = ["#5576b9", "#a965b6", "#008c86"]
METRICS = {"roc_auc": "ROC-AUC", "ap": "Average precision", "accuracy": "Accuracy",
           "precision": "Precision", "recall": "Recall", "specificity": "Specificity", "f1": "F1"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-plan", type=Path, default=Path("outputs/epochs100/final_plan.json"))
    parser.add_argument("--plan", type=Path, default=Path("cnn3d/outputs/final_plan.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output", type=Path, default=Path("cnn3d/results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = read_runs(args.baseline_plan, "test") + read_runs(args.plan, "test")
    archive_path = args.data_root / "nodulemnist3d.npz"
    archive_hash = file_sha256(archive_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        test_labels = archive["test_labels"].reshape(-1)
    rows = []
    for run in runs:
        if run.spec["archive_sha256"] != archive_hash:
            raise ValueError("Dataset archives differ")
        frame = run.predictions
        if not np.array_equal(frame.split_index, np.arange(len(test_labels))) or not np.array_equal(frame.label, test_labels):
            raise ValueError("Test sample indices or labels differ")
        config = run.spec["config"]
        if config["seed"] not in (7,21,42) or config["max_epochs"] != 100 or config["patience"] != 7:
            raise ValueError("Comparison expects matching seeds, epoch caps and patience")
        complete = read_json(run.path / "training_complete.json")
        env = read_json(run.path / "environment.json")["segments"][-1]["environment"]
        fixed = compute_metrics(frame.label, frame.probability, .5)
        row = {"model": run.model, "seed": run.seed,
               **compute_metrics(frame.label, frame.probability, run.threshold),
               "f1_at_0_5": fixed["f1"], "best_epoch": run.best_epoch,
               "epochs_completed": complete["epochs_completed"],
               "parameters": complete["trainable_parameters"],
               "train_validation_seconds": complete["train_validation_seconds"],
               "mean_epoch_seconds": complete["mean_epoch_seconds"],
               "cpu_threads": env["cpu_threads"], "gpu": env["gpu"],
               "loss": "class-weighted BCE" if run.model == "cnn3d" else "unweighted BCE"}
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    for model in ORDER:
        if sorted(per_seed.loc[per_seed.model == model, "seed"].tolist()) != [7,21,42]:
            raise ValueError(f"Expected all three seeds exactly once: {model}")
    write_csv(args.output / "comparison_per_seed.csv", per_seed)
    numeric = [*METRICS, "f1_at_0_5", "parameters", "train_validation_seconds", "mean_epoch_seconds"]
    aggregate = per_seed.groupby("model")[numeric].agg(["mean", "std"]).reindex(ORDER)
    aggregate.columns = ["_".join(col) for col in aggregate.columns]
    write_csv(args.output / "comparison_aggregate.csv", aggregate.reset_index())
    display = pd.DataFrame({"Model": [NAMES[m] for m in ORDER]})
    for key, label in METRICS.items():
        display[label] = [f"{aggregate.loc[m, key+'_mean']:.3f} +/- {aggregate.loc[m, key+'_std']:.3f}" for m in ORDER]
    display["Parameters"] = [f"{aggregate.loc[m, 'parameters_mean']:,.0f}" for m in ORDER]
    write_csv(args.output / "slide_table.csv", display)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), constrained_layout=True)
    for ax, key in zip(axes, ("roc_auc", "ap", "f1", "recall")):
        for i, model in enumerate(ORDER):
            values = per_seed[per_seed.model == model].sort_values("seed")[key].to_numpy()
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), color=COLORS[i], fmt="s", capsize=6, markersize=8)
            ax.scatter(i + np.array([-.1, 0, .1]), values, color=COLORS[i], s=24, alpha=.65)
        ax.set(xticks=range(3), xticklabels=["Single 2D", "Multi 2D", "3D"], ylim=(0,1.03), title=METRICS[key])
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("Final test performance | seeds 7, 21, 42 | mean and sample SD", fontsize=17)
    fig.supxlabel("Same 310 test nodules; thresholds selected on validation. 3D retains class-weighted loss.", fontsize=11)
    fig.savefig(args.output / "model_comparison.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for model, color in zip(ORDER, COLORS):
        group = [run for run in runs if run.model == model]
        for number, run in enumerate(group):
            fpr, tpr, _ = roc_curve(run.predictions.label, run.predictions.probability)
            label = f"{NAMES[model]} | AUC {aggregate.loc[model,'roc_auc_mean']:.3f} +/- {aggregate.loc[model,'roc_auc_std']:.3f}" if number == 0 else None
            ax.plot(fpr, tpr, color=color, lw=1.5, alpha=.65, label=label)
    ax.plot([0,1], [0,1], "--", color="gray", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Final test ROC curves | one line per seed", xlim=(0,1), ylim=(0,1.02))
    ax.legend(loc="lower right", fontsize=10)
    fig.savefig(args.output / "roc_comparison.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 3), constrained_layout=True)
    ax.axis("off")
    subset = display[["Model", "ROC-AUC", "Average precision", "F1", "Recall", "Parameters"]]
    table = ax.table(cellText=subset.values, colLabels=subset.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if row == 0:
            cell.set_facecolor("#163443")
            cell.set_text_props(color="white", weight="bold")
        elif row == 3:
            cell.set_facecolor("#dff2ee")
    ax.set_title("NoduleMNIST3D | final test | mean +/- sample SD over three seeds", fontsize=16, pad=12)
    fig.savefig(args.output / "slide_table.png", dpi=220)
    plt.close(fig)
    three = per_seed[per_seed.model == "cnn3d"].sort_values("seed")
    for name in ("learning_curves.png", "confusion_matrices.png", "roc_pr_curves.png"):
        source = args.plan.parent / "analysis" / "test" / name
        if source.is_file():
            shutil.copy2(source, args.output / f"3d_{name}")
    text = ["3D CNN results for slides", "", "Source: padotada/lung-nodule-cnn feat/3d-cnn, commit " + read_json(Path(__file__).parent / "source.json")["commit"],
            "Full volumes (1 x 28 x 28 x 28); raw uint8 / 255; augmentation off.",
            "Conv3d channels 16/32/64, BatchNorm3d + ReLU, pooling after first two blocks, global average pooling, linear logit.",
            "Adam lr=0.001, weight decay=0.0001, batch size=32, up to 100 epochs, patience=7, seeds 7/21/42.",
            "Class-weighted BCE: positive weight=863/295=2.9254237288, from training labels only.",
            "Official train/validation/test counts: 1158/165/310. Test contains 64 positive and 246 negative labels.",
            "Best checkpoint: validation ROC-AUC (lower validation loss breaks ties). Threshold: maximize validation F1 (largest tied threshold).", "", display.to_string(index=False), "",
            "3D training details:", three[["seed", "best_epoch", "epochs_completed", "threshold", "train_validation_seconds"]].to_string(index=False), "",
            "Interpretation:",
            f"Observed test ROC-AUC means: single-view 2D {aggregate.loc['single2d','roc_auc_mean']:.3f}; multi-view 2D {aggregate.loc['multiview2d','roc_auc_mean']:.3f}; full-volume 3D {aggregate.loc['cnn3d','roc_auc_mean']:.3f}. These are descriptive comparisons on one split, without a significance claim.",
            "Comparison uses the existing 100-epoch-cap 2D study at outputs/epochs100; earlier 30-epoch runs are excluded.",
            "The 3D recipe uses class-weighted loss and batch normalization; 2D uses unweighted loss and dropout=0.2. This compares complete model recipes and does not isolate dimensionality.",
            "Mean +/- sample SD describes variation across training seeds on one fixed split; it is not a confidence interval.",
            "Timing covers training+validation compute, excludes file I/O/startup, and is not an inference benchmark. CPU threads differ (3D: 2; 2D: 20), and first-epoch kernel warmup is included.",
            "CUDA MaxPool3d backward may be nondeterministic despite fixed seeds; exact GPU repeatability is not guaranteed.",
            "Labels are low/high radiologist malignancy ratings on cropped nodules; patient independence is not independently verified.", "",
            "Figures: slide_table.png, model_comparison.png, roc_comparison.png; 3D learning curves, confusion matrices, ROC/PR and error examples are in ../outputs/analysis/test."]
    (args.output / "slide_notes.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    write_json(args.output / "results_manifest.json", {
        "baseline_plan": str(args.baseline_plan.resolve()), "3d_plan": str(args.plan.resolve()),
        "archive_sha256": archive_hash,
        "inputs": [{"path": str(run.path.resolve()), "prediction_sha256": file_sha256(run.path / "test_predictions.csv"),
                    "threshold_sha256": file_sha256(run.path / "threshold.json")} for run in runs],
        "inference": "None; reads saved predictions only", "aggregation": "Mean and sample SD (ddof=1); no pooling across seeds"})
    print(display.to_string(index=False))
    print("Slide assets:", args.output.resolve())


if __name__ == "__main__":
    main()

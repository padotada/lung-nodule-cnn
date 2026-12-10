"""Generate descriptive analyses from completed runs without training or inference."""
from dataclasses import dataclass
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from ablation_core.data import file_sha256, make_multiview
from ablation_core.logging_utils import read_json, write_csv, write_json
from ablation_core.metrics import compute_metrics


@dataclass
class SavedRun:
    path: Path
    spec: dict
    history: pd.DataFrame
    predictions: pd.DataFrame
    threshold: float
    best_epoch: int

    @property
    def model(self):
        return self.spec["config"]["model"]

    @property
    def seed(self):
        return self.spec["config"]["seed"]

    @property
    def name(self):
        return f"{self.model}_seed{self.seed}"


def read_runs(plan_path, split):
    """Require aligned, already saved predictions; never expose a new test split."""
    if split not in ("val", "test"):
        raise ValueError("split must be val or test")
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    if not plan.get("entries"):
        raise ValueError("The final plan has no runs")
    filename = "test_predictions.csv" if split == "test" else "validation_predictions.csv"
    runs, identities = [], set()
    for entry in plan["entries"]:
        path = (plan_path.parent / entry["path"]).resolve()
        if not path.is_relative_to(plan_path.parent):
            raise ValueError("Run path is outside the output folder")
        if read_json(path / "config.json") != entry["spec"]:
            raise ValueError(f"Run configuration differs from the plan: {path.name}")
        complete = read_json(path / "training_complete.json")
        if not (path / filename).is_file():
            raise FileNotFoundError(
                f"Missing {path / filename}. Analysis only reads existing predictions. "
                "Use --split val for validation, or finish final evaluation first.")
        frame = pd.read_csv(path / filename)
        if not {"split_index", "label", "probability"}.issubset(frame.columns) or frame.empty:
            raise ValueError(f"Missing prediction columns or empty predictions: {path.name}")
        indices = frame["split_index"].to_numpy()
        probabilities = frame["probability"].to_numpy()
        if (not np.isfinite(indices).all() or (indices < 0).any()
                or (indices != np.floor(indices)).any() or frame.split_index.duplicated().any()):
            raise ValueError(f"Invalid or duplicate split indices: {path.name}")
        if (not frame.label.isin([0, 1]).all() or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()):
            raise ValueError(f"Invalid labels or probabilities: {path.name}")
        frame = frame.sort_values("split_index").reset_index(drop=True)
        frame["split_index"] = frame.split_index.astype(int)
        frame["label"] = frame.label.astype(int)
        if frame.label.nunique() != 2:
            raise ValueError("ROC/PR analysis requires both classes")
        threshold = float(read_json(path / "threshold.json")["threshold"])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"Invalid saved threshold: {path.name}")
        history = pd.read_csv(path / "history.csv")
        required = ["epoch", "train_loss", "val_loss", "val_roc_auc"]
        if (not set(required).issubset(history.columns) or history.empty
                or not np.isfinite(history[required].to_numpy()).all()):
            raise ValueError(f"Invalid learning history: {path.name}")
        if history.epoch.tolist() != list(range(1, len(history) + 1)):
            raise ValueError(f"History must contain consecutive epochs: {path.name}")
        best_epoch = int(complete["best_epoch"])
        if complete["epochs_completed"] != len(history) or best_epoch not in history.epoch.values:
            raise ValueError(f"Completion record disagrees with history: {path.name}")
        run = SavedRun(path, entry["spec"], history, frame, threshold, best_epoch)
        identity = (run.model, run.seed)
        if identity in identities:
            raise ValueError("Plan contains duplicate model/seed runs")
        identities.add(identity)
        if runs and not frame[["split_index", "label"]].equals(
                runs[0].predictions[["split_index", "label"]]):
            raise ValueError("Runs have different split indices or labels")
        runs.append(run)
    return sorted(runs, key=lambda run: (run.model, run.seed))


def load_example_volumes(runs, data_root, split):
    """Verify archive identity and every label/index before illustrating examples."""
    archive_path = Path(data_root) / "nodulemnist3d.npz"
    archive_hash = file_sha256(archive_path)
    if any(run.spec["archive_sha256"] != archive_hash for run in runs):
        raise ValueError("Dataset archive does not match the frozen runs")
    with np.load(archive_path, allow_pickle=False) as archive:
        images = archive[f"{split}_images"]
        labels = archive[f"{split}_labels"].reshape(-1)
    if images.dtype != np.uint8 or images.shape != (len(labels), 28, 28, 28):
        raise ValueError("Expected uint8 volumes of shape (N,28,28,28)")
    for run in runs:
        frame = run.predictions
        if (not np.array_equal(frame.split_index, np.arange(len(labels)))
                or not np.array_equal(frame.label.to_numpy(), labels)):
            raise ValueError("Saved indices/labels do not match the complete archive split")
    return images


def classify_predictions(run):
    frame = run.predictions.copy()
    frame["predicted_label"] = (frame.probability >= run.threshold).astype(int)
    frame["category"] = np.select(
        [(frame.label == 0) & (frame.predicted_label == 0),
         (frame.label == 1) & (frame.predicted_label == 1),
         (frame.label == 0) & (frame.predicted_label == 1)],
        ["TN", "TP", "FP"], default="FN")
    frame["model"], frame["seed"], frame["threshold"] = run.model, run.seed, run.threshold
    return frame


def select_examples(run, count):
    """Prespecified rule: lowest original indices in each outcome category."""
    if type(count) is not int or not 1 <= count <= 5:
        raise ValueError("examples_per_category must be an integer from 1 to 5")
    frame = classify_predictions(run)
    selected = [frame[frame.category == category].sort_values("split_index").head(count)
                for category in ("TN", "TP", "FP", "FN")]
    return pd.concat(selected, ignore_index=True)


def save_figure(fig, path):
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_learning_curves(runs, output):
    models = sorted({run.model for run in runs})
    fig, axes = plt.subplots(len(models), 2, figsize=(12, 3.7 * len(models)), squeeze=False,
                             constrained_layout=True)
    for row, model in enumerate(models):
        for number, run in enumerate(run for run in runs if run.model == model):
            color = f"C{number % 10}"
            h = run.history
            axes[row, 0].plot(h.epoch, h.train_loss, "--", color=color, label=f"Seed {run.seed}: train")
            axes[row, 0].plot(h.epoch, h.val_loss, color=color, label=f"Seed {run.seed}: validation")
            axes[row, 1].plot(h.epoch, h.val_roc_auc, color=color, label=f"Seed {run.seed}")
            best = h[h.epoch == run.best_epoch].iloc[0]
            axes[row, 1].scatter([run.best_epoch], [best.val_roc_auc], color=color, marker="*", s=110)
        for col, ylabel in enumerate(("BCE loss (configured weighting)", "Validation ROC-AUC")):
            axes[row, col].set(title=model, xlabel="Epoch", ylabel=ylabel)
            axes[row, col].grid(alpha=0.2)
            axes[row, col].legend(fontsize=8)
        axes[row, 1].set_ylim(0, 1.02)
    fig.suptitle("Training histories | stars mark saved best checkpoints", fontsize=13)
    save_figure(fig, output / "learning_curves.png")


def plot_confusion_matrices(runs, output, split):
    models, seeds = sorted({run.model for run in runs}), sorted({run.seed for run in runs})
    fig, axes = plt.subplots(len(models), len(seeds), figsize=(4 * len(seeds), 3.7 * len(models)),
                             squeeze=False, constrained_layout=True)
    maximum = max(confusion_matrix(run.predictions.label,
                  run.predictions.probability >= run.threshold, labels=[0, 1]).max() for run in runs)
    for row, model in enumerate(models):
        for col, seed in enumerate(seeds):
            ax = axes[row, col]
            run = next((run for run in runs if (run.model, run.seed) == (model, seed)), None)
            if run is None:
                ax.axis("off")
                continue
            matrix = confusion_matrix(run.predictions.label,
                                      run.predictions.probability >= run.threshold, labels=[0, 1])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
            percentages = matrix / matrix.sum(axis=1, keepdims=True)
            for y in range(2):
                for x in range(2):
                    name = [["TN", "FP"], ["FN", "TP"]][y][x]
                    ax.text(x, y, f"{name}: {matrix[y, x]}\n{percentages[y, x]:.1%} of true class",
                            ha="center", va="center", fontsize=9,
                            color="white" if matrix[y, x] > maximum / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["0 (low)", "1 (high)"],
                   yticklabels=["0 (low)", "1 (high)"], xlabel="Predicted rating class",
                   ylabel="True rating class", title=f"{model}, seed {seed}\nThreshold {run.threshold:.4f}")
    fig.suptitle(f"{split.upper()} confusion matrices | saved validation thresholds", fontsize=13)
    save_figure(fig, output / "confusion_matrices.png")


def plot_roc_pr(runs, output, split):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    models, seeds = sorted({run.model for run in runs}), sorted({run.seed for run in runs})
    styles = ["-", "--", ":", "-."]
    roc_rows, pr_rows = [], []
    for run in runs:
        y, p = run.predictions.label, run.predictions.probability
        scores = compute_metrics(y, p, run.threshold)
        fpr, tpr, thresholds = roc_curve(y, p)
        precision, recall, pr_thresholds = precision_recall_curve(y, p)
        style = dict(color=f"C{models.index(run.model) % 10}",
                     linestyle=styles[seeds.index(run.seed) % len(styles)])
        label = f"{run.model}, seed {run.seed}"
        axes[0].plot(fpr, tpr, label=f"{label} (AUC {scores['roc_auc']:.3f})", **style)
        axes[1].step(recall, precision, where="post", label=f"{label} (AP {scores['ap']:.3f})", **style)
        roc_rows.extend(dict(model=run.model, seed=run.seed, fpr=x, tpr=z, threshold=t)
                        for x, z, t in zip(fpr, tpr, thresholds))
        pr_rows.extend(dict(model=run.model, seed=run.seed, recall=r, precision=p, threshold=t)
                       for r, p, t in zip(recall, precision, np.r_[pr_thresholds, np.nan]))
    prevalence = float(runs[0].predictions.label.mean())
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", label="Chance ranking")
    axes[1].axhline(prevalence, color="gray", linestyle=":", label=f"Prevalence ({prevalence:.3f})")
    for ax, title, xlabel, ylabel in zip(axes, ("ROC", "Precision-recall"),
                                       ("False-positive rate", "Recall"),
                                       ("True-positive rate", "Precision")):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="lower right" if title == "ROC" else "lower left")
    fig.suptitle(f"{split.upper()} predictions | each line is one saved run", fontsize=13)
    save_figure(fig, output / "roc_pr_curves.png")
    write_csv(output / "roc_curve_points.csv", pd.DataFrame(roc_rows))
    write_csv(output / "pr_curve_points.csv", pd.DataFrame(pr_rows))


def summarize_runs(runs):
    rows = []
    for run in runs:
        frame = run.predictions
        row = dict(model=run.model, seed=run.seed, best_epoch=run.best_epoch,
                   epochs_completed=len(run.history), max_epochs=run.spec["config"]["max_epochs"],
                   **compute_metrics(frame.label, frame.probability, run.threshold))
        row["f1_at_0_5"] = compute_metrics(frame.label, frame.probability, 0.5)["f1"]
        row["n_examples"] = len(frame)
        row["positive_fraction"] = float(frame.label.mean())
        row["majority_baseline_accuracy"] = max(row["positive_fraction"], 1 - row["positive_fraction"])
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["model", "seed"])
    names = ["roc_auc", "ap", "accuracy", "precision", "recall", "specificity", "f1", "f1_at_0_5"]
    aggregate = metrics.groupby("model")[names].agg(["mean", "std"])
    aggregate.columns = ["_".join(column) for column in aggregate.columns]
    aggregate.insert(0, "n_seeds", metrics.groupby("model").size())
    return metrics, aggregate.reset_index()


def plot_seed_comparison(metrics, output, split):
    models, seeds = sorted(metrics.model.unique()), sorted(metrics.seed.unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    offsets = dict(zip(seeds, np.linspace(-0.13, 0.13, len(seeds)) if len(seeds) > 1 else [0]))
    labels = {"roc_auc": "ROC-AUC", "ap": "Average precision", "accuracy": "Accuracy",
              "precision": "Precision", "recall": "Recall", "f1": "F1"}
    for ax, (metric, label) in zip(axes.flat, labels.items()):
        for seed in seeds:
            values = metrics[metrics.seed == seed].set_index("model").reindex(models)[metric]
            x = np.arange(len(models)) + offsets[seed]
            ax.plot(x, values, color="0.8", linewidth=0.8, zorder=1)
            ax.scatter(x, values, label=f"Seed {seed}", color=f"C{seeds.index(seed) % 10}", zorder=2)
        for index, model in enumerate(models):
            values = metrics.loc[metrics.model == model, metric]
            ax.errorbar(index, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else None,
                        fmt="D", color="black", capsize=4, markersize=4, zorder=3)
        ax.set(title=label, xticks=np.arange(len(models)), xticklabels=models, ylim=(0, 1.02))
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{split.upper()} per-seed comparison | black diamonds: mean +/- sample SD\n"
                 "SD describes training variation on one split, not a confidence interval", fontsize=12)
    save_figure(fig, output / "seed_comparison.png")


def plot_examples(run, images, output, split, count):
    examples = select_examples(run, count)
    rows = []
    for category in ("TN", "TP", "FP", "FN"):
        subset = examples[examples.category == category]
        rows.extend([(category, row) for _, row in subset.iterrows()] if len(subset) else [(category, None)])
    fig, axes = plt.subplots(len(rows), 4, figsize=(11, 1.85 * len(rows)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.05, 1, 1, 1]}, constrained_layout=True)
    for row_index, (category, example) in enumerate(rows):
        info = axes[row_index, 0]
        info.axis("off")
        if example is None:
            info.text(0, .5, f"{category}: no examples", va="center", fontsize=10)
            for ax in axes[row_index, 1:]:
                ax.axis("off")
            continue
        volume_index = int(example.split_index)
        info.text(0, .5, f"{category} | {split} #{volume_index}\n"
                  f"True: {int(example.label)}\nPredicted: {int(example.predicted_label)}\n"
                  f"P(high): {example.probability:.3f}", va="center", fontsize=10)
        planes = make_multiview(images[volume_index])
        for axis, ax in enumerate(axes[row_index, 1:]):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(planes[axis], cmap="gray", vmin=0, vmax=1)
            role = ("plane within full volume" if run.model == "cnn3d" else ("model input" if run.model == "multiview2d" or axis == 0 else "context only"))
            ax.set_title(f"Axis-{axis} ({role})", fontsize=9)
    fig.suptitle(f"{run.model}, seed {run.seed} | threshold {run.threshold:.4f}\n"
                 "First original indices in each category; illustrative, not representative", fontsize=11)
    save_figure(fig, output / "error_examples.png")
    write_csv(output / "error_examples.csv", examples)
    return examples


def generate_report(plan_path, data_root="nodule_data", output_root=None, split="test",
                    examples_per_category=2):
    """Build all five analyses from saved artifacts and verified raw volumes."""
    if type(examples_per_category) is not int or not 1 <= examples_per_category <= 5:
        raise ValueError("examples_per_category must be an integer from 1 to 5")
    plan_path = Path(plan_path).resolve()
    runs = read_runs(plan_path, split)
    images = load_example_volumes(runs, data_root, split)
    output = Path(output_root) if output_root else plan_path.parent / "analysis" / split
    output = output.resolve()
    if any(output == run.path or output.is_relative_to(run.path) for run in runs):
        raise ValueError("Analysis output must be outside saved training run directories")
    output.mkdir(parents=True, exist_ok=True)
    metrics, aggregate = summarize_runs(runs)
    write_csv(output / "per_seed_metrics.csv", metrics)
    write_csv(output / "aggregate_metrics.csv", aggregate)
    plot_learning_curves(runs, output)
    plot_confusion_matrices(runs, output, split)
    plot_roc_pr(runs, output, split)
    plot_seed_comparison(metrics, output, split)
    selected, predictions, inputs = [], [], []
    for run in runs:
        directory = output / run.name
        directory.mkdir(exist_ok=True)
        selected.append(plot_examples(run, images, directory, split, examples_per_category))
        predictions.append(classify_predictions(run))
        prediction_file = "test_predictions.csv" if split == "test" else "validation_predictions.csv"
        inputs.append(dict(model=run.model, seed=run.seed, run_path=str(run.path),
                           history_sha256=file_sha256(run.path / "history.csv"),
                           predictions_sha256=file_sha256(run.path / prediction_file),
                           threshold_sha256=file_sha256(run.path / "threshold.json")))
    write_csv(output / "error_examples.csv", pd.concat(selected, ignore_index=True))
    write_csv(output / "classified_predictions.csv", pd.concat(predictions, ignore_index=True))
    manifest = dict(split=split, n_runs=len(runs), n_examples=len(images), inputs=inputs,
                    plan_path=str(plan_path), plan_sha256=file_sha256(plan_path),
                    threshold_policy="Use each run's saved validation-selected threshold; never refit.",
                    example_selection=f"First {examples_per_category} original indices in each TN/TP/FP/FN category.",
                    aggregation="Mean and sample SD across seeds; no pooled duplicate cases or seed ensemble.",
                    curve_notes="PR final endpoint has no threshold; ROC may start at infinite threshold. AP is average precision.",
                    files=sorted(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()
                                 and path.name != "analysis_manifest.json"))
    write_json(output / "analysis_manifest.json", manifest)
    return output, metrics, aggregate

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
from evaluate import load_all, best_threshold_f1, evaluate_run

NAMES = {"single": "Single-view 2D", "multi": "Multi-view 2D", "3d": "3D"}

def group_by_model(runs):
    out = {}
    for r in runs:
        out.setdefault(r["model"], []).append(r)
    return out

def plot_roc(runs, path="results/roc_curves.png"):
    """Mean ROC across seeds per model (interpolated), on one plot."""
    grid = np.linspace(0, 1, 101)
    plt.figure(figsize=(5, 5))
    for model, rs in group_by_model(runs).items():
        tprs = []
        for r in rs:
            fpr, tpr, _ = roc_curve(r["test_y"], r["test_prob"])
            tprs.append(np.interp(grid, fpr, tpr))
        mean = np.mean(tprs, axis=0)
        plt.plot(grid, mean, label=NAMES.get(model, model))
        if len(tprs) > 1:
            sd = np.std(tprs, axis=0)
            plt.fill_between(grid, mean - sd, mean + sd, alpha=0.15)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Test ROC curves (mean ± std over seeds)")
    plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

def plot_confusion_matrices(runs, path="results/confusion_matrices.png"):
    """Seed-0 (or first) run per model; threshold chosen on validation."""
    groups = group_by_model(runs)
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (model, rs) in zip(axes, groups.items()):
        r = min(rs, key=lambda x: x["seed"])
        thr = best_threshold_f1(r["val_y"], r["val_prob"])
        cm = confusion_matrix(r["test_y"], (r["test_prob"] >= thr).astype(int),
                              labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{NAMES.get(model, model)} (seed {r['seed']})")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def plot_cost(runs, path="results/cost_comparison.png"):
    groups = group_by_model(runs)
    models = list(groups)
    labels = [NAMES.get(m, m) for m in models]
    params = [groups[m][0]["n_params"] for m in models]
    t_mean = [np.mean([r["train_time"] for r in groups[m]]) for m in models]
    t_std = [np.std([r["train_time"] for r in groups[m]]) for m in models]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    a1.bar(labels, params); a1.set_title("Parameter count")
    a2.bar(labels, t_mean, yerr=t_std, capsize=4)
    a2.set_title("Training time (s)")
    for a in (a1, a2):
        a.tick_params(axis="x", rotation=15)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def plot_metric_bars(df, metrics=("roc_auc", "f1", "recall", "specificity"),
                     path="results/metric_bars.png"):
    """df = per-run DataFrame from evaluate.results_table."""
    models = list(df["model"].unique())
    x = np.arange(len(metrics)); w = 0.8 / len(models)
    plt.figure(figsize=(7, 4))
    for i, m in enumerate(models):
        sub = df[df["model"] == m]
        plt.bar(x + i * w, [sub[k].mean() for k in metrics], w,
                yerr=[sub[k].std() if len(sub) > 1 else 0 for k in metrics],
                capsize=3, label=NAMES.get(m, m))
    plt.xticks(x + w * (len(models) - 1) / 2, metrics)
    plt.ylim(0, 1); plt.legend(); plt.title("Test metrics (mean ± std)")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def disagreements(runs, seed=0):
    """Test indices where models disagree. Needs the same test order for every model."""
    preds = {}
    for r in runs:
        if r["seed"] != seed:
            continue
        thr = best_threshold_f1(r["val_y"], r["val_prob"])
        preds[r["model"]] = (r["test_prob"] >= thr).astype(int)
        y = r["test_y"]
    stack = np.stack(list(preds.values()))
    idx = np.where(stack.min(0) != stack.max(0))[0]
    return idx, preds, y

if __name__ == "__main__":
    import pandas as pd
    from evaluate import results_table
    runs = load_all()
    df, _ = results_table(runs)
    plot_roc(runs); plot_confusion_matrices(runs)
    plot_cost(runs); plot_metric_bars(df)
    idx, preds, y = disagreements(runs)
    print(f"{len(idx)} test nodules where the models disagree: {idx[:20]}")
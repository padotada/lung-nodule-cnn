import glob
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             confusion_matrix, precision_recall_curve)

def load_run(path):
    d = np.load(path, allow_pickle=True)
    return {
        "model": str(d["model"]), "seed": int(d["seed"]),
        "val_y": d["val_y"], "val_prob": d["val_prob"],
        "test_y": d["test_y"], "test_prob": d["test_prob"],
        "n_params": int(d["n_params"]), "train_time": float(d["train_time"]),
    }

def load_all(pattern="models/preds_*.npz"):
    return [load_run(p) for p in sorted(glob.glob(pattern))]

def best_threshold_f1(y_true, y_prob):
    """Pick the threshold that maximizes F1. Call on VALIDATION data only."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])

def compute_metrics(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)          # sensitivity
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "specificity": tn / max(tn + fp, 1),
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "threshold": thr,
    }

def evaluate_run(run):
    """Threshold from validation, metrics on test."""
    thr = best_threshold_f1(run["val_y"], run["val_prob"])
    m = compute_metrics(run["test_y"], run["test_prob"], thr)
    m.update(model=run["model"], seed=run["seed"],
             n_params=run["n_params"], train_time=run["train_time"])
    return m

def results_table(runs):
    """One row per run, plus a mean ± std summary per model."""
    df = pd.DataFrame([evaluate_run(r) for r in runs])
    cols = ["roc_auc", "accuracy", "precision", "recall", "specificity",
            "f1", "n_params", "train_time"]
    g = df.groupby("model")[cols]
    mean, std = g.mean(), g.std()
    summary = mean.copy().astype(object)
    for c in cols:
        if c in ("n_params",):
            summary[c] = mean[c].round(0).astype(int).astype(str)
        else:
            summary[c] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}"
                          for m, s in zip(mean[c], std[c])]
    return df, summary

def print_summary(summary):
    for model, row in summary.iterrows():
        print(model)
        for metric, value in row.items():
            print(f"  {metric}: {value}")
        print()


if __name__ == "__main__":
    runs = load_all()
    df, summary = results_table(runs)
    df.to_csv("results/results_per_run.csv", index=False)
    summary.to_csv("results/results_summary.csv")
    print_summary(summary)
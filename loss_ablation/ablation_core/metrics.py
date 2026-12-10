"""Ranking metrics, threshold metrics and validation-only threshold selection."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve)

def validate_predictions(labels, probabilities):
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) == 0 or len(y) != len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected equally sized nonempty binary labels and probabilities.')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Probabilities must be finite and in [0,1].')
    return y, p


def compute_metrics(labels, probabilities, threshold):
    y, p = validate_predictions(labels, probabilities)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y)) == 2
    # JSON null explicitly marks undefined ranking metrics for a one-class subset.
    return dict(roc_auc=float(roc_auc_score(y, p)) if both_classes else None,
                ap=float(average_precision_score(y, p)) if both_classes else None,
                accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                specificity=float(tn / (tn + fp)) if tn + fp else 0.0,
                f1=float(f1_score(y, pred, zero_division=0)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold))


def choose_threshold(labels, probabilities):
    y, p = validate_predictions(labels, probabilities)
    if len(np.unique(y)) != 2:
        raise ValueError('Validation F1 threshold selection requires both classes.')
    precision, recall, thresholds = precision_recall_curve(y, p)
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    best = scores.max()
    # thresholds increase; choose the largest among numerically tied optima.
    idx = np.flatnonzero(np.isclose(scores, best, atol=1e-12, rtol=0))[-1]
    return dict(threshold=float(thresholds[idx]), validation_f1=float(scores[idx]),
                rule='Maximize validation F1; largest threshold among ties; predict p >= threshold.')


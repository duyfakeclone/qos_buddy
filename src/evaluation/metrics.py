"""Comprehensive evaluation metrics for QoS Buddy ML tasks."""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_binary_anomaly_detection(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics for binary anomaly detection.

    Args:
        y_true: Binary ground-truth array (1 for anomaly, 0 for normal).
        y_scores: Continuous anomaly scores or predicted probabilities.
        threshold: Classification decision threshold. If None, optimal F1 threshold
                   is determined using precision-recall curve.

    Returns:
        Dictionary containing:
            - precision, recall, f1, pr_auc, roc_auc
            - threshold_used
            - confusion_matrix (dict with tp, fp, tn, fn)
            - specificity
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    # 1. Curve AUCs
    try:
        pr_auc = float(average_precision_score(y_true, y_scores))
    except Exception:
        pr_auc = 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        roc_auc = 0.0

    # 2. Optimal threshold finding if threshold is not supplied
    if threshold is None:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
        # Calculate F1 for all thresholds
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
        best_idx = int(np.argmax(f1_scores))
        if best_idx < len(thresholds):
            threshold = float(thresholds[best_idx])
        else:
            threshold = 0.5

    # 3. Binary predictions at threshold
    y_pred = (y_scores >= threshold).astype(int)

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": threshold,
        "specificity": specificity,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "sample_count": len(y_true),
        "anomaly_count": int(np.sum(y_true)),
    }


def evaluate_multiclass_classification(
    y_true: Union[List[str], np.ndarray],
    y_pred: Union[List[str], np.ndarray],
    class_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate evaluation metrics for multi-class fault / root-cause classification.

    Args:
        y_true: True class names or integer labels.
        y_pred: Predicted class names or integer labels.
        class_labels: Explicit ordered list of classes.

    Returns:
        Dictionary containing macro-f1, weighted-f1, per-class metrics, and confusion matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if class_labels is None:
        class_labels = sorted(list(set(y_true) | set(y_pred)))

    macro_f1 = float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=class_labels, average="weighted", zero_division=0))

    prec_per_class = precision_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)

    per_class_dict = {}
    for i, label in enumerate(class_labels):
        support = int(np.sum(y_true == label))
        per_class_dict[str(label)] = {
            "precision": float(prec_per_class[i]),
            "recall": float(rec_per_class[i]),
            "f1": float(f1_per_class[i]),
            "support": support,
        }

    cm = confusion_matrix(y_true, y_pred, labels=class_labels)

    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class_dict,
        "class_labels": [str(c) for c in class_labels],
        "confusion_matrix": cm.tolist(),
        "total_samples": len(y_true),
    }

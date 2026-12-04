"""Metrics and plots shared by training / zero-day experiments."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from .data import CLASSES


def binary_metrics(y_true_attack: np.ndarray, y_pred_attack: np.ndarray, score=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true_attack, y_pred_attack, labels=[0, 1]).ravel()
    m = {
        "accuracy": accuracy_score(y_true_attack, y_pred_attack),
        "precision": precision_score(y_true_attack, y_pred_attack, zero_division=0),
        "recall_detection_rate": recall_score(y_true_attack, y_pred_attack, zero_division=0),
        "f1": f1_score(y_true_attack, y_pred_attack, zero_division=0),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if score is not None:
        m["roc_auc"] = roc_auc_score(y_true_attack, score)
    return m


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "per_class": classification_report(y_true, y_pred, target_names=CLASSES,
                                           output_dict=True, zero_division=0),
    }


def plot_confusion(y_true, y_pred, path, title, extra_pred_cols=()):
    """Row-normalised confusion matrix. ``extra_pred_cols`` adds prediction-only columns
    (e.g. ``unknown_anomaly`` for the hybrid detector, encoded as index 5, 6, ...)."""
    cols = list(CLASSES) + list(extra_pred_cols)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(cols)))[: len(CLASSES)]
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(6.6, 5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=20); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_roc(curves: dict, path, title):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_importance(names, values, path, top=15):
    idx = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(np.array(names)[idx], np.array(values)[idx], color="#2b6cb0")
    ax.set_title(f"Top {top} features (mean |SHAP|, raw features)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_zero_day(rows: list[dict], path):
    fams = [r["held_out_family"] for r in rows]
    x = np.arange(len(fams)); w = 0.27
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - w, [r["supervised_recall"] for r in rows], w, label="Supervised only")
    ax.bar(x, [r["anomaly_recall"] for r in rows], w, label="Autoencoder only")
    ax.bar(x + w, [r["hybrid_recall"] for r in rows], w, label="Hybrid")
    ax.set_xticks(x, fams); ax.set_ylim(0, 1.05); ax.set_ylabel("Detection rate on UNSEEN family")
    ax.set_title("Zero-day simulation: family never seen in training"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

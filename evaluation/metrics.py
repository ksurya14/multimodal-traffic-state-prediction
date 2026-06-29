"""
evaluation/metrics.py
=====================
All evaluation metrics for the traffic prediction pipeline:
  - Macro-F1 (primary), per-class precision/recall/F1
  - Per-weather and per-scene breakdowns
  - Confusion matrix
  - Density map MSE/MAE
  - Modality dropout ΔF1
  - Detection mAP (lightweight)
"""

from collections import defaultdict
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)

LABEL_NAMES = ["Free", "Moderate", "Congested"]
WEATHER_LABELS = ["sunny", "cloudy", "rainy"]
SCENE_LABELS   = ["highway", "intersection", "urban"]


# ── Classification ────────────────────────────────────────────────────────────

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    accuracy  = float(accuracy_score(y_true, y_pred))
    cm        = confusion_matrix(y_true, y_pred, labels=[0,1,2]).tolist()

    per_class = {}
    for i, name in enumerate(LABEL_NAMES):
        mask = y_true == i
        per_class[name] = {
            "precision": float(precision_score(y_true==i, y_pred==i, zero_division=0)),
            "recall":    float(recall_score   (y_true==i, y_pred==i, zero_division=0)),
            "f1":        float(f1_score       (y_true==i, y_pred==i, zero_division=0)),
            "support":   int(mask.sum()),
        }

    report = classification_report(
        y_true, y_pred, labels=[0,1,2], target_names=LABEL_NAMES,
        output_dict=True, zero_division=0)
    return {"macro_f1": macro_f1, "accuracy": accuracy,
            "per_class": per_class, "confusion_matrix": cm, "report": report}


def per_weather_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        weathers: list) -> dict:
    wa = np.array(weathers)
    out = {}
    for w in WEATHER_LABELS:
        mask = wa == w
        if mask.sum() == 0:
            out[w] = {"macro_f1": None, "n": 0}; continue
        out[w] = {**classification_metrics(y_true[mask], y_pred[mask]),
                  "n": int(mask.sum())}
    return out


def per_scene_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      scenes: list) -> dict:
    sa = np.array(scenes)
    out = {}
    for s in SCENE_LABELS:
        mask = sa == s
        if mask.sum() == 0:
            out[s] = {"macro_f1": None, "n": 0}; continue
        out[s] = {**classification_metrics(y_true[mask], y_pred[mask]),
                  "n": int(mask.sum())}
    return out


# ── Modality dropout ΔF1 ─────────────────────────────────────────────────────

def modality_delta_f1(full_f1: float, ablated: dict) -> dict:
    """ΔF1_m = F1_full − F1_{F\{m}}"""
    return {k: round(full_f1 - v, 6) for k, v in ablated.items()}


# ── Density map ───────────────────────────────────────────────────────────────

def density_map_metrics(preds: list, gts: list,
                        weathers: Optional[list] = None) -> dict:
    mse = [float(np.mean((p-g)**2)) for p,g in zip(preds,gts)]
    mae = [float(np.mean(np.abs(p-g))) for p,g in zip(preds,gts)]
    out = {"mse": float(np.mean(mse)), "mae": float(np.mean(mae)), "n": len(mse)}
    if weathers:
        wa = np.array(weathers)
        pw = {}
        for w in WEATHER_LABELS:
            m = wa == w
            if m.sum() == 0: continue
            pw[w] = {"mse": float(np.mean(np.array(mse)[m])),
                     "mae": float(np.mean(np.array(mae)[m]))}
        out["per_weather"] = pw
    return out


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_results(results: dict, title: str = ""):
    print(f"\n{'='*62}")
    if title: print(f"  {title}")
    print(f"{'='*62}")
    print(f"  Macro-F1 : {results['macro_f1']:.4f}")
    print(f"  Accuracy : {results['accuracy']:.4f}")
    print(f"\n  {'Class':<12} {'Prec':>8} {'Rec':>8} {'F1':>8} {'N':>8}")
    print(f"  {'-'*44}")
    for cls, m in results["per_class"].items():
        print(f"  {cls:<12} {m['precision']:>8.4f} {m['recall']:>8.4f}"
              f" {m['f1']:>8.4f} {m['support']:>8d}")
    if "per_weather" in results:
        print(f"\n  Per-weather Macro-F1:")
        for w, m in results["per_weather"].items():
            f1 = m.get("macro_f1"); n = m.get("n", 0)
            tag = f"{f1:.4f}" if f1 is not None else "  N/A "
            print(f"    {w:<10} {tag}   (n={n})")
    print(f"{'='*62}\n")
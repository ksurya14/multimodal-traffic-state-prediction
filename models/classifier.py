"""
models/classifier.py
====================
B1 – RuleBasedClassifier   (no training)
B2/B3/B4 – TrafficRFClassifier  (sklearn RF on MLP-fused features)
"""

import pickle
from pathlib import Path
from typing import Union

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LABEL2IDX = {"Free": 0, "Moderate": 1, "Congested": 2}
IDX2LABEL  = {v: k for k, v in LABEL2IDX.items()}


# ── B1: Rule-based ────────────────────────────────────────────────────────────

class RuleBasedClassifier:
    """
    Congestion state from vehicle count + density statistics.
    Thresholds are weather-conditioned (per proposal Section 7).
    """
    THRESHOLDS = {
        # (free_max, mod_max)  – adjusted for visibility degradation
        "sunny":  (6, 15),
        "cloudy": (6, 14),
        "rainy":  (4, 10),
        "night":  (4, 10),
    }

    def predict(self, features: np.ndarray, weathers: list) -> np.ndarray:
        """
        features : [N, 7] density feature vectors
        weathers : list of str
        returns  : [N] int predictions
        """
        preds = []
        for feat, weather in zip(features, weathers):
            vehicle_count = feat[5] * 50          # denormalise feat_vc
            peak_density  = feat[0]
            free_max, mod_max = self.THRESHOLDS.get(weather, (6, 15))

            if vehicle_count <= free_max and peak_density < 0.3:
                preds.append(0)   # Free
            elif vehicle_count <= mod_max:
                preds.append(1)   # Moderate
            else:
                preds.append(2)   # Congested
        return np.array(preds, dtype=np.int64)

    def predict_single(self, feat: np.ndarray, weather: str) -> str:
        return IDX2LABEL[self.predict(feat[None], [weather])[0]]


# ── B2/B3: Random Forest ──────────────────────────────────────────────────────

class TrafficRFClassifier:
    """Random Forest on MLP-fused features (output of FusionMLP)."""

    def __init__(self, n_estimators=300, max_depth=12,
                 min_samples_split=4, min_samples_leaf=2,
                 class_weight="balanced", random_state=42, n_jobs=-1):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                class_weight=class_weight, oob_score=True,
                random_state=random_state, n_jobs=n_jobs)),
        ])
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.pipeline.fit(X, y)
        self.is_fitted = True
        oob = self.pipeline["rf"].oob_score_
        print(f"    RF trained — OOB accuracy: {oob:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted
        return self.pipeline.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        return {
            "macro_f1":    float(f1_score(y, preds, average="macro", zero_division=0)),
            "predictions": preds,
            "ground_truth": y,
            "report":      classification_report(
                               y, preds,
                               target_names=["Free","Moderate","Congested"],
                               output_dict=True, zero_division=0),
        }

    def feature_importances(self) -> np.ndarray:
        return self.pipeline["rf"].feature_importances_

    def save(self, path: Union[str, Path]):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f: pickle.dump(self, f)
        print(f"    RF saved → {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TrafficRFClassifier":
        with open(path, "rb") as f: return pickle.load(f)


# ── Feature collection helper ─────────────────────────────────────────────────

def collect_rf_features(model, loader, device="cpu"):
    """
    Run neural model on every batch, collect fused features + labels.
    Returns X [N, 32], y [N], weathers [N], scenes [N].
    """
    model.eval()
    Xs, ys, ws, ss = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            density = batch["density_features"].to(device)
            weather = batch["weather_input"].to(device)
            out = model(density, weather)
            Xs.append(out["fused"].cpu().numpy())
            ys.append(batch["label"].numpy())
            ws.extend([m["weather"]    for m in batch["meta"]])
            ss.extend([m["scene_type"] for m in batch["meta"]])
    return (np.concatenate(Xs), np.concatenate(ys),
            ws, ss)
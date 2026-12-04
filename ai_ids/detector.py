"""Inference-time hybrid detector: XGBoost classifier + autoencoder anomaly score."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .data import CLASSES, DESCRIPTIONS, FEATURES, RESPONSE
from .features import raw_feature_map

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ai_ids.joblib"
SEVERITY = {"u2r": "critical", "r2l": "high", "dos": "high", "probe": "medium",
            "unknown_anomaly": "medium", "normal": "none"}


@dataclass
class AIIDS:
    preprocessor: object
    classifier: xgb.XGBClassifier
    autoencoder: object
    thresholds: dict = field(default_factory=lambda: {"attack_prob": 0.5, "anomaly": np.inf})
    feature_names: list = field(default_factory=list)

    # ---------------------------------------------------------------- scoring
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing NSL-KDD columns: {missing[:5]}...")
        return self.preprocessor.transform(df[FEATURES])

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Autoencoder reconstruction error (trained on normal traffic only)."""
        return ((self.autoencoder.predict(X) - X) ** 2).mean(axis=1)

    def predict(self, df: pd.DataFrame, hybrid: bool = True) -> pd.DataFrame:
        X = self.transform(df)
        proba = self.classifier.predict_proba(X)
        attack_prob = 1.0 - proba[:, 0]
        anomaly = self.anomaly_score(X)

        cls_flag = attack_prob >= self.thresholds["attack_prob"]
        an_flag = (anomaly >= self.thresholds["anomaly"]) if hybrid else np.zeros(len(df), bool)

        label = np.full(len(df), "normal", dtype=object)
        top_attack = np.array(CLASSES)[1:][proba[:, 1:].argmax(axis=1)]
        label[cls_flag] = top_attack[cls_flag]
        only_anomaly = ~cls_flag & an_flag
        label[only_anomaly] = "unknown_anomaly"

        out = pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES], index=df.index)
        out.insert(0, "label", label)
        out.insert(1, "attack_prob", attack_prob)
        out.insert(2, "anomaly_score", anomaly)
        out["alert"] = out["label"] != "normal"
        out["source"] = np.select([cls_flag, only_anomaly], ["classifier", "anomaly"], "")
        out["severity"] = out["label"].map(SEVERITY)
        return out

    # ------------------------------------------------------------ explanation
    def explain(self, row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
        """Per-feature contribution (XGBoost TreeSHAP) towards the predicted attack class.

        One-hot columns are summed back to their raw feature (e.g. ``service``).
        """
        X = self.transform(row.iloc[[0]])
        proba = self.classifier.predict_proba(X)[0]
        cls = int(proba[1:].argmax() + 1) if proba[0] < 0.5 else 0
        contribs = self.classifier.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        contrib = contribs[0, cls, :-1]  # drop bias term
        raw = raw_feature_map(self.feature_names)
        agg = pd.Series(contrib).groupby(raw).sum()
        raw_vals = row.iloc[0]
        res = pd.DataFrame({"feature": agg.index, "contribution": agg.values,
                            "value": [raw_vals[f] for f in agg.index]})
        res["abs"] = res["contribution"].abs()
        res = res.sort_values("abs", ascending=False).head(top).drop(columns="abs")
        res.attrs["class"] = CLASSES[cls]
        return res.reset_index(drop=True)

    @staticmethod
    def describe(label: str) -> tuple[str, str]:
        return DESCRIPTIONS.get(label, ""), RESPONSE.get(label, "No action needed.")

    # -------------------------------------------------------------------- io
    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "AIIDS":
        return joblib.load(path)

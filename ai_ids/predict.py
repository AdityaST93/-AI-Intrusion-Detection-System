"""CLI:  python -m ai_ids.predict --input traffic.csv --output alerts.csv"""
from __future__ import annotations

import argparse

import pandas as pd

from .data import ATTACK_MAP, COLUMNS, FEATURES
from .detector import AIIDS


def read_traffic(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "duration" in df.columns:  # has header
        return df
    raw = pd.read_csv(path, header=None)  # NSL-KDD style, no header
    return raw.set_axis(COLUMNS[: raw.shape[1]], axis=1)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Keep ground truth (if the file has it) as ``true_label``/``family`` so it never
    collides with the prediction column ``label``."""
    df = df.copy()
    if "label" in df.columns:
        df = df.rename(columns={"label": "true_label"})
        if "family" not in df.columns:
            df["family"] = df["true_label"].map(ATTACK_MAP)
    return df


def main():
    ap = argparse.ArgumentParser(description="Score NSL-KDD formatted connections")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="alerts.csv")
    ap.add_argument("--no-hybrid", action="store_true", help="disable anomaly detector")
    a = ap.parse_args()
    df = prepare(read_traffic(a.input))
    res = AIIDS.load().predict(df[FEATURES], hybrid=not a.no_hybrid)
    out = pd.concat([df.reset_index(drop=True), res.reset_index(drop=True)], axis=1)
    out.to_csv(a.output, index=False)
    print(f"{len(out)} connections scored, {int(res['alert'].sum())} alerts -> {a.output}")
    print(res["label"].value_counts().to_string())


if __name__ == "__main__":
    main()

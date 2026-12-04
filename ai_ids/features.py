"""Preprocessing pipeline (one-hot + log scaling), with names mapped back to raw features."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES

DROP = ["num_outbound_cmds"]  # constant zero in NSL-KDD
HEAVY_TAIL = ["duration", "src_bytes", "dst_bytes", "hot", "num_compromised", "num_root",
              "count", "srv_count", "dst_host_count", "dst_host_srv_count"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL + HEAVY_TAIL + DROP]


def build_preprocessor() -> ColumnTransformer:
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())])
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
         ("log", log_scale, HEAVY_TAIL),
         ("num", StandardScaler(), NUMERIC)],
        verbose_feature_names_out=True,
    )


def raw_feature_map(feature_names: list[str]) -> list[str]:
    """Map transformed column names (e.g. ``cat__service_http``) to the raw feature name."""
    out = []
    for n in feature_names:
        body = n.split("__", 1)[1]
        raw = next((c for c in CATEGORICAL if body.startswith(c + "_")), body)
        out.append(raw)
    return out

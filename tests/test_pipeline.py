import numpy as np
import pandas as pd
import pytest

from ai_ids.data import ATTACK_MAP, CLASSES, FEATURES, load_nsl
from ai_ids.detector import AIIDS
from ai_ids.features import build_preprocessor, raw_feature_map

SAMPLE = "samples/sample_traffic.csv"


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(SAMPLE)


@pytest.fixture(scope="module")
def guard():
    return AIIDS.load()


def test_attack_map_covers_four_families():
    assert set(ATTACK_MAP.values()) == set(CLASSES)


def test_sample_loads_and_has_all_features(sample):
    assert all(c in sample.columns for c in FEATURES)


def test_preprocessor_handles_unseen_category(sample):
    pre = build_preprocessor().fit(sample[FEATURES])
    row = sample[FEATURES].iloc[[0]].copy()
    row["service"] = "totally_new_service"
    assert np.isfinite(pre.transform(row)).all()


def test_feature_name_mapping_is_complete(guard):
    raw = raw_feature_map(guard.feature_names)
    assert set(raw) <= set(FEATURES)
    assert "service" in raw and "src_bytes" in raw


def test_predict_schema_and_probabilities(guard, sample):
    out = guard.predict(sample[FEATURES])
    assert len(out) == len(sample)
    assert np.allclose(out[[f"p_{c}" for c in CLASSES]].sum(axis=1), 1, atol=1e-4)
    assert set(out["label"]) <= set(CLASSES) | {"unknown_anomaly"}
    assert (out["alert"] == (out["label"] != "normal")).all()


def test_hybrid_flags_superset_of_supervised(guard, sample):
    a = guard.predict(sample[FEATURES], hybrid=False)["alert"]
    b = guard.predict(sample[FEATURES], hybrid=True)["alert"]
    assert (b | ~a).all()  # every supervised alert is still an alert


def test_detector_beats_chance_on_sample(guard, sample):
    out = guard.predict(sample[FEATURES])
    truth = sample["family"] != "normal"
    assert (out["alert"] == truth).mean() > 0.70


def test_missing_columns_raise(guard, sample):
    with pytest.raises(ValueError):
        guard.predict(sample[FEATURES].drop(columns=["duration"]))


def test_explain_returns_contributions(guard, sample):
    alert_row = sample[guard.predict(sample[FEATURES])["label"].isin(CLASSES[1:]).values].iloc[[0]]
    exp = guard.explain(alert_row[FEATURES])
    assert {"feature", "contribution", "value"} <= set(exp.columns) and len(exp) > 0


def test_loader_rejects_unknown_labels(tmp_path):
    row = ",".join(["0", "tcp", "http", "SF"] + ["0"] * 37 + ["definitely_new_attack", "1"])
    p = tmp_path / "x.txt"; p.write_text(row)
    with pytest.raises(ValueError):
        load_nsl(p)

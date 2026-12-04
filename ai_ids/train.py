"""Train, evaluate and save AI-IDS.   Run:  python -m ai_ids.train"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.utils.class_weight import compute_sample_weight

from . import evaluate as ev
from .data import CLASSES, load_split
from .detector import AIIDS
from .features import build_preprocessor, raw_feature_map

SEED = 42
REPORTS = Path(__file__).resolve().parent.parent / "reports"
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}


def _weights(y):
    """Square-root of 'balanced' weights: helps rare classes without wrecking precision."""
    return compute_sample_weight("balanced", y) ** 0.5


def make_xgb(n_classes=5, n_estimators=400):
    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=8, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED,
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        early_stopping_rounds=30, eval_metric="mlogloss" if n_classes > 2 else "logloss")


def make_autoencoder():
    return MLPRegressor(hidden_layer_sizes=(64, 24, 64), activation="relu", max_iter=80,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=8,
                        random_state=SEED)


def main():
    REPORTS.mkdir(exist_ok=True)
    t0 = time.time()
    train, test = load_split("train"), load_split("test")
    tr, va = train_test_split(train, test_size=0.15, stratify=train["family"], random_state=SEED)
    pre = build_preprocessor().fit(tr.drop(columns=["label", "family", "difficulty"]))
    feats = lambda d: pre.transform(d.drop(columns=["label", "family", "difficulty"]))
    Xtr, Xva, Xte = feats(tr), feats(va), feats(test)
    ytr, yva, yte = (d["family"].map(CLS_IDX).values for d in (tr, va, test))
    bte = (yte != 0).astype(int)
    names = list(pre.get_feature_names_out())
    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")

    results: dict = {"dataset": {"train_rows": len(tr), "val_rows": len(va), "test_rows": len(test),
                                 "train_class_counts": tr["family"].value_counts().to_dict(),
                                 "test_class_counts": test["family"].value_counts().to_dict(),
                                 "novel_attack_types_in_test": int(len(set(test["label"]) - set(train["label"])))},
                     "models": {}}

    # ------------------------------------------------ 1. supervised models
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED,
                                               class_weight="balanced_subsample"),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=100,
                             random_state=SEED),
        "XGBoost": make_xgb(),
    }
    curves, probas = {}, {}
    for name, m in models.items():
        t = time.time()
        if name == "XGBoost":
            m.fit(Xtr, ytr, sample_weight=_weights(ytr), eval_set=[(Xva, yva)], verbose=False)
        elif name == "MLP":
            m.fit(Xtr, ytr)
        else:
            m.fit(Xtr, ytr)
        p = m.predict_proba(Xte); probas[name] = p
        pred = p.argmax(1); score = 1 - p[:, 0]
        results["models"][name] = {
            "train_seconds": round(time.time() - t, 1),
            "multiclass_test": {k: v for k, v in ev.multiclass_metrics(yte, pred).items()},
            "binary_test": ev.binary_metrics(bte, (pred != 0).astype(int), score),
            "multiclass_validation": ev.multiclass_metrics(yva, m.predict(Xva)),
        }
        curves[name] = (bte, score)
        mt = results["models"][name]
        print(f"{name:13s} test acc {mt['multiclass_test']['accuracy']:.4f} macroF1 "
              f"{mt['multiclass_test']['macro_f1']:.4f} | binary F1 {mt['binary_test']['f1']:.4f} "
              f"| val acc {mt['multiclass_validation']['accuracy']:.4f}")

    clf = models["XGBoost"]  # final supervised component

    # ------------------------------------------------ 2. autoencoder on NORMAL only
    ae = make_autoencoder().fit(Xtr[ytr == 0], Xtr[ytr == 0])
    err = lambda X: ((ae.predict(X) - X) ** 2).mean(1)
    thr_an = float(np.quantile(err(Xva[yva == 0]), 0.99))  # ~1% FPR on validation normals
    guard = AIIDS(pre, clf, ae, {"attack_prob": 0.5, "anomaly": thr_an}, names)
    ae_score = err(Xte)
    curves["Autoencoder (normal-only)"] = (bte, ae_score)

    # ------------------------------------------------ 3. hybrid on test
    test_in = test.drop(columns=["label", "family", "difficulty"])
    t = time.time(); out_h = guard.predict(test_in, hybrid=True); lat = time.time() - t
    out_s = guard.predict(test_in, hybrid=False)
    pred_h = out_h["label"].map({**CLS_IDX, "unknown_anomaly": len(CLASSES)}).values
    results["hybrid"] = {
        "anomaly_threshold": thr_an,
        "supervised_only_binary": ev.binary_metrics(bte, out_s["alert"].astype(int).values, out_s["attack_prob"]),
        "hybrid_binary": ev.binary_metrics(bte, out_h["alert"].astype(int).values),
        "anomaly_only_binary": ev.binary_metrics(bte, (ae_score >= thr_an).astype(int), ae_score),
        "alerts_from_anomaly_detector_only": int((out_h["source"] == "anomaly").sum()),
        "inference_rows_per_second": int(len(test) / lat),
    }
    for k in ("supervised_only_binary", "hybrid_binary", "anomaly_only_binary"):
        b = results["hybrid"][k]
        print(f"{k:24s} DR {b['recall_detection_rate']:.4f} FAR {b['false_alarm_rate']:.4f} F1 {b['f1']:.4f}")

    # ------------------------------------------------ 4. zero-day simulation
    zd = []
    for fam in CLASSES[1:]:
        keep = (tr["family"] != fam).values
        Xk, yk = Xtr[keep], (ytr[keep] != 0).astype(int)
        m = make_xgb(2, 200).fit(Xk, yk, sample_weight=_weights(yk),
                                 eval_set=[(Xva[yva != CLS_IDX[fam]], (yva[yva != CLS_IDX[fam]] != 0).astype(int))],
                                 verbose=False)
        sel = (test["family"] == fam).values; nor = (yte == 0)
        def rates(mask):
            X = Xte[mask]; s = m.predict_proba(X)[:, 1] >= 0.5; a = err(X) >= thr_an
            return s, a, s | a
        s, a, h = rates(sel); sn, an_, hn = rates(nor)
        zd.append({"held_out_family": fam, "n_test_attacks": int(sel.sum()),
                   "supervised_recall": float(s.mean()), "anomaly_recall": float(a.mean()),
                   "hybrid_recall": float(h.mean()), "supervised_far": float(sn.mean()),
                   "hybrid_far": float(hn.mean())})
        print(f"zero-day {fam:6s} n={sel.sum():5d} sup {s.mean():.3f}  ae {a.mean():.3f}  hybrid {h.mean():.3f}")
    results["zero_day"] = zd

    # ------------------------------------------------ 5. plots + importance
    ev.plot_confusion(yte, probas["XGBoost"].argmax(1), REPORTS / "confusion_xgboost.png",
                      "XGBoost on KDDTest+ (5-class)")
    ev.plot_confusion(yte, pred_h, REPORTS / "confusion_hybrid.png", "Hybrid on KDDTest+",
                      extra_pred_cols=("unknown_anomaly",))
    ev.plot_roc(curves, REPORTS / "roc_binary.png", "Attack vs normal (KDDTest+)")
    ev.plot_zero_day(zd, REPORTS / "zero_day.png")
    idx = np.random.RandomState(SEED).choice(len(Xte), 3000, replace=False)
    contribs = clf.get_booster().predict(xgb.DMatrix(Xte[idx]), pred_contribs=True)[:, :, :-1]
    imp = pd.Series(np.abs(contribs).mean(axis=(0, 1))).groupby(raw_feature_map(names)).sum()
    ev.plot_importance(imp.index.tolist(), imp.values, REPORTS / "feature_importance.png")
    results["top_features"] = imp.sort_values(ascending=False).head(10).round(4).to_dict()

    # ------------------------------------------------ 6. save
    guard.save()
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    sample = test.sample(1500, random_state=SEED)
    sample.to_csv(REPORTS.parent / "samples" / "sample_traffic.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s -> models/ai_ids.joblib, reports/metrics.json")


if __name__ == "__main__":
    main()

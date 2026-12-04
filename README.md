# 🛡️ AI Intrusion Detection System (AI-IDS)

A network intrusion detection system that combines a **supervised classifier** (known attacks, 5 classes) with an
**unsupervised autoencoder** trained on normal traffic only (possible zero-days), served through a
**SOC-style Streamlit dashboard** with per-alert **explanations** (TreeSHAP) and suggested responses.

Everything is reproducible with one command, tested, and every number below is produced by `python -m ai_ids.train`
(see [`reports/metrics.json`](reports/metrics.json)).

![hybrid confusion matrix](reports/confusion_hybrid.png)

## What makes it different

| | Typical notebook IDS | **AI-IDS** |
|---|---|---|
| Structure | One or two notebooks | Installable package, CLI, tests, CI, Docker |
| Models | One model | RandomForest, MLP, XGBoost compared on identical splits |
| Unknown attacks | Not addressed | Autoencoder (normal-only) + **zero-day simulation** (leave-one-family-out) |
| Evaluation | Accuracy on one split | In-distribution **and** distribution-shift (KDDTest+), per-class, false-alarm rate, ROC |
| Explainability | None | TreeSHAP per alert, aggregated to raw features |
| Usage | Manual feature entry form | Upload CSV, live replay stream, alert queue, severity, response playbook |
| Honesty | "High" / "98%" claims | Reports weak spots (see Limitations) |

## Architecture

```mermaid
flowchart LR
    A[NSL-KDD connection records] --> B[Preprocess: one-hot + log1p + scale]
    B --> C[XGBoost 5-class classifier]
    B --> D[Autoencoder trained on NORMAL only]
    C -->|attack prob >= t| E{Alert?}
    D -->|reconstruction error >= p99 of normal| E
    E -->|classifier fired| F[dos / probe / r2l / u2r]
    E -->|only anomaly fired| G[unknown_anomaly - possible zero-day]
    F --> H[Severity + TreeSHAP explanation + response playbook]
    G --> H
```

The anomaly threshold is calibrated on **validation normal traffic** (99th percentile of reconstruction error), not tuned
on the test set. Sliders in the dashboard let an analyst trade detection rate against false alarms interactively.

## Results (NSL-KDD, `KDDTest+`, 22,544 connections)

`KDDTest+` is deliberately hard: **17 of its attack types never appear in training**. That is why test scores are far
below validation scores (99.9%), and why a plain "99% accuracy" headline would be misleading.

**Supervised models**

| Model | Val acc | Test acc (5-class) | Test macro-F1 | Binary F1 | Detection rate | False-alarm rate |
|---|---|---|---|---|---|---|
| RandomForest | 99.87% | 73.7% | 0.476 | 0.721 | 57.5% | 2.6% |
| MLP | 99.79% | 78.5% | 0.622 | 0.791 | 66.9% | 2.8% |
| **XGBoost** (used) | 99.96% | 77.9% | 0.561 | 0.783 | 65.7% | 2.9% |

XGBoost is the production model because it is the fastest to score (~59k connections/s on one CPU core) and supports exact
TreeSHAP explanations; the MLP is marginally better on test accuracy.

**Hybrid (attack vs normal)**

| Detector | Precision | Detection rate | False-alarm rate | F1 | Accuracy |
|---|---|---|---|---|---|
| Supervised only | 96.8% | 65.7% | 2.9% | 0.783 | 79.2% |
| Autoencoder only | 92.5% | 7.0% | 0.8% | 0.130 | 46.7% |
| **Hybrid** | 96.6% | **69.8%** | 3.2% | **0.810** | **81.4%** |

**Zero-day simulation** — train with one attack family removed, then measure detection of that unseen family on `KDDTest+`:

| Unseen family | Supervised only | Hybrid |
|---|---|---|
| DoS | 61.4% | 61.5% |
| Probe | 50.2% | 50.3% |
| R2L | 0.2% | **17.3%** |
| U2R | 6.0% | **67.2%** |

![zero-day](reports/zero_day.png)

More plots: [`confusion_xgboost.png`](reports/confusion_xgboost.png), [`roc_binary.png`](reports/roc_binary.png),
[`feature_importance.png`](reports/feature_importance.png).

## Limitations (read before citing numbers)

- **R2L is poorly detected on KDDTest+ (6% recall for the classifier).** Many test-only R2L attacks (e.g. SNMP-based,
  `httptunnel`) look almost identical to normal connections in these 41 features. The anomaly detector recovers some
  (17% of R2L), but this remains the weakest class.
- **The autoencoder alone is a weak detector** (7% detection at ~0.8% false alarms). Its value is complementary: it
  catches things the classifier is confident are normal.
- **The hybrid costs ~0.4 pt of extra false alarms** for +4 pt detection. Tune with the dashboard sliders for your risk appetite.
- **NSL-KDD is old (1999-era traffic).** It is a benchmark, not a model of today's networks. Next step would be
  CIC-IDS2017 / UNSW-NB15.
- **No raw-packet sniffing.** NSL-KDD features (e.g. `num_failed_logins`, `dst_host_*` windows) are computed by a flow/host
  processor, not available from a bare packet capture. The "Live replay" tab therefore *replays* connection records as a
  stream. Real live capture needs a flow-feature dataset and extractor (CICFlowMeter) — see Roadmap.
- Model files are Python pickles tied to library versions; run `make train` to regenerate. Never load a `.joblib` from an untrusted source.

## Quick start

```bash
git clone <your-repo-url> && cd ai-intrusion-detection-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make data        # downloads NSL-KDD (public benchmark, ~22 MB)
make train       # ~90 s on CPU: trains, evaluates, writes models/ + reports/
make test        # 12 tests incl. dashboard smoke tests
make dashboard   # http://localhost:8501
```

A trained model and a 1,500-row sample are already included, so `make dashboard` works immediately after `pip install`
(if loading fails due to a library-version mismatch, run `make train`).

**Score a file from the command line**

```bash
python -m ai_ids.predict --input samples/sample_traffic.csv --output alerts.csv
```

Input: NSL-KDD formatted rows (41 feature columns; headerless `.txt`/`.csv` or with a header). Output: your columns plus
`label`, `attack_prob`, `anomaly_score`, class probabilities, `alert`, `source`, `severity`.

**Use as a library**

```python
from ai_ids.detector import AIIDS
guard = AIIDS.load()
res = guard.predict(df)                 # DataFrame -> labels, probabilities, severity
why = guard.explain(df.iloc[[0]])       # top feature contributions (TreeSHAP)
```

**Docker**

```bash
docker build -t ai-intrusion-detection-system . && docker run -p 8501:8501 ai-intrusion-detection-system
```

## Dashboard

- **Analyze traffic** — KPIs, detections by class, probability histogram, severity-sorted alert queue, CSV export
- **Live replay** — streams connections tick by tick and plots alert rate
- **Explain an alert** — class probabilities, TreeSHAP "why", plain-English description and recommended response
- **Model report** — all metrics and plots above
- Sidebar: hybrid on/off, classifier threshold, anomaly sensitivity, upload your own CSV

## Project layout

```
ai_ids/
  data.py        loading, attack→family mapping, download
  features.py    preprocessing pipeline
  train.py       training, evaluation, zero-day experiment, artefacts
  detector.py    AIIDS class: predict / explain / save / load
  evaluate.py    metrics and plots
  predict.py     CLI
app/dashboard.py Streamlit app
tests/           pytest (pipeline + dashboard smoke tests)
models/          trained bundle      reports/   metrics.json + figures
```

## Roadmap

- [ ] CIC-IDS2017 / UNSW-NB15 support and cross-dataset evaluation
- [ ] Real live capture: Scapy/CICFlowMeter → flow features → same `AIIDS` API
- [ ] Better anomaly model (LSTM/VAE) and class-imbalance tricks (focal loss) for R2L/U2R
- [ ] Adversarial-robustness evaluation (evasion attacks on the classifier)
- [ ] MLflow experiment tracking

## Data & license

Dataset: NSL-KDD — M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani, *A Detailed Analysis of the KDD CUP 99 Data Set*, IEEE CISDA 2009.
Code: MIT (see `LICENSE`).

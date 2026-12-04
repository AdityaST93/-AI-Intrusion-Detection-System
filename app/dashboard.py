"""Streamlit SOC dashboard.   Run:  streamlit run app/dashboard.py"""
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ai_ids.data import FEATURES  # noqa: E402
from ai_ids.detector import AIIDS  # noqa: E402
from ai_ids.predict import prepare, read_traffic  # noqa: E402

st.set_page_config(page_title="AI Intrusion Detection System", page_icon="🛡️", layout="wide")
COLORS = {"normal": "#38a169", "dos": "#e53e3e", "probe": "#dd6b20", "r2l": "#805ad5",
          "u2r": "#b83280", "unknown_anomaly": "#3182ce"}
SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "none": 3}


@st.cache_resource
def load_guard() -> AIIDS:
    return AIIDS.load()


@st.cache_data
def load_metrics() -> dict:
    return json.loads((ROOT / "reports" / "metrics.json").read_text())


def score(df: pd.DataFrame, guard: AIIDS, hybrid: bool) -> pd.DataFrame:
    df = prepare(df)
    res = guard.predict(df[FEATURES], hybrid=hybrid)
    return pd.concat([df.reset_index(drop=True), res.reset_index(drop=True)], axis=1)


guard = load_guard()
metrics = load_metrics()

# ----------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ AI-IDS")
st.sidebar.caption("Hybrid network intrusion detection: XGBoost + autoencoder")
hybrid = st.sidebar.toggle("Hybrid mode (zero-day anomaly detector)", value=True)
tuned = copy.deepcopy(guard)
tuned.thresholds["attack_prob"] = st.sidebar.slider(
    "Classifier alert threshold", 0.05, 0.95, float(guard.thresholds["attack_prob"]), 0.05,
    help="Lower = catch more attacks, more false alarms")
mult = st.sidebar.slider("Anomaly sensitivity (× calibrated threshold)", 0.25, 3.0, 1.0, 0.05,
                         help="Lower = more sensitive")
tuned.thresholds["anomaly"] = guard.thresholds["anomaly"] * mult
st.sidebar.divider()
src = st.sidebar.radio("Traffic source", ["Bundled sample (1,500 test connections)", "Upload CSV"])
if src == "Upload CSV":
    up = st.sidebar.file_uploader("NSL-KDD formatted CSV (with or without header)", type=["csv", "txt"])
    raw = read_traffic(up) if up else None
else:
    raw = pd.read_csv(ROOT / "samples" / "sample_traffic.csv")

st.title("AI Intrusion Detection System — SOC Dashboard")
tab_an, tab_live, tab_exp, tab_rep = st.tabs(
    ["📊 Analyze traffic", "📡 Live replay", "🔍 Explain an alert", "🧪 Model report"])

if raw is None:
    st.info("Upload a CSV in the sidebar to begin.")
    scored = None
else:
    scored = score(raw, tuned, hybrid)

# ------------------------------------------------------------ analyze tab
with tab_an:
    if scored is not None:
        n, alerts = len(scored), scored[scored["alert"]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Connections", f"{n:,}")
        c2.metric("Alerts", f"{len(alerts):,}", f"{len(alerts) / n:.1%} of traffic", delta_color="off")
        c3.metric("Critical / high", int(alerts["severity"].isin(["critical", "high"]).sum()))
        c4.metric("Zero-day style (anomaly-only)", int((scored["source"] == "anomaly").sum()))
        left, right = st.columns([1, 1])
        counts = scored["label"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        left.plotly_chart(px.bar(counts, x="label", y="count", color="label", color_discrete_map=COLORS,
                                 title="Detections by class"), width="stretch")
        right.plotly_chart(px.histogram(scored, x="attack_prob", nbins=40, color="alert",
                                        title="Classifier attack probability"), width="stretch")
        if "family" in scored.columns:
            truth = scored["family"]
            acc = (truth.eq(scored["label"]) | (truth.eq("normal") & scored["label"].eq("normal"))).mean()
            bin_acc = ((truth != "normal") == scored["alert"]).mean()
            st.caption(f"Ground-truth labels found: exact 5-class match {acc:.1%} · attack-vs-normal accuracy {bin_acc:.1%}")
        st.subheader("Alert queue (most severe first)")
        show = alerts.assign(_s=alerts["severity"].map(SEV_ORDER)).sort_values(["_s", "attack_prob"], ascending=[True, False])
        cols = ["label", "severity", "source", "attack_prob", "anomaly_score", "protocol_type", "service", "flag", "src_bytes", "dst_bytes"]
        st.dataframe(show[cols], width="stretch", height=320)
        st.download_button("Download alerts CSV", show.drop(columns="_s").to_csv(index=False), "alerts.csv")

# --------------------------------------------------------------- live tab
with tab_live:
    st.write("Replays the loaded traffic as a stream and shows the alert rate in real time. "
             "(NSL-KDD features are derived by a flow processor, so this simulates the stream rather than sniffing packets.)")
    c1, c2 = st.columns(2)
    batch = c1.slider("Connections per tick", 5, 100, 25)
    delay = c2.slider("Seconds per tick", 0.05, 1.0, 0.2)
    if scored is not None and st.button("▶ Start replay"):
        ph_metrics, ph_chart, ph_table = st.empty(), st.empty(), st.empty()
        history, shown = [], scored.sample(frac=1, random_state=1).reset_index(drop=True)
        total_alerts = 0
        for i in range(0, min(len(shown), 40 * batch), batch):
            chunk = shown.iloc[i:i + batch]
            total_alerts += int(chunk["alert"].sum())
            history.append({"tick": len(history), "alerts": int(chunk["alert"].sum()),
                            "normal": int((~chunk["alert"]).sum())})
            ph_metrics.metric("Alerts so far", total_alerts, f"{i + batch} connections processed", delta_color="off")
            ph_chart.plotly_chart(px.area(pd.DataFrame(history), x="tick", y=["normal", "alerts"],
                                          color_discrete_sequence=["#38a169", "#e53e3e"]), width="stretch")
            ph_table.dataframe(chunk[chunk["alert"]][["label", "severity", "attack_prob", "service", "flag"]], width="stretch")
            time.sleep(delay)

# ------------------------------------------------------------ explain tab
with tab_exp:
    if scored is not None and scored["alert"].any():
        al = scored[scored["alert"]].reset_index()
        pick = st.selectbox("Choose an alert", al.index,
                            format_func=lambda i: f"#{al.loc[i, 'index']} · {al.loc[i, 'label']} · p={al.loc[i, 'attack_prob']:.2f} · {al.loc[i, 'service']}")
        row = al.loc[[pick]]
        label = row["label"].iloc[0]
        desc, action = AIIDS.describe(label)
        st.markdown(f"**{label.upper()}** ({row['severity'].iloc[0]}) — {desc}")
        st.success(f"Suggested response: {action}")
        probs = row[[c for c in row.columns if c.startswith("p_")]].T
        probs.columns = ["probability"]
        probs.index = [i[2:] for i in probs.index]
        a, b = st.columns(2)
        a.plotly_chart(px.bar(probs, y="probability", title="Class probabilities"), width="stretch")
        if row["source"].iloc[0] == "classifier":
            exp = tuned.explain(row[FEATURES])
            exp["label"] = exp["feature"] + " = " + exp["value"].astype(str)
            b.plotly_chart(px.bar(exp.iloc[::-1], x="contribution", y="label", orientation="h",
                                  title=f"Why '{exp.attrs['class']}'? (TreeSHAP)",
                                  color="contribution", color_continuous_scale="RdBu_r"), width="stretch")
        else:
            b.info("Flagged by the anomaly detector only: the classifier considered it normal, but its "
                   f"reconstruction error ({row['anomaly_score'].iloc[0]:.3f}) exceeds the calibrated threshold.")
    else:
        st.info("No alerts to explain with the current settings.")

# ------------------------------------------------------------ report tab
with tab_rep:
    d = metrics["dataset"]
    st.caption(f"NSL-KDD · {d['train_rows']:,} train / {d['val_rows']:,} validation / {d['test_rows']:,} KDDTest+ rows · "
               f"{d['novel_attack_types_in_test']} attack types appear only in the test set")
    rows = []
    for name, m in metrics["models"].items():
        rows.append({"model": name, "val accuracy": m["multiclass_validation"]["accuracy"],
                     "test accuracy": m["multiclass_test"]["accuracy"], "test macro-F1": m["multiclass_test"]["macro_f1"],
                     "binary F1": m["binary_test"]["f1"], "detection rate": m["binary_test"]["recall_detection_rate"],
                     "false alarm rate": m["binary_test"]["false_alarm_rate"]})
    st.dataframe(pd.DataFrame(rows).set_index("model").style.format("{:.3f}"), width="stretch")
    h = metrics["hybrid"]
    st.dataframe(pd.DataFrame({k.replace("_binary", ""): {m: h[k][m] for m in
                 ("recall_detection_rate", "false_alarm_rate", "precision", "f1")}
                 for k in ("supervised_only_binary", "hybrid_binary", "anomaly_only_binary")}).T.style.format("{:.3f}"),
                 width="stretch")
    g = st.columns(2)
    g[0].image(str(ROOT / "reports" / "confusion_hybrid.png"))
    g[1].image(str(ROOT / "reports" / "zero_day.png"))
    g = st.columns(2)
    g[0].image(str(ROOT / "reports" / "roc_binary.png"))
    g[1].image(str(ROOT / "reports" / "feature_importance.png"))

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from main import run_pipeline

st.set_page_config(page_title="Cyberattack Early Warning", layout="wide")
st.title("Cyberattack Early Warning System")
st.caption("Thesis-grade hybrid anomaly + supervised detection for pre-compromise warning")

with st.sidebar:
    st.header("Scenario Configuration")
    n_hosts = st.slider("Number of hosts", 80, 600, 220, 20)
    n_days = st.slider("Number of days", 80, 365, 200, 10)
    attack_rate = st.slider("Campaign prevalence", 0.02, 0.20, 0.08, 0.01)
    random_state = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
    run_button = st.button("Run Cyber Simulation", type="primary")

if run_button:
    with st.spinner("Training hybrid cyberattack early warning model..."):
        result = run_pipeline(
            n_hosts=n_hosts,
            n_days=n_days,
            attack_campaign_rate=attack_rate,
            random_state=int(random_state),
        )

    metrics = result["metrics"]
    fi = result["feature_importance"]
    preds = result["predictions"]

    st.subheader("Detection Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c2.metric("F1", f"{metrics['f1']:.3f}")
    c3.metric("Precision", f"{metrics['precision']:.3f}")
    c4.metric("Top 5% Precision", f"{metrics['top_5_percent_precision']:.3f}")

    st.subheader("Most Important Risk Drivers")
    st.dataframe(fi.head(12), use_container_width=True)

    st.subheader("Highest Risk Hosts (Sample)")
    sample = preds.sort_values("risk_score", ascending=False).head(25)
    st.dataframe(sample, use_container_width=True)

    st.success("Pipeline complete. Artifacts exported to thesis_outputs/.")
else:
    st.info("Configure the scenario and click 'Run Cyber Simulation'.")

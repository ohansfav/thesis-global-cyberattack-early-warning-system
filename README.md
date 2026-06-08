# Cyberattack Early Warning System

A thesis-grade computer science project for detecting enterprise cyberattack campaigns before full compromise.

## Why this problem matters

Ransomware and advanced persistent threats often show weak but detectable signals before catastrophic impact: credential abuse spikes, unusual outbound traffic, suspicious binaries, and beaconing behavior. Most organizations still react too late. This project focuses on **early warning** by combining supervised risk prediction with unsupervised anomaly scoring.

## Core technical idea

The system uses a **hybrid detector**:

1. **Supervised model (Logistic Regression)** for attack-labeled patterns.
2. **Unsupervised model (Isolation Forest)** for novelty and unknown behavior.
3. **Risk fusion** where final risk = weighted combination of both models.
4. **Random Forest explainer** for feature importance and interpretability.

This mirrors real SOC workflows where analysts need both confidence scoring and anomaly surfacing.

## Features modeled

- Failed login bursts
- Privilege escalation events
- New binary execution volume
- Outbound data transfer anomalies
- DNS entropy and beaconing behavior
- Patch lag (security hygiene)
- Rolling temporal windows per host
- Interaction features (e.g., login bursts × alert score)

## Quick start

```bash
pip install -r requirements.txt
python src/main.py
streamlit run streamlit_app.py
```

## Outputs

After running, artifacts are exported to `thesis_outputs/`:

- `evaluation_metrics.json`: ROC-AUC, PR-AUC, F1, precision, recall, top-k precision, average lead time
- `feature_importance.csv`: ranked cybersecurity risk drivers
- `risk_predictions.csv`: per-host/day risk predictions

## Research strength for thesis

- Real-world, high-impact domain (cyber defense)
- Hybrid architecture aligned with practical SOC operations
- Early warning framing (not just post-incident classification)
- Explainability layer for security decision support
- Extendable to graph-based attack path modeling and online learning

## Suggested thesis title

**Hybrid Early Warning for Enterprise Cyberattacks Using Supervised Risk Fusion and Behavioral Anomaly Detection**

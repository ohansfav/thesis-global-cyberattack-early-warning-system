# THESIS IDEA: Cyberattack Early Warning via Hybrid Behavioral Intelligence

## Proposed Title

Hybrid Early Warning for Enterprise Cyberattacks Using Risk Fusion of Supervised Learning and Anomaly Detection

## Problem Statement

Enterprise security systems often detect attacks too late, after data exfiltration, encryption, or operational disruption has already begun. Existing methods are frequently either:

- purely signature/rule based (high precision, poor generalization), or
- purely anomaly based (high recall, many false alarms).

This thesis proposes a hybrid intelligence system that predicts attack campaigns in their early stage by combining supervised attack-pattern recognition with unsupervised behavioral novelty scoring.

## Research Motivation

Cybersecurity is one of the strongest computer science application domains where algorithms directly affect real-world resilience. A practical early warning model can reduce incident response time, financial losses, and recovery complexity.

The novelty lies in framing cybersecurity as a **risk fusion and lead-time optimization** problem, not just a binary classification problem.

## Core Research Questions

1. Can a hybrid model improve early attack detection performance compared to supervised-only baselines?
2. How much lead-time can be gained before full attack manifestation?
3. Which telemetry features are most informative for pre-compromise warning?
4. How should decision thresholds be tuned for SOC workloads (false-positive cost vs missed attack cost)?

## Methodology

### 1. Data Layer

- Simulate realistic enterprise telemetry at host-day resolution:
  - failed logins
  - privilege escalation attempts
  - new binary executions
  - outbound traffic anomalies
  - DNS entropy and beaconing patterns
  - patch lag/security hygiene indicators
- Inject campaign progression stages to represent stealth-to-active attack evolution.

### 2. Feature Engineering

- Interaction features (e.g., login burst × alert confidence).
- Rolling temporal windows per host (3-day trend features).
- Composite indicators for stealth, lateral movement, and credential abuse.

### 3. Modeling Layer

- Supervised attack probability model: Logistic Regression (interpretable baseline).
- Unsupervised novelty detector: Isolation Forest.
- Risk fusion: weighted aggregation to produce final actionable risk score.
- Explainability: Random Forest feature-importance analysis.

### 4. Evaluation

- Primary metrics: ROC-AUC, PR-AUC, F1, precision, recall.
- Operational metrics:
  - top-k precision for analyst triage,
  - average lead-time in days before campaign onset,
  - threshold sensitivity analysis.

## Expected Contributions

1. A reproducible hybrid early warning framework for cyberattack detection.
2. A lead-time based evaluation protocol aligned with practical incident response.
3. Evidence that risk fusion improves robustness under uncertain threat behavior.
4. Explainable feature ranking for SOC policy and alert engineering.

## Computer Science Depth

This work combines multiple CS subfields:

- machine learning (classification, anomaly detection, calibration)
- cybersecurity analytics (telemetry modeling, attack lifecycle)
- data engineering (stream-style feature aggregation)
- human-centered AI (interpretable risk decisions)

## Implementation Plan

1. Build synthetic telemetry generator reflecting campaign progression.
2. Implement feature pipeline with rolling windows and interaction terms.
3. Train supervised and unsupervised models.
4. Implement risk-fusion scoring and threshold calibration.
5. Validate on multiple scenarios and report robustness.
6. Package Streamlit interface for interactive thesis demonstrations.

## Future Extensions

- Graph neural models over host-user-process interaction graphs.
- Online/continual learning for concept drift in attack behavior.
- Counterfactual analysis for security policy interventions.
- Multi-agent reinforcement learning for dynamic defensive response.

## Why this is a strong masters thesis

- Solves a high-value, real-world CS problem.
- Moves beyond simple prediction to actionable early warning.
- Balances rigor (metrics, methodology, reproducibility) with deployability.
- Naturally extensible into publishable research tracks.

"""Cyberattack Early Warning System.

Thesis-grade CS project focused on detecting cyberattack campaigns before full compromise
using streaming behavioral telemetry and hybrid anomaly + supervised learning.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class CyberConfig:
    n_hosts: int = 220
    n_days: int = 200
    attack_campaign_rate: float = 0.08
    random_state: int = 42


class CyberEarlyWarningSystem:
    """Hybrid model for early cyberattack campaign detection."""

    def __init__(self, config: CyberConfig | None = None):
        self.config = config or CyberConfig()
        self.scaler = StandardScaler()
        self._single_class_label: int | None = None
        self.supervised_model = LogisticRegression(max_iter=500, random_state=self.config.random_state)
        self.unsupervised_model = IsolationForest(
            n_estimators=120,
            contamination=0.08,
            random_state=self.config.random_state,
            n_jobs=-1,
        )
        self.explainer_model = RandomForestClassifier(
            n_estimators=140,
            random_state=self.config.random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        self.feature_names: List[str] = []

    def generate_synthetic_telemetry(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.config.random_state)
        rows: List[Dict[str, float]] = []

        for host_id in range(self.config.n_hosts):
            host_risk = rng.beta(2.2, 8.5)
            host_patch_lag = max(0, rng.normal(16, 7))
            start_low = max(5, min(20, self.config.n_days - 12))
            start_high = max(start_low + 1, self.config.n_days - 4)
            campaign_start = rng.integers(start_low, start_high)
            has_campaign = rng.random() < self.config.attack_campaign_rate

            for day in range(self.config.n_days):
                base_failed_login = rng.poisson(3 + 5 * host_risk)
                base_priv_escalation = rng.poisson(1 + 2 * host_risk)
                base_new_binary = rng.poisson(2 + 1.5 * host_risk)
                base_outbound_gb = max(0.1, rng.normal(3.2 + 3 * host_risk, 1.2))
                base_unique_ips = max(1, int(rng.normal(5 + 6 * host_risk, 2.0)))
                base_dns_entropy = np.clip(rng.normal(2.7 + 0.8 * host_risk, 0.35), 1.2, 5.5)
                base_alert_score = np.clip(rng.normal(28 + 18 * host_risk, 10), 0, 100)

                attack_progress = 0.0
                if has_campaign and day >= campaign_start:
                    attack_progress = min(1.0, (day - campaign_start) / 8.0)

                failed_login = base_failed_login + rng.poisson(14 * attack_progress)
                priv_escalation = base_priv_escalation + rng.poisson(7 * attack_progress)
                new_binary_count = base_new_binary + rng.poisson(12 * attack_progress)
                outbound_gb = base_outbound_gb + max(0, rng.normal(10 * attack_progress, 2.5))
                unique_external_ips = base_unique_ips + int(rng.poisson(9 * attack_progress))
                dns_entropy = np.clip(base_dns_entropy + rng.normal(1.7 * attack_progress, 0.25), 1.0, 6.0)
                security_alert_score = np.clip(base_alert_score + rng.normal(35 * attack_progress, 7), 0, 100)

                beaconing_score = np.clip(
                    (unique_external_ips * dns_entropy) / 12.0 + rng.normal(0.3, 0.2),
                    0,
                    10,
                )
                credential_abuse_ratio = np.clip(
                    failed_login / max(1.0, 25.0 - 10 * host_risk),
                    0,
                    5,
                )
                lateral_movement_score = np.clip(
                    (priv_escalation + new_binary_count / 2.5) / 7.0 + rng.normal(0.2, 0.15),
                    0,
                    10,
                )

                # Attack label activates before full compromise to reflect early warning objective.
                early_warning_label = 1 if (attack_progress >= 0.35 and rng.random() > 0.12) else 0

                rows.append(
                    {
                        "host_id": host_id,
                        "day": day,
                        "host_risk": host_risk,
                        "patch_lag_days": host_patch_lag,
                        "failed_login": failed_login,
                        "priv_escalation": priv_escalation,
                        "new_binary_count": new_binary_count,
                        "outbound_gb": outbound_gb,
                        "unique_external_ips": unique_external_ips,
                        "dns_entropy": dns_entropy,
                        "security_alert_score": security_alert_score,
                        "beaconing_score": beaconing_score,
                        "credential_abuse_ratio": credential_abuse_ratio,
                        "lateral_movement_score": lateral_movement_score,
                        "campaign_start_day": float(campaign_start if has_campaign else -1),
                        "is_attack_early": early_warning_label,
                    }
                )

        return pd.DataFrame(rows)

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        frame["login_alert_interaction"] = frame["failed_login"] * (frame["security_alert_score"] / 100.0)
        frame["egress_anomaly"] = frame["outbound_gb"] * frame["unique_external_ips"]
        frame["stealth_index"] = frame["dns_entropy"] * frame["beaconing_score"]
        frame["zero_day_risk_proxy"] = frame["patch_lag_days"] * frame["new_binary_count"]

        frame = frame.sort_values(["host_id", "day"])

        for col in [
            "failed_login",
            "priv_escalation",
            "new_binary_count",
            "outbound_gb",
            "security_alert_score",
            "stealth_index",
        ]:
            frame[f"{col}_roll3"] = frame.groupby("host_id")[col].transform(
                lambda s: s.rolling(window=3, min_periods=1).mean()
            )

        return frame

    def split_train_test(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        max_day = int(df["day"].max())
        cutoff = int(max_day * 0.75)
        train_df = df[df["day"] <= cutoff].copy()
        test_df = df[df["day"] > cutoff].copy()
        return train_df, test_df

    def _select_features(self, df: pd.DataFrame) -> List[str]:
        ignore = {"host_id", "day", "campaign_start_day", "is_attack_early"}
        features = [c for c in df.columns if c not in ignore]
        self.feature_names = features
        return features

    def train(self, train_df: pd.DataFrame) -> None:
        features = self._select_features(train_df)
        x = train_df[features].values
        y = train_df["is_attack_early"].values

        x_scaled = self.scaler.fit_transform(x)
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            self._single_class_label = int(unique_classes[0])
        else:
            self._single_class_label = None
            self.supervised_model.fit(x_scaled, y)
        self.unsupervised_model.fit(x_scaled)
        self.explainer_model.fit(x, y)

    def predict_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.feature_names].values
        x_scaled = self.scaler.transform(x)

        if self._single_class_label is None:
            p_supervised = self.supervised_model.predict_proba(x_scaled)[:, 1]
        else:
            p_supervised = np.full(len(df), float(self._single_class_label), dtype=float)
        anomaly_raw = -self.unsupervised_model.score_samples(x_scaled)
        anomaly_norm = (anomaly_raw - anomaly_raw.min()) / (anomaly_raw.max() - anomaly_raw.min() + 1e-8)

        # Hybrid risk combines supervised confidence and unsupervised novelty.
        risk_score = 0.72 * p_supervised + 0.28 * anomaly_norm
        pred = (risk_score >= 0.5).astype(int)

        out = df[["host_id", "day", "campaign_start_day", "is_attack_early"]].copy()
        out["p_supervised"] = p_supervised
        out["anomaly_score"] = anomaly_norm
        out["risk_score"] = risk_score
        out["pred_attack"] = pred
        return out

    def evaluate(self, pred_df: pd.DataFrame) -> Dict[str, float]:
        y_true = pred_df["is_attack_early"].astype(int).values
        y_pred = pred_df["pred_attack"].astype(int).values
        risk = pred_df["risk_score"].values

        auc = roc_auc_score(y_true, risk) if len(np.unique(y_true)) > 1 else 0.5
        f1 = f1_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)

        pr_prec, pr_recall, _ = precision_recall_curve(y_true, risk)
        pr_auc = float(np.trapezoid(pr_prec, pr_recall))

        top_k = max(1, int(0.05 * len(pred_df)))
        top_k_precision = float(pred_df.nlargest(top_k, "risk_score")["is_attack_early"].mean())

        lead_time_days = self._estimate_detection_lead_time(pred_df)

        return {
            "roc_auc": float(auc),
            "pr_auc": float(pr_auc),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "top_5_percent_precision": top_k_precision,
            "avg_early_detection_lead_days": float(lead_time_days),
        }

    def _estimate_detection_lead_time(self, pred_df: pd.DataFrame) -> float:
        lead_times: List[float] = []
        grouped = pred_df.groupby("host_id")
        for host_id, g in grouped:
            start = float(g["campaign_start_day"].iloc[0])
            if start < 0:
                continue
            positives = g[g["pred_attack"] == 1]
            if positives.empty:
                continue
            first_detection_day = float(positives["day"].min())
            lead_times.append(start - first_detection_day)

        if not lead_times:
            return 0.0
        return float(np.mean(lead_times))

    def feature_importance(self) -> pd.DataFrame:
        importances = self.explainer_model.feature_importances_
        fi = pd.DataFrame({"feature": self.feature_names, "importance": importances})
        fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)
        return fi

    def export_artifacts(
        self,
        metrics: Dict[str, float],
        predictions: pd.DataFrame,
        feature_importance_df: pd.DataFrame,
        out_dir: str | Path,
    ) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        with open(out_path / "evaluation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        feature_importance_df.to_csv(out_path / "feature_importance.csv", index=False)
        predictions.to_csv(out_path / "risk_predictions.csv", index=False)


def run_pipeline(
    n_hosts: int = 220,
    n_days: int = 200,
    attack_campaign_rate: float = 0.08,
    random_state: int = 42,
) -> Dict[str, object]:
    cfg = CyberConfig(
        n_hosts=n_hosts,
        n_days=n_days,
        attack_campaign_rate=attack_campaign_rate,
        random_state=random_state,
    )

    if os.getenv("FAST_TEST") == "1":
        cfg.n_hosts = min(cfg.n_hosts, 70)
        cfg.n_days = min(cfg.n_days, 70)

    system = CyberEarlyWarningSystem(cfg)
    raw_df = system.generate_synthetic_telemetry()
    feature_df = system.engineer_features(raw_df)
    train_df, test_df = system.split_train_test(feature_df)

    system.train(train_df)
    pred_df = system.predict_risk(test_df)
    metrics = system.evaluate(pred_df)
    fi = system.feature_importance()

    system.export_artifacts(metrics, pred_df, fi, "thesis_outputs")

    return {
        "metrics": metrics,
        "feature_importance": fi,
        "predictions": pred_df,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }


def main() -> None:
    result = run_pipeline()

    print("\nCyberattack Early Warning System Results")
    print("=" * 45)
    for k, v in result["metrics"].items():
        if isinstance(v, float):
            print(f"{k:30s}: {v:.4f}")
        else:
            print(f"{k:30s}: {v}")

    print("\nTop Risk Drivers")
    print("-" * 45)
    print(result["feature_importance"].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

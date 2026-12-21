"""Data drift monitoring with automatic triggers.

Each month (or each batch) the new customers are compared with a REFERENCE: the data the
production model was trained on. Three things are checked:

1. Feature drift: has the distribution of each input changed? (measured with the Population Stability Index - PSI)
2. Missing values: a jump in missing values usually means a broken source, not a real change.
3. Prediction drift: has the mix of recommended actions changed? (same PSI idea)
   Once outcomes are in (30 days later), also performance: has the cure rate per action dropped?

check_triggers() turns these into decisions: OK, INVESTIGATE or RETRAIN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mortgage_nba.data_preprocessing import FEATURES


class DriftMonitor:
    # Changes in these features are treated as higher-priority drift signals.
    KEY_FEATURES = ["income_change_pct", "savings_balance", "payment_to_income", "days_past_due",
                    "n_missed_12m", "app_logins_30d"]

    def __init__(self, reference: pd.DataFrame, features: list[str] = FEATURES,
                 key_features: list[str] | None = None, psi_warning: float = 0.10,
                 psi_alert: float = 0.25, missing_jump: float = 0.05,
                 cure_rate_drop: float = 0.05):
        self.reference = reference
        self.features = features
        self.key_features = key_features or self.KEY_FEATURES
        self.psi_warning = psi_warning
        self.psi_alert = psi_alert
        # Absolute increase in the missing-value rate
        self.missing_jump = missing_jump
        # Minimum performance decline that raises an alert.   
        self.cure_rate_drop = cure_rate_drop

    # ----Population Stability Index (PSI)----
    @staticmethod
    def _psi(ref_pct: np.ndarray, cur_pct: np.ndarray) -> float:
        ref_pct, cur_pct = np.clip(ref_pct, 1e-6, None), np.clip(cur_pct, 1e-6, None)
        return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    @classmethod
    def psi_categorical(cls, reference: pd.Series, current: pd.Series) -> float:
        cats = sorted(set(reference.dropna()) | set(current.dropna()))
        ref_pct = reference.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        cur_pct = current.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        return cls._psi(ref_pct, cur_pct)

    @classmethod
    def psi_numeric(cls, reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
        ref, cur = reference.dropna(), current.dropna()
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        # fallback to categorical comparison for near-constant features
        if len(edges) < 3:
            return cls.psi_categorical(reference.astype(str), current.astype(str))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_pct = np.histogram(ref, edges)[0] / len(ref)
        cur_pct = np.histogram(cur, edges)[0] / len(cur)
        return cls._psi(ref_pct, cur_pct)

    def _status(self, psi: float) -> str:
        return "alert" if psi > self.psi_alert else "warning" if psi > self.psi_warning else "ok"

    # ----Monitoring checks----
    def feature_drift(self, current: pd.DataFrame) -> pd.DataFrame:
        """Build the feature-level drift report."""
        rows = []
        for column in self.features:
            ref = self.reference[column]
            numeric = pd.api.types.is_numeric_dtype(ref) and ref.nunique() > 2
            psi = (self.psi_numeric if numeric else self.psi_categorical)(ref, current[column])
            rows.append({"feature": column, "psi": psi, "status": self._status(psi),
                         "missing_ref": ref.isna().mean(),
                         "missing_now": current[column].isna().mean(),
                         "mean_ref": ref.mean() if numeric else np.nan,
                         "mean_now": current[column].mean() if numeric else np.nan})
        return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

    def prediction_drift(self, reference_actions: pd.Series, current_actions: pd.Series) -> dict:
        psi = self.psi_categorical(reference_actions.astype(str), current_actions.astype(str))
        return {"psi": psi, "status": self._status(psi),
                "mix_ref": reference_actions.value_counts(normalize=True).round(3).to_dict(),
                "mix_now": current_actions.value_counts(normalize=True).round(3).to_dict()}

    def performance_drift(self, reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
        """Compare observed cure rates by action once outcomes are available."""
        ref = reference.groupby("action")["cured"].mean()
        now = current.groupby("action")["cured"].mean()
        out = pd.DataFrame({"cure_rate_ref": ref, "cure_rate_now": now})
        out["change"] = out["cure_rate_now"] - out["cure_rate_ref"]
        out["status"] = np.where(out["change"] < -self.cure_rate_drop, "alert", "ok")
        return out

    def decide(self, report: pd.DataFrame, prediction: dict | None = None, performance: pd.DataFrame | None = None) -> dict:
        """Turn the monitoring results into one decision plus the reasons for it.

        RETRAIN     -> a key feature has a large shift, the action mix shifted a lot, 
                       or the cure rate dropped for an action
        INVESTIGATE -> moderate shifts, or a jump in missing values (often a data pipeline problem so
                       check the source before retraining on broken data)
        OK          -> nothing to do
        """
        reasons_retrain, reasons_check = [], []

        for report in report.itertuples():
            if report.status == "alert" and report.feature in self.key_features:
                reasons_retrain.append(f"Large drift in key feature '{report.feature}' (PSI {report.psi:.2f})")
            elif report.status in ("alert", "warning"):
                reasons_check.append(f"Drift in '{report.feature}' (PSI {report.psi:.2f})")
            if report.missing_now - report.missing_ref > self.missing_jump:
                reasons_check.append(f"Missing values in '{report.feature}' rose from "
                                     f"{report.missing_ref:.0%} to {report.missing_now:.0%}")

        if prediction is not None:
            if prediction["status"] == "alert":
                reasons_retrain.append(f"Recommended action mix shifted (PSI {prediction['psi']:.2f})")
            elif prediction["status"] == "warning":
                reasons_check.append(f"Recommended action mix moved (PSI {prediction['psi']:.2f})")

        if performance is not None:
            for action, report in performance[performance["status"] == "alert"].iterrows():
                reasons_retrain.append(f"Cure rate for '{action}' dropped by {-report['change']:.1%}")

        decision = "RETRAIN" if reasons_retrain else "INVESTIGATE" if reasons_check else "OK"
        return {"decision": decision, "retrain_reasons": reasons_retrain, "check_reasons": reasons_check}

    def check(self, current: pd.DataFrame, reference_actions: pd.Series | None = None,
              current_actions: pd.Series | None = None, reference_outcomes: pd.DataFrame | None = None) -> dict:
        """
        Run all available checks on a new batch and return the decision with the details.
        Pass the recommended actions to include prediction drift, and reference_outcomes to include performance.
        """
        report = self.feature_drift(current)
        prediction = None
        if reference_actions is not None and current_actions is not None:
            prediction = self.prediction_drift(reference_actions, current_actions)
        performance = None
        if reference_outcomes is not None and {"action", "cured"} <= set(current.columns):
            performance = self.performance_drift(reference_outcomes, current)
        result = self.decide(report, prediction, performance)
        result.update({"report": report, "prediction": prediction, "performance": performance})
        return result
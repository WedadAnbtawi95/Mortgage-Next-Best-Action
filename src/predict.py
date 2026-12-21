"""Score a batch of customers who missed a payment and write recommendations and monitoring results.

Steps
1. load the model and the customers (BigQuery when GCP_PROJECT is set, otherwise data/<table>.csv)
2. drift check against the training reference -> decision OK / INVESTIGATE / RETRAIN
3. recommend an action per customer with the policy (business rules included)
4. write the recommendations and the drift report

Use --fail-on-retrain to return code 1 exit status on RETRAIN, so a scheduled job
(e.g. Cloud Scheduler or a Vertex AI pipeline) can start retraining.

To run:
    python -m src.predict --table new_month_downturn
    python -m src.predict --table new_month_normal --model gs://my-bucket/mortgage-nba/model.joblib
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

import pandas as pd

from mortgage_nba.bigquery_io import BigQueryIO
from mortgage_nba.experiments import ExperimentTracker
from mortgage_nba.monitoring import DriftMonitor
from mortgage_nba.policy import Policy
from mortgage_nba.train import DEFAULT_OUTPUT, ModelStore


class Predictor:
    def __init__(self, bundle: dict, bq: BigQueryIO | None = None, policy: Policy | None = None,
                 tracker: ExperimentTracker | None = None):
        self.bundle = bundle
        self.learner = bundle["learner"]
        self.features = bundle["features"]
        self.trained_at = bundle["trained_at"]
        self.bq = bq or BigQueryIO()
        self.policy = policy or Policy()
        self.tracker = tracker or ExperimentTracker()
        self.reference = bundle["reference"].reset_index(drop=True)
        self.monitor = DriftMonitor(self.reference, features=self.features)

    @classmethod
    def from_path(cls, path=DEFAULT_OUTPUT, **kwargs) -> "Predictor":
        return cls(ModelStore.load(path), **kwargs)

    def load_customers(self, table: str) -> pd.DataFrame:
        if self.bq.use_bigquery:
            return self.bq.run_query("customers_to_score", table=table)
        return self.bq.read_table(table)

    def score(self, customers: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
        """Return recommendations, the monitoring decision and the feature-level report."""
        missing = set(self.features) - set(customers.columns)
        if missing:
            raise ValueError(f"Missing columns for scoring: {sorted(missing)}")

        X = customers[self.features].reset_index(drop=True)
        predictions = self.learner.predict_cure_proba(X)
        recommendations = self.policy.recommend(predictions, customers=X)
        recommendations["expected_value"] = recommendations["expected_value"].round(2)

        reference_actions = self.policy.recommend_actions(
            self.learner.predict_cure_proba(self.reference), customers=self.reference)
        result = self.monitor.check(X, reference_actions=reference_actions,
                                    current_actions=recommendations["recommended_action"])
        decision = {k: result[k] for k in ("decision", "retrain_reasons", "check_reasons")}

        scored_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        expected = self.policy.calculate_expected_value(predictions).add_prefix("ev_")
        output = pd.concat([customers[["customer_id"]].reset_index(drop=True), recommendations,
                            expected.round(2)], axis=1)
        output["model_trained_at"] = self.trained_at
        output["scored_at"] = scored_at

        report = result["report"].assign(scored_at=scored_at, decision=decision["decision"])
        return output, decision, report

    def run(self, table: str) -> dict:
        """Load and score a batch, persist the outputs and return the monitoring decision."""
        customers = self.load_customers(table)
        recommendations, decision, report = self.score(customers)

        print(f"Scored {len(recommendations)} customers")
        print(recommendations["recommended_action"].value_counts().to_string())
        print(f"\nDrift check: {decision['decision']}")
        for reason in decision["retrain_reasons"] + decision["check_reasons"]:
            print(f"  - {reason}")

        print("\nRecommendations ->", self.bq.write_table(recommendations, "recommendations"))
        print("Drift report    ->", self.bq.write_table(report, "drift_reports"))

        # Track each batch so drift and the action mix can be compared over time
        mix = recommendations["recommended_action"].value_counts(normalize=True)
        params = {"stage": "predict", "table": table, "decision": decision["decision"], "model_trained_at": self.trained_at}
        with self.tracker.run(f"predict-{table}", params=params):
            self.tracker.log_metrics({"n_customers": len(recommendations),
                                      "avg_expected_value": recommendations["expected_value"].mean(),
                                      **{f"share_{a}": s for a, s in mix.items()},
                                      **{f"psi_{r.feature}": r.psi for r in report.itertuples()}})
        return decision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True, help="table (BigQuery) or file name in data/")
    parser.add_argument("--model", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--fail-on-retrain", action="store_true")
    args = parser.parse_args()

    decision = Predictor.from_path(args.model).run(args.table)
    if args.fail_on_retrain and decision["decision"] == "RETRAIN":
        sys.exit(1)


if __name__ == "__main__":
    main()
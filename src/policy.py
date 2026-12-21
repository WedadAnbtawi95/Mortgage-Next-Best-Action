"""Convert action-level repayment predictions into customer-level recommendations.

The policy calculates expected net value, applies customer eligibility rules and selects the
highest-value eligible action. Vulnerable customers and customers beyond the arrears threshold
are routed to personal contact regardless of the model scores.
"""
from __future__ import annotations

import pandas as pd
from mortgage_nba.config import CONFIG, Config


class Policy:
    def __init__(self, config: Config = CONFIG, no_action_value: float = 0.0):
        self.config = config
        self.action_costs = dict(config.action_cost)
        self.repayment_value = config.repayment_value
        self.no_action_value = no_action_value

    def calculate_expected_value(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Calculate the expected net value for each available action."""
        expected_values = pd.DataFrame(index=predictions.index)

        for action, cost in self.action_costs.items():
            if action not in predictions.columns:
                raise ValueError(f"Missing predictions for action: {action}")

            expected_values[action] = predictions[action] * self.repayment_value - cost

        return expected_values

    def select_best_action(self, expected_values: pd.DataFrame, eligibility: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        Select the highest-value eligible action for each customer.
        Customers are assigned no action when no eligible intervention provides a value above the no-action threshold.
        """
        if expected_values.empty:
            raise ValueError("Expected values cannot be empty.")

        values = expected_values.copy()

        if eligibility is not None:
            if not values.index.equals(eligibility.index):
                raise ValueError("Prediction and eligibility indexes differ.")

            missing_columns = values.columns.difference(eligibility.columns)
            if not missing_columns.empty:
                raise ValueError(f"Missing eligibility columns: {missing_columns.tolist()}")

            if eligibility[values.columns].isna().any().any():
                raise ValueError("Eligibility data contains missing values.")

            values = values.where(eligibility[values.columns].astype(bool))

        best_values = values.max(axis=1)
        best_actions = values.fillna(float("-inf")).idxmax(axis=1)

        no_action = (best_values.isna() | (best_values <= self.no_action_value))

        best_actions = best_actions.astype(object)
        best_actions.loc[no_action] = "no_action"

        selected_values = best_values.fillna(self.no_action_value)
        selected_values.loc[no_action] = self.no_action_value

        return pd.DataFrame({"recommended_action": best_actions, "expected_value": selected_values})

    def build_eligibility(self, customers: pd.DataFrame, actions: list[str] | None = None) -> pd.DataFrame:
        """Return an action eligibility matrix for the supplied customers."""
        actions = actions or list(self.config.actions)
        needs_personal = (customers["vulnerable"] == 1) | (customers["days_past_due"] > self.config.max_dpd_digital_only)
        eligibility = pd.DataFrame(True, index=customers.index, columns=actions)
        for action in actions:
            if action not in self.config.personal_actions:
                eligibility.loc[needs_personal, action] = False
        return eligibility

    def recommend(self, predictions: pd.DataFrame, customers: pd.DataFrame | None = None) -> pd.DataFrame:
        """Calculate expected values and select an action, optionally applying eligibility rules."""
        expected_values = self.calculate_expected_value(predictions)
        eligibility = None
        if customers is not None:
            eligibility = self.build_eligibility(customers, list(expected_values.columns))
        return self.select_best_action(expected_values, eligibility)

    def recommend_actions(self, predictions: pd.DataFrame, customers: pd.DataFrame | None = None) -> pd.Series:
        """Return the selected action for each customer."""
        return self.recommend(predictions, customers)["recommended_action"]

    def apply_rules_to_fixed_policy(self, chosen: pd.Series, customers: pd.DataFrame) -> pd.Series:
        """Apply the eligibility rules to a fixed baseline policy."""
        eligibility = self.build_eligibility(customers)
        allowed = pd.Series([eligibility.at[i, a] for i, a in zip(chosen.index, chosen)], index=chosen.index)
        return chosen.where(allowed, "phone_call")
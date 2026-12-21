"""Policy evaluation: how good are the actions policy recommends?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mortgage_nba.config import CONFIG, Config


class PolicyEvaluator:
    def __init__(self, config: Config = CONFIG):
        self.config = config
        self.costs = pd.Series(config.action_cost)
        self.repayment_value = config.repayment_value

    def ips(self, chosen, action, cured, propensity) -> dict:
        """
        Estimate how a new policy would perform using data from a randomised experiment.
        Since we only know the outcome of the action each customer got, we use customers 
        whose assigned action matches what the new policy would recommend.
        We then adjust for how likely each action was to be assigned using inverse 
        propensity weighting.
        """
        chosen, action = np.asarray(chosen), np.asarray(action)
        cured, propensity = np.asarray(cured, dtype=float), np.asarray(propensity, dtype=float)
        weight = (chosen == action) / propensity
        if weight.sum() == 0:
            raise ValueError("No customer received the action the policy recommends")
        cost = self.costs[action].to_numpy()
        return {
            "net_value": float(np.sum(weight * (cured * self.repayment_value - cost)) / weight.sum()),
            "cure_rate": float(np.sum(weight * cured) / weight.sum()),
            "cost_per_customer": float(np.sum(weight * cost) / weight.sum()),
            "n_matched": int((chosen == action).sum()),
        }

    def true_value(self, chosen, true_proba: pd.DataFrame) -> dict:
        """Calculate policy value when the true potential outcomes are available."""
        chosen = np.asarray(chosen)
        cols = list(true_proba.columns)
        idx = np.array([cols.index(a) for a in chosen])
        probability = true_proba.to_numpy()[np.arange(len(chosen)), idx]
        cost = self.costs[chosen].to_numpy()
        return {"net_value": float(np.mean(probability * self.repayment_value - cost)),
                "cure_rate": float(np.mean(probability)),
                "cost_per_customer": float(np.mean(cost))}

    def true_proba_frame(self, df: pd.DataFrame, truth: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        True repayment chances for the customers in df, one column per action.
        Uses df's own true_p_* columns, or looks them up by customer_id in a ground-truth table.
        """
        actions = list(self.config.actions)
        cols = [f"true_p_{action}" for action in actions]
        if truth is not None:
            return truth.loc[df["customer_id"], cols].set_axis(df.index).set_axis(actions, axis=1)
        return df[cols].set_axis(actions, axis=1)
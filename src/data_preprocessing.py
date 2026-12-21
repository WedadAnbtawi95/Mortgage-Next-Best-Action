"""Load and validate source data, engineer features and build model preprocessing steps."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mortgage_nba.config import ACTIONS

# features selected based on mortgage business relevance.
# Age is excluded from the model input and retained for post-training fairness analysis 
CATEGORICAL = ["employment_type"]
NUMERIC = ["income_monthly", "payment_to_income", "mortgage_balance", "loan_age_months",
           "income_change_pct", "savings_balance", "n_missed_12m", "days_past_due",
           "app_logins_30d", "salary_at_bank", "auto_debit", "vulnerable"]
FEATURES = NUMERIC + CATEGORICAL

SKEWED = ["income_monthly", "mortgage_balance", "savings_balance"]
CLIP_COLUMNS = ["income_monthly", "mortgage_balance", "savings_balance", "payment_to_income", "app_logins_30d"]
ENGINEERED = ["savings_buffer_months", "income_dropped", "repeat_misser", "log_days_past_due"]

class DataPreprocessor:
    """Load and validate the customer data."""

    @staticmethod
    def load_data(path) -> pd.DataFrame:
        return pd.read_csv(path)

    @staticmethod
    def load_ground_truth(path) -> pd.DataFrame:
        """Load simulated potential outcomes for evaluation (these values are not used in training)."""
        return pd.read_csv(path).set_index("customer_id")

    @staticmethod
    def quality_report(df: pd.DataFrame) -> pd.DataFrame:
        """Summarize column types, missing values and distinct-value counts."""
        return pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(),
        })

    @staticmethod
    def skew_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Report skewness and selected quantiles for the requested columns."""
        q = df[columns].quantile([0.01, 0.5, 0.99]).T
        out = pd.DataFrame({"skew": df[columns].skew(), "min": df[columns].min(),
                            "p01": q[0.01], "median": q[0.5], "p99": q[0.99],
                            "max": df[columns].max()})
        out["strongly_skewed"] = out["skew"].abs() > 1
        return out

    @staticmethod
    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        """Validate required fields, action labels, propensities and value constraints.

        Missing income_change_pct values are retained because they indicate that salary data is
        unavailable. Other required fields must be populated; numeric amounts and counts must be
        non-negative, and binary flags must contain only 0 or 1.
        """
        required = set(FEATURES) | {"customer_id", "action", "propensity", "cured"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {sorted(missing_cols)}")

        unknown = set(df["action"]) - set(ACTIONS)
        if unknown:
            raise ValueError(f"Unknown actions: {sorted(unknown)}")
        if not df["propensity"].between(0, 1, inclusive="right").all():
            raise ValueError("Propensities must be in (0, 1]")

        nulls = df[list(required - {"income_change_pct"})].isna().sum()
        if nulls.any():
            raise ValueError(f"Unexpected missing values: {nulls[nulls > 0].to_dict()}")

        for col in ["income_monthly", "mortgage_balance", "savings_balance", "n_missed_12m",
                    "days_past_due", "app_logins_30d"]:
            if (df[col] < 0).any():
                raise ValueError(f"Negative values in '{col}'")
        for flag in ["salary_at_bank", "auto_debit", "vulnerable", "cured"]:
            if not df[flag].isin([0, 1]).all():
                raise ValueError(f"Column '{flag}' should only contain 0 and 1")

        out = df.copy()
        out["employment_type"] = out["employment_type"].astype(str)
        out["cured"] = out["cured"].astype(int)
        return out.reset_index(drop=True)

    @staticmethod
    def build_column_transformer(scale: bool = True) -> ColumnTransformer:
        """Build the column transformer used by the model pipelines.

        Numeric fields are imputed and optionally scaled; categorical fields are one-hot encoded.
        Additional columns are passed through unchanged.
        """
        numeric_steps = [SimpleImputer(strategy="median", add_indicator=True)]
        if scale:
            numeric_steps.append(StandardScaler())
        return ColumnTransformer(
            [("num", make_pipeline(*numeric_steps), NUMERIC + ENGINEERED),
             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough",
        )


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Cap outliers and derive features within the model pipeline."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99, log_transform: bool = True):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.log_transform = log_transform

    def fit(self, X: pd.DataFrame, y=None):
        self.limits_ = {column: (X[column].quantile(self.lower_q), X[column].quantile(self.upper_q)) for column in CLIP_COLUMNS}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        monthly_payment = X["payment_to_income"] * X["income_monthly"]
        X["savings_buffer_months"] = np.log1p(X["savings_balance"] / monthly_payment.clip(lower=1))
        X["income_dropped"] = (X["income_change_pct"] < -0.15).astype(float)
        # preserve missing values when the income change is unavailable
        X.loc[X["income_change_pct"].isna(), "income_dropped"] = np.nan
        X["repeat_misser"] = (X["n_missed_12m"] >= 2).astype(int)
        X["log_days_past_due"] = np.log1p(X["days_past_due"])

        for column, (low, high) in self.limits_.items():
            X[column] = X[column].clip(low, high)
        if self.log_transform:
            for column in SKEWED:
                X[column] = np.log1p(X[column])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features) + ENGINEERED)
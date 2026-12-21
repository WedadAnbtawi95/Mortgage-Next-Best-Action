from pathlib import Path

import numpy as np
import pytest

from mortgage_nba.config import ACTIONS
from mortgage_nba.data_preprocessing import (ENGINEERED, FEATURES, NUMERIC, SKEWED, DataPreprocessor, FeatureEngineer)
from mortgage_nba.evaluation import PolicyEvaluator

DATA = Path(__file__).resolve().parents[1] / "data"


def test_prepare_rejects_bad_data():
    raw = DataPreprocessor.load_data(DATA / "mortgage_arrears.csv").head(300)
    with pytest.raises(ValueError, match="Missing columns"):
        DataPreprocessor.prepare(raw.drop(columns="days_past_due"))
    with pytest.raises(ValueError, match="Unknown actions"):
        DataPreprocessor.prepare(raw.assign(action="letter"))
    with pytest.raises(ValueError, match="only contain 0 and 1"):
        DataPreprocessor.prepare(raw.assign(vulnerable=2))


def test_data_files_load_and_pass_checks(truth):
    main = DataPreprocessor.prepare(DataPreprocessor.load_data(DATA / "mortgage_arrears.csv"))
    assert not any(column.startswith("true_p_") for column in main.columns)
    assert set(main.customer_id) == set(truth.index)
    tp = PolicyEvaluator().true_proba_frame(main.head(50), truth=truth)
    assert list(tp.columns) == ACTIONS and tp.index.equals(main.head(50).index)
    for name in ["new_month_normal.csv", "new_month_downturn.csv"]:
        month = DataPreprocessor.prepare(DataPreprocessor.load_data(DATA / name))
        assert not set(month.customer_id) & set(main.customer_id)


def test_quality_report_counts_missing(df):
    report = DataPreprocessor.quality_report(df)
    assert report.loc["income_change_pct", "missing"] == df.income_change_pct.isna().sum()


def test_skew_report_flags_right_skewed_amounts(df):
    report = DataPreprocessor.skew_report(df, NUMERIC)
    assert report.loc["savings_balance", "strongly_skewed"]
    assert not report.loc["loan_age_months", "strongly_skewed"]


def test_feature_engineer_learns_limits_on_train_only(df):
    train, test = df.iloc[:3000], df.iloc[3000:]
    fe = FeatureEngineer(log_transform=False).fit(train[FEATURES])
    out = fe.transform(test[FEATURES])
    assert out["savings_balance"].max() <= train["savings_balance"].quantile(0.99) + 1e-9
    assert set(ENGINEERED) <= set(out.columns)


def test_log_transform_reduces_skew(df):
    out = FeatureEngineer().fit_transform(df[FEATURES])
    for col in SKEWED:
        assert abs(out[col].skew()) < abs(df[col].skew())

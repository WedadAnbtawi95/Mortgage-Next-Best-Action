import pandas as pd
import pytest

from mortgage_nba.config import ACTIONS, CONFIG
from mortgage_nba.data_preprocessing import FEATURES
from mortgage_nba.evaluation import PolicyEvaluator
from mortgage_nba.model import BaseModel, ModelSelector, MultiSLearner, MultiTLearner
from mortgage_nba.policy import Policy

LOG_REG = BaseModel("logistic_regression")


def selector(df, **kwargs):
    return ModelSelector(df[FEATURES], df.action, df.cured, df.propensity, **kwargs)


# ---- BaseModel and learners ----

def test_base_model_defaults_and_overrides():
    model = BaseModel("random_forest", n_estimators=50)
    assert model.params["n_estimators"] == 50 and model.params["max_depth"] == 10
    with pytest.raises(ValueError, match="Unknown model"):
        BaseModel("svm")
    assert len(BaseModel.MODELS_NAMES) == 6 and {"xgboost", "lightgbm"} <= set(BaseModel.MODELS_NAMES)


@pytest.mark.parametrize("learner", [MultiTLearner, MultiSLearner])
def test_learners_score_every_action(df, learner):
    proba = learner(LOG_REG).fit(df[FEATURES], df.action, df.cured).predict_cure_proba(df[FEATURES])
    assert list(proba.columns) == ACTIONS
    assert proba.notna().all().all() and ((proba >= 0) & (proba <= 1)).all().all()


def test_model_sends_stressed_customers_to_personal_help(df):
    X = df[FEATURES]
    proba = MultiTLearner(LOG_REG).fit(X, df.action, df.cured).predict_cure_proba(X)
    chosen = Policy().recommend_actions(proba)
    personal = chosen.isin(["phone_call", "payment_arrangement"])
    big_drop = X.income_change_pct < -0.2
    assert personal[big_drop].mean() > personal[~big_drop & X.income_change_pct.notna()].mean() + 0.2


# ---- ModelSelector ----

def test_cv_policy_value(df):
    mean, std = selector(df, n_splits=2).cv_policy_value(MultiTLearner, LOG_REG)
    assert 0 < mean < CONFIG.repayment_value and std >= 0


def test_compare_ranks_every_pair(df):
    table = selector(df, n_splits=2).compare(base_models={
        "logistic_regression": LOG_REG,
        "random_forest": BaseModel("random_forest", n_estimators=30),
        "hist_gradient_boosting": BaseModel("hist_gradient_boosting", max_iter=50)})
    assert len(table) == 6 and table.net_value_mean.is_monotonic_decreasing


def test_hyperopt_tuning(df):
    pytest.importorskip("hyperopt")
    space = {k: v for k, v in ModelSelector.search_space("hist_gradient_boosting").items() if k != "max_iter"}
    best, trials = selector(df, n_splits=2).tune(MultiTLearner, "hist_gradient_boosting",
                                                 max_evals=3, space=space, fixed_params={"max_iter": 50})
    assert set(best) == set(space) and len(trials) == 3


# ---- Policy ----

def test_expected_value_needs_every_action():
    with pytest.raises(ValueError, match="Missing predictions for action"):
        Policy().calculate_expected_value(pd.DataFrame({"no_action": [0.5]}))
    ev = Policy().calculate_expected_value(pd.DataFrame({a: [0.0] for a in ACTIONS}))
    assert ev.loc[0, "phone_call"] == -6.0 and ev.loc[0, "no_action"] == 0.0


def test_select_best_action_falls_back_to_no_action():
    ev = pd.DataFrame({"sms_reminder": [float("nan"), 10.0, -1.0], "phone_call": [float("nan"), 20.0, -3.0]})
    out = Policy().select_best_action(ev)
    assert list(out.recommended_action) == ["no_action", "phone_call", "no_action"]
    assert list(out.expected_value) == [0.0, 20.0, 0.0]


def test_select_best_action_checks_eligibility():
    policy = Policy()
    ev = pd.DataFrame({"sms_reminder": [10.0], "phone_call": [5.0]})
    with pytest.raises(ValueError, match="indexes differ"):
        policy.select_best_action(ev, pd.DataFrame({"sms_reminder": [True], "phone_call": [True]}, index=[7]))
    with pytest.raises(ValueError, match="Missing eligibility columns"):
        policy.select_best_action(ev, pd.DataFrame({"sms_reminder": [True]}))
    only_call = pd.DataFrame({"sms_reminder": [False], "phone_call": [True]})
    assert policy.select_best_action(ev, only_call).recommended_action.iloc[0] == "phone_call"


def test_business_rules_force_personal_contact():
    policy = Policy()
    customers = pd.DataFrame({"vulnerable": [1, 0, 0], "days_past_due": [5, CONFIG.max_dpd_digital_only + 1, 5]})
    proba = pd.DataFrame({a: [0.5] * 3 for a in ACTIONS})
    proba["app_notification"] = 0.9
    chosen = policy.recommend_actions(proba, customers=customers)
    assert chosen.iloc[0] in CONFIG.personal_actions and chosen.iloc[1] in CONFIG.personal_actions
    assert chosen.iloc[2] == "app_notification"
    assert not policy.build_eligibility(customers).loc[0, "sms_reminder"]
    fixed = policy.apply_rules_to_fixed_policy(pd.Series("sms_reminder", index=customers.index), customers)
    assert list(fixed) == ["phone_call", "phone_call", "sms_reminder"]


# ---- PolicyEvaluator ----

def test_ips_estimate_is_close_to_the_true_value(df, truth):
    evaluator = PolicyEvaluator()
    true_proba = evaluator.true_proba_frame(df, truth=truth)
    best = Policy().recommend_actions(true_proba, customers=df)
    est = evaluator.ips(best, df.action, df.cured, df.propensity)
    true = evaluator.true_value(best, true_proba)
    assert abs(est["net_value"] - true["net_value"]) < 10 and est["n_matched"] > 0

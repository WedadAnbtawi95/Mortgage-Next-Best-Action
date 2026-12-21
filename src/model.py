"""Models: predict the cure chance of every customer under every action, compare them, tune the best.

Two approaches (meta-learners), both working with any classifier with fit / predict_proba:
- MultiTLearner: one model per action, trained only on customers who got that action.
- MultiSLearner: one model for all customers, each customer is scored once per action.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from mortgage_nba.config import ACTIONS
from mortgage_nba.data_preprocessing import CATEGORICAL, DataPreprocessor, FeatureEngineer
from mortgage_nba.evaluation import PolicyEvaluator
from mortgage_nba.experiments import ExperimentTracker
from mortgage_nba.policy import Policy


class BaseModel:
    MODELS_NAMES = ["logistic_regression", "random_forest", "hist_gradient_boosting", "catboost", "xgboost", "lightgbm"]

    DEFAULTS = {
        "logistic_regression": {"C": 1.0},
        "random_forest": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 30},
        "hist_gradient_boosting": {"learning_rate": 0.05, "max_depth": 4, "max_iter": 300, "l2_regularization": 0.0},
        "catboost": {"iterations": 400, "depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        "xgboost": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8},
        "lightgbm": {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 50},
    }

    def __init__(self, name: str, seed: int = 42, **params):
        if name not in self.MODELS_NAMES:
            raise ValueError(f"Unknown model '{name}'. Choose from {self.MODELS_NAMES}")
        self.name = name
        self.seed = seed
        self.params = {**self.DEFAULTS[name], **params}

    def __repr__(self):
        return f"BaseModel({self.name!r}, {self.params})"

    def __call__(self):
        return getattr(self, f"_build_{self.name}")()

    def _build_logistic_regression(self):
        return make_pipeline(FeatureEngineer(), DataPreprocessor.build_column_transformer(),
                             LogisticRegression(C=self.params["C"], max_iter=2000))

    def _build_random_forest(self):
        param = self.params
        return make_pipeline(FeatureEngineer(), DataPreprocessor.build_column_transformer(scale=False),
                             RandomForestClassifier(n_estimators=param["n_estimators"],
                                                    max_depth=param["max_depth"],
                                                    min_samples_leaf=param["min_samples_leaf"],
                                                    n_jobs=-1, random_state=self.seed))

    def _build_hist_gradient_boosting(self):
        param = self.params
        return make_pipeline(FeatureEngineer(), DataPreprocessor.build_column_transformer(scale=False),
                             HistGradientBoostingClassifier(learning_rate=param["learning_rate"],
                                                            max_depth=param["max_depth"],
                                                            max_iter=param["max_iter"],
                                                            l2_regularization=param["l2_regularization"],
                                                            random_state=self.seed))

    def _build_catboost(self):
        from catboost import CatBoostClassifier
        # CatBoost handles categorical values and missing data natively so no need for scaling or a log transform.
        return make_pipeline(FeatureEngineer(log_transform=False),
                             CatBoostClassifier(**self.params, cat_features=CATEGORICAL, random_seed=self.seed, verbose=0))

    def _build_xgboost(self):
        from xgboost import XGBClassifier
        return make_pipeline(FeatureEngineer(log_transform=False),
                             DataPreprocessor.build_column_transformer(scale=False),
                             XGBClassifier(**self.params, random_state=self.seed, eval_metric="logloss", n_jobs=-1))

    def _build_lightgbm(self):
        from lightgbm import LGBMClassifier
        return make_pipeline(FeatureEngineer(log_transform=False),
                             DataPreprocessor.build_column_transformer(scale=False),
                             LGBMClassifier(**self.params, random_state=self.seed, verbose=-1))


class MultiTLearner:
    """Fit one model per action.

    This lets each action have its own relationship between customer features and
    repayment. The trade-off is that each model only sees its own action group,
    so estimates can be less stable when an arm has few observations.
    """

    def __init__(self, base_model: BaseModel, actions: list[str] = ACTIONS):
        self.base_model = base_model
        self.actions = actions

    def fit(self, X: pd.DataFrame, action: pd.Series, y: pd.Series) -> "MultiTLearner":
        action = np.asarray(action)
        self.models_ = {}
        for a in self.actions:
            mask = action == a
            if mask.sum() == 0:
                raise ValueError(f"No training rows for action '{a}'")
            self.models_[a] = self.base_model().fit(X[mask], np.asarray(y)[mask])
        return self

    def predict_cure_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({a: self.models_[a].predict_proba(X)[:, 1] for a in self.actions}, index=X.index)


class MultiSLearner:
    """One model for all customers.
    
    Depending on the estimator, the action features may have too little influence
    and treatment differences can be smoothed out. Score each customer once per action.
    """

    def __init__(self, base_model: BaseModel, actions: list[str] = ACTIONS):
        self.base_model = base_model
        self.actions = actions

    def _with_action(self, X: pd.DataFrame, action) -> pd.DataFrame:
        action = np.broadcast_to(np.asarray(action), len(X))
        return X.assign(**{f"act_{a}": (action == a).astype(int) for a in self.actions})

    def fit(self, X: pd.DataFrame, action: pd.Series, y: pd.Series) -> "MultiSLearner":
        self.model_ = self.base_model().fit(self._with_action(X, action), np.asarray(y))
        return self

    def predict_cure_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({a: self.model_.predict_proba(self._with_action(X, a))[:, 1]
                             for a in self.actions}, index=X.index)


LEARNERS = {"MultiTLearner": MultiTLearner, "MultiSLearner": MultiSLearner}


class ModelSelector:
    """Compare models with cross-validation, then tune the best with Hyperopt.

    The validation score is self-normalised IPS value after applying the policy rules.
    """

    def __init__(self, X: pd.DataFrame, action: pd.Series, cured: pd.Series,
                 propensity: pd.Series, n_splits: int = 3, seed: int = 42,
                 policy: Policy | None = None, evaluator: PolicyEvaluator | None = None,
                 tracker: ExperimentTracker | None = None):
        self.X, self.action, self.cured, self.propensity = X, action, cured, propensity
        self.n_splits = n_splits
        self.seed = seed
        self.policy = policy or Policy()
        self.evaluator = evaluator or PolicyEvaluator()
        self.tracker = tracker or ExperimentTracker()

    def cv_policy_value(self, learner_cls, base_model: BaseModel) -> tuple[float, float]:
        """Return mean and standard deviation of IPS policy value across CV folds."""
        strata = (self.action.astype(str) + "_" + self.cured.astype(str)).to_numpy()
        folds = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        scores = []
        for tr, va in folds.split(self.X, strata):
            learner = learner_cls(base_model).fit(self.X.iloc[tr], self.action.iloc[tr], self.cured.iloc[tr])
            X_va = self.X.iloc[va]
            chosen = self.policy.recommend_actions(learner.predict_cure_proba(X_va), customers=X_va)
            result = self.evaluator.ips(chosen, self.action.iloc[va], self.cured.iloc[va], self.propensity.iloc[va])
            scores.append(result["net_value"])
        return float(np.mean(scores)), float(np.std(scores))

    def _log_cv_run(self, stage: str, learner_cls, model_name: str, base_model: BaseModel,
                    mean: float, std: float) -> None:
        """Log one cross-validated candidate as an experiment run."""
        params = {"stage": stage, "learner": learner_cls.__name__, "model": model_name,
                  "n_splits": self.n_splits, **base_model.params}
        with self.tracker.run(f"{stage}-{learner_cls.__name__}-{model_name}", params=params):
            self.tracker.log_metrics({"cv_net_value_mean": mean, "cv_net_value_std": std})

    def compare(self, model_names: list[str] | None = None, learners=(MultiTLearner, MultiSLearner),
                base_models: dict[str, BaseModel] | None = None) -> pd.DataFrame:
        """Rank models combinations by cross-validated policy value."""
        base_models = base_models or {name: BaseModel(name, seed=self.seed)
                                      for name in (model_names or BaseModel.MODELS_NAMES)}
        rows = []
        for learner_cls in learners:
            for name, base_model in base_models.items():
                mean, std = self.cv_policy_value(learner_cls, base_model)
                self._log_cv_run("compare", learner_cls, name, base_model, mean, std)
                rows.append({"learner": learner_cls.__name__, "model": name,
                             "net_value_mean": mean, "net_value_std": std})
                print(f"{learner_cls.__name__:13s} {name:24s} €{mean:6.2f} ± {std:.2f} per customer")
        return pd.DataFrame(rows).sort_values("net_value_mean", ascending=False).reset_index(drop=True)

    @staticmethod
    def search_space(model_name: str) -> dict:
        from hyperopt import hp
        from hyperopt.pyll import scope

        spaces = {
            "logistic_regression": {"C": hp.loguniform("C", math.log(1e-3), math.log(100))},
            "random_forest": {
                "n_estimators": scope.int(hp.quniform("n_estimators", 100, 400, 50)),
                "max_depth": scope.int(hp.quniform("max_depth", 4, 16, 1)),
                "min_samples_leaf": scope.int(hp.quniform("min_samples_leaf", 10, 200, 10)),
            },
            "hist_gradient_boosting": {
                "learning_rate": hp.loguniform("learning_rate", math.log(0.01), math.log(0.3)),
                "max_depth": scope.int(hp.quniform("max_depth", 2, 8, 1)),
                "max_iter": scope.int(hp.quniform("max_iter", 100, 600, 50)),
                "l2_regularization": hp.loguniform("l2_regularization", math.log(1e-3), math.log(10)),
            },
            "catboost": {
                "iterations": scope.int(hp.quniform("iterations", 200, 800, 100)),
                "depth": scope.int(hp.quniform("depth", 3, 8, 1)),
                "learning_rate": hp.loguniform("learning_rate", math.log(0.01), math.log(0.3)),
                "l2_leaf_reg": hp.loguniform("l2_leaf_reg", math.log(1), math.log(10)),
            },
            "xgboost": {
                "n_estimators": scope.int(hp.quniform("n_estimators", 100, 600, 50)),
                "max_depth": scope.int(hp.quniform("max_depth", 2, 8, 1)),
                "learning_rate": hp.loguniform("learning_rate", math.log(0.01), math.log(0.3)),
                "subsample": hp.uniform("subsample", 0.6, 1.0),
                "colsample_bytree": hp.uniform("colsample_bytree", 0.6, 1.0),
            },
            "lightgbm": {
                "n_estimators": scope.int(hp.quniform("n_estimators", 100, 600, 50)),
                "num_leaves": scope.int(hp.quniform("num_leaves", 8, 64, 4)),
                "learning_rate": hp.loguniform("learning_rate", math.log(0.01), math.log(0.3)),
                "min_child_samples": scope.int(hp.quniform("min_child_samples", 10, 200, 10)),
            },
        }
        return spaces[model_name]

    def tune(self, learner_cls, model_name: str, max_evals: int = 25,
             space: dict | None = None, fixed_params: dict | None = None) -> tuple[dict, pd.DataFrame]:
        """Tune one model against CV policy value and return the best parameters and trial scores."""
        from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe

        space = space or self.search_space(model_name)
        fixed_params = fixed_params or {}
        history = []

        def objective(params):
            base_model = BaseModel(model_name, seed=self.seed, **fixed_params, **params)
            mean, std = self.cv_policy_value(learner_cls, base_model)
            history.append({**params, "net_value_mean": mean, "net_value_std": std})
            self._log_cv_run("tune", learner_cls, model_name, base_model, mean, std)
            return {"loss": -mean, "status": STATUS_OK}

        best = fmin(objective, space, algo=tpe.suggest, max_evals=max_evals, trials=Trials(),
                    rstate=np.random.default_rng(self.seed), show_progressbar=False)
        table = pd.DataFrame(history).sort_values("net_value_mean", ascending=False)
        return space_eval(space, best), table.reset_index(drop=True)

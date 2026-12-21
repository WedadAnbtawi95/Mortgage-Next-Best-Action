"""Test experiment tracking without connecting to Vertex AI."""
import pytest

from mortgage_nba.data_preprocessing import FEATURES
from mortgage_nba.experiments import ExperimentTracker
from mortgage_nba.model import BaseModel, ModelSelector, MultiTLearner
from mortgage_nba.train import Trainer


class FakeVertexSDK:
    def __init__(self):
        self.calls = []

    def start_run(self, run):
        self.calls.append(("start_run", run))

    def log_params(self, params):
        self.calls.append(("log_params", params))

    def log_metrics(self, metrics):
        self.calls.append(("log_metrics", metrics))

    def end_run(self):
        self.calls.append(("end_run",))


def test_tracking_is_off_by_default(monkeypatch):
    monkeypatch.delenv("VERTEX_EXPERIMENTS", raising=False)
    assert not ExperimentTracker(project="my-project").enabled
    monkeypatch.setenv("VERTEX_EXPERIMENTS", "1")
    assert ExperimentTracker(project="my-project").enabled
    # no GCP_PROJECT -> stays off
    assert not ExperimentTracker().enabled       


def test_enabled_tracker_calls_the_sdk():
    tracker = ExperimentTracker(project="my-project", enabled=True)
    tracker._sdk = FakeVertexSDK()
    with tracker.run("Compare_MultiTLearner", params={"depth": 5, "max_depth": None}):
        tracker.log_metrics({"score": 1.5})
    calls = tracker.sdk.calls
    assert calls[0][1].startswith("compare-multitlearner-")
    assert calls[1] == ("log_params", {"depth": 5, "max_depth": "None"})
    assert calls[2] == ("log_metrics", {"score": 1.5})
    assert calls[3] == ("end_run",)


def test_run_is_closed_after_an_error():
    tracker = ExperimentTracker(project="my-project", enabled=True)
    tracker._sdk = FakeVertexSDK()
    with pytest.raises(ValueError):
        with tracker.run("broken"):
            raise ValueError("boom")
    assert tracker.sdk.calls[-1] == ("end_run",)


def test_model_selection_logs_comparisons_and_trials(df):
    tracker = ExperimentTracker(enabled=False)
    selector = ModelSelector(df[FEATURES], df.action, df.cured, df.propensity, n_splits=2, tracker=tracker)
    selector.compare(base_models={"logistic_regression": BaseModel("logistic_regression")}, learners=(MultiTLearner,))
    assert "cv_net_value_mean" in tracker.history[0]["metrics"]

    pytest.importorskip("hyperopt")
    space = {"C": ModelSelector.search_space("logistic_regression")["C"]}
    selector.tune(MultiTLearner, "logistic_regression", max_evals=2, space=space)
    assert [r["params"]["stage"] for r in tracker.history] == ["compare", "tune", "tune"]


def test_training_is_logged(df):
    tracker = ExperimentTracker(enabled=False)
    config = {"learner": "MultiTLearner", "base_model": "logistic_regression", "params": {}, "cv_net_value_mean": 150.0}
    Trainer(config, tracker=tracker).train(df=df)
    metrics = tracker.history[0]["metrics"]
    assert metrics["n_train"] == len(df) and metrics["cv_net_value_mean"] == 150.0

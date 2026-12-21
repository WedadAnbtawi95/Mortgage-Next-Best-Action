"""Test storage integration and the training-to-scoring workflow without cloud access."""
import pandas as pd

from mortgage_nba.bigquery_io import SQL_DIR, BigQueryIO
from mortgage_nba.predict import Predictor
from mortgage_nba.train import ModelStore, Trainer


class FakeJob:
    def __init__(self, df=None):
        self.df = df

    def to_dataframe(self):
        return self.df

    def result(self):
        return self


class FakeClient:
    def __init__(self, df=None):
        self.df, self.queries, self.loads = df, [], []

    def query(self, sql):
        self.queries.append(sql)
        return FakeJob(self.df.copy())

    def load_table_from_dataframe(self, df, table, job_config=None):
        self.loads.append((table, len(df)))
        return FakeJob()


def test_read_table_uses_local_csv_without_project():
    bq = BigQueryIO()
    assert not bq.use_bigquery
    out = bq.read_table("new_month_normal")
    assert len(out) == 8000 and pd.api.types.is_string_dtype(out["employment_type"])


def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("GCP_PROJECT", "env-project")
    monkeypatch.setenv("BQ_DATASET", "env_dataset")
    bq = BigQueryIO()
    assert bq.use_bigquery and bq.table_id("t") == "env-project.env_dataset.t"
    assert BigQueryIO(project="other").table_id("t") == "other.env_dataset.t"


def test_read_table_and_sql_use_bigquery_with_project(df):
    client = FakeClient(df.head(10))
    bq = BigQueryIO(project="mock-project", dataset="nba", client=client)
    bq.read_table("mortgage_arrears")
    bq.run_query("customers_to_score", table="new_month_normal")
    assert "`mock-project.nba.mortgage_arrears`" in client.queries[0]
    assert "`mock-project.nba.new_month_normal`" in client.queries[1]


def test_write_table_locally(tmp_path):
    bq = BigQueryIO(output_dir=tmp_path)
    df = pd.DataFrame({"a": [1, 2]})
    bq.write_table(df, "recs")
    bq.write_table(df, "recs")
    assert len(pd.read_csv(tmp_path / "recs.csv")) == 4
    bq.write_table(df, "recs", mode="replace")
    assert len(pd.read_csv(tmp_path / "recs.csv")) == 2


def test_trainer_reads_config_file(tmp_path):
    path = tmp_path / "best.json"
    path.write_text('{"learner": "MultiSLearner", "base_model": "random_forest", "params": {"n_estimators": 20}}')
    trainer = Trainer.from_config_file(path)
    learner = trainer.build_learner()
    assert type(learner).__name__ == "MultiSLearner" and learner.base_model.params["n_estimators"] == 20
    assert Trainer.from_config_file(tmp_path / "missing.json").model_config["base_model"] == "catboost"


def test_train_save_load_and_score(df, tmp_path):
    trainer = Trainer({"learner": "MultiTLearner", "base_model": "logistic_regression", "params": {"C": 1.0}})
    bundle = trainer.train(df=df)
    path = ModelStore.save(bundle, tmp_path / "model.joblib")
    predictor = Predictor.from_path(path, bq=BigQueryIO(output_dir=tmp_path))

    batch = BigQueryIO().read_table("new_month_downturn").head(2000)
    recs, decision, report = predictor.score(batch)
    assert len(recs) == 2000
    assert {"customer_id", "recommended_action", "expected_value", "scored_at"} <= set(recs.columns)
    assert decision["decision"] in ("OK", "INVESTIGATE", "RETRAIN")
    assert set(report.feature) == set(bundle["features"])


def test_predictor_run_writes_results(df, tmp_path):
    bundle = Trainer({"learner": "MultiTLearner", "base_model": "logistic_regression"}).train(df=df)
    predictor = Predictor(bundle, bq=BigQueryIO(output_dir=tmp_path))
    decision = predictor.run("new_month_normal")
    assert decision["decision"] in ("OK", "INVESTIGATE", "RETRAIN")
    assert len(pd.read_csv(tmp_path / "recommendations.csv")) == 8000
    assert (tmp_path / "drift_reports.csv").exists()

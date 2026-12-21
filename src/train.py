"""Train the final model on all training data and save it.

To run it in terminal:
    python -m src.train
    python -m src.train --output gs://my-bucket/mortgage-nba/model.joblib

In code:
    trainer = Trainer.from_config_file("models/best_model.json")
    bundle = trainer.train()
    ModelStore.save(bundle, "models/model.joblib")

The model choice and hyperparameters come from models/best_model.json, which the notebook writes
after the model comparison and Hyperopt tuning. The saved bundle also holds a reference sample of
the training data, which the Predictor uses for the drift check.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from mortgage_nba.bigquery_io import BigQueryIO
from mortgage_nba.data_preprocessing import FEATURES, DataPreprocessor
from mortgage_nba.experiments import ExperimentTracker
from mortgage_nba.model import LEARNERS, BaseModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "models" / "best_model.json"
DEFAULT_OUTPUT = ROOT / "models" / "model.joblib"


class ModelStore:
    """Persist model bundles locally or in Google Cloud Storage."""

    @staticmethod
    def _split_gcs(path: str) -> tuple[str, str]:
        bucket_name, blob_name = str(path)[5:].split("/", 1)
        return bucket_name, blob_name

    @classmethod
    def save(cls, bundle: dict, path) -> str:
        if not str(path).startswith("gs://"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, path)
            return str(path)

        from google.cloud import storage
        bucket_name, blob_name = cls._split_gcs(path)
        with tempfile.NamedTemporaryFile(suffix=".joblib") as tmp:
            joblib.dump(bundle, tmp.name)
            storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(tmp.name)
        return str(path)

    @classmethod
    def load(cls, path) -> dict:
        if not str(path).startswith("gs://"):
            return joblib.load(path)

        from google.cloud import storage
        bucket_name, blob_name = cls._split_gcs(path)
        with tempfile.NamedTemporaryFile(suffix=".joblib") as tmp:
            storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(tmp.name)
            return joblib.load(tmp.name)


class Trainer:
    DEFAULT_MODEL = {"learner": "MultiTLearner", "base_model": "catboost", "params": {}}

    def __init__(self, model_config: dict | None = None, bq: BigQueryIO | None = None,
                 reference_size: int = 10_000, tracker: ExperimentTracker | None = None):
        self.model_config = model_config or dict(self.DEFAULT_MODEL)
        self.bq = bq or BigQueryIO()
        self.reference_size = reference_size
        self.tracker = tracker or ExperimentTracker()

    @classmethod
    def from_config_file(cls, path=DEFAULT_CONFIG, **kwargs) -> "Trainer":
        path = Path(path)
        if path.exists():
            return cls(json.loads(path.read_text()), **kwargs)
        print(f"{path} not found, using the default: MultiTLearner + catboost")
        return cls(None, **kwargs)

    def load_training_data(self) -> pd.DataFrame:
        if self.bq.use_bigquery:
            return DataPreprocessor.prepare(self.bq.run_query("training_data"))
        return DataPreprocessor.prepare(self.bq.read_table("mortgage_arrears"))

    def build_learner(self):
        learner_cls = LEARNERS[self.model_config["learner"]]
        base_model = BaseModel(self.model_config["base_model"], **self.model_config.get("params", {}))
        return learner_cls(base_model)

    def train(self, df: pd.DataFrame | None = None) -> dict:
        df = self.load_training_data() if df is None else df
        config = self.model_config
        params = {"stage": "train", "learner": config["learner"], "model": config["base_model"],
                  **config.get("params", {})}
        with self.tracker.run(f"train-{config['learner']}-{config['base_model']}", params=params):
            learner = self.build_learner().fit(df[FEATURES], df["action"], df["cured"])
            metrics = {"n_train": len(df), "train_cure_rate": df["cured"].mean()}
            if "cv_net_value_mean" in config:
                metrics["cv_net_value_mean"] = config["cv_net_value_mean"]
            self.tracker.log_metrics(metrics)
        reference = df[FEATURES].sample(min(self.reference_size, len(df)), random_state=0)
        return {
            "learner": learner,
            "features": FEATURES,
            "config": self.model_config,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_train": len(df),
            "reference": reference,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    trainer = Trainer.from_config_file(args.config)
    config = trainer.model_config
    print(f"Training {config['learner']} + {config['base_model']} with {config.get('params', {})}")
    bundle = trainer.train()
    where = ModelStore.save(bundle, args.output)
    print(f"Trained on {bundle['n_train']} customers, saved to {where}")


if __name__ == "__main__":
    main()
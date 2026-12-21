import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from mortgage_nba.data_preprocessing import DataPreprocessor  # noqa: E402

DATA = ROOT / "data"


@pytest.fixture(scope="session")
def df():
    raw = DataPreprocessor.load_data(DATA / "mortgage_arrears.csv").sample(6000, random_state=1)
    return DataPreprocessor.prepare(raw)


@pytest.fixture(scope="session")
def truth():
    return DataPreprocessor.load_ground_truth(DATA / "ground_truth.csv")


@pytest.fixture(autouse=True)
def no_gcp(monkeypatch):
    """Tests run locally, even if GCP_PROJECT is set."""
    monkeypatch.delenv("GCP_PROJECT", raising=False)

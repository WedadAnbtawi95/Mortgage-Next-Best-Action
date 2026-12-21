from pathlib import Path

import numpy as np
import pandas as pd

from mortgage_nba.data_preprocessing import DataPreprocessor
from mortgage_nba.monitoring import DriftMonitor

DATA = Path(__file__).resolve().parents[1] / "data"


def month(name, n=None):
    df = DataPreprocessor.load_data(DATA / f"{name}.csv")
    return DataPreprocessor.prepare(df.sample(n, random_state=0) if n else df)


def test_psi_zero_for_same_data_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert DriftMonitor.psi_numeric(a, a) < 0.001
    assert DriftMonitor.psi_numeric(a, pd.Series(rng.normal(1, 1, 5000))) > 0.25
    assert DriftMonitor.psi_categorical(pd.Series(list("aab") * 100), pd.Series(list("abb") * 100)) > 0.1


def test_normal_month_ok_downturn_retrains():
    ref = month("mortgage_arrears", 8000)
    monitor = DriftMonitor(ref)
    assert monitor.check(month("new_month_normal"))["decision"] == "OK"
    result = monitor.check(month("new_month_downturn"), reference_outcomes=ref)
    assert result["decision"] == "RETRAIN"
    assert result["performance"] is not None and len(result["report"]) == len(monitor.features)


def test_missing_value_jump_asks_to_investigate():
    ref = month("mortgage_arrears", 4000)
    broken = ref.copy()
    broken.loc[broken.sample(frac=0.3, random_state=1).index, "income_change_pct"] = np.nan
    result = DriftMonitor(ref).check(broken)
    assert result["decision"] in ("INVESTIGATE", "RETRAIN")
    assert any("Missing values" in r for r in result["check_reasons"])


def test_prediction_drift_on_action_mix():
    monitor = DriftMonitor(pd.DataFrame({"x": [1, 2]}), features=["x"])
    ref = pd.Series(["app_notification"] * 80 + ["phone_call"] * 20)
    now = pd.Series(["app_notification"] * 40 + ["phone_call"] * 60)
    assert monitor.prediction_drift(ref, now)["status"] == "alert"

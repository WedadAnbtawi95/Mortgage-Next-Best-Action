"""Log experiment runs to Vertex AI Experiments."""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone


class ExperimentTracker:
    """Log run parameters and metrics to Vertex AI Experiments.

    Tracking is off unless VERTEX_EXPERIMENTS=1 and GCP_PROJECT are set.
    """

    def __init__(self, experiment: str = "mortgage-nba", project: str | None = None,
                 location: str | None = None, enabled: bool | None = None):
        self.experiment = experiment
        self.project = project or os.getenv("GCP_PROJECT")
        self.location = location or os.getenv("VERTEX_LOCATION", "europe-west4")
        if enabled is None:
            enabled = os.getenv("VERTEX_EXPERIMENTS") == "1"
        self.enabled = bool(enabled and self.project)
        self.history: list[dict] = []
        self._current: dict | None = None
        self._sdk = None

    @property
    def sdk(self):
        """Import and initialise the Vertex AI SDK."""
        if self._sdk is None:
            from google.cloud import aiplatform
            aiplatform.init(project=self.project, location=self.location, experiment=self.experiment)
            self._sdk = aiplatform
        return self._sdk

    @contextmanager
    def run(self, name: str, params: dict | None = None):
        """Open a run, log optional parameters and close the run when the block ends."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        # Run names must be unique within the experiment and use lowercase letters and hyphens
        run_name = f"{name}-{stamp}".lower().replace("_", "-")
        self._current = {"run": run_name, "params": {}, "metrics": {}}
        if self.enabled:
            self.sdk.start_run(run=run_name)
        try:
            if params:
                self.log_params(params)
            yield self
        finally:
            if self.enabled:
                self.sdk.end_run()
            self.history.append(self._current)
            self._current = None

    def log_params(self, params: dict) -> None:
        params = {key: value if isinstance(value, (int, float, str)) else str(value) for key, value in params.items()}
        self._current["params"].update(params)
        if self.enabled:
            self.sdk.log_params(params)

    def log_metrics(self, metrics: dict) -> None:
        metrics = {key: float(value) for key, value in metrics.items()}
        self._current["metrics"].update(metrics)
        if self.enabled:
            self.sdk.log_metrics(metrics)

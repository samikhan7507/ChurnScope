"""Loads the ACTIVE model from the registry; thread-safe hot reload after promote / rollback."""
from __future__ import annotations

import json
import logging
import os
import threading

import sklearn

from churnscope import resolve
from churnscope.predict import ChurnModel
from churnscope.registry import Registry

log = logging.getLogger(__name__)


class ModelStore:
    def __init__(self, config: dict):
        self.config = config
        self.registry = Registry(resolve(config["paths"]["registry"]))
        self._lock = threading.Lock()
        self.model: ChurnModel | None = None
        self.run: dict | None = None
        self.report: dict | None = None
        self.error: str | None = None
        self._seen = None

    def _registry_stamp(self):
        try:
            return os.stat(self.registry.path).st_mtime_ns
        except OSError:
            return None

    def refresh_if_changed(self) -> None:
        """Cheap per-request check so every gunicorn worker follows promote / rollback / retrain."""
        stamp = self._registry_stamp()
        if stamp != self._seen:
            self.load()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        """(Re)load the active run. Returns True when a model is serving."""
        self._seen = self._registry_stamp()
        run = self.registry.active()
        if run is None:
            self.error = "No active model. Run: python -m churnscope.train"
            log.warning(self.error)
            return False
        base = resolve(self.config["paths"]["model_dir"]) / run["run_id"]
        try:
            model = ChurnModel.load(base / "model.joblib")
            report = json.loads((base / "report.json").read_text())
        except Exception as exc:  # corrupt file, sklearn version mismatch, missing file ...
            self.error = f"Could not load model {run['run_id']}: {exc}. Retrain with: python -m churnscope.train"
            log.error(self.error)
            return False
        trained_with = model.metadata.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            log.warning("Model trained with scikit-learn %s, running %s", trained_with, sklearn.__version__)
        with self._lock:
            self.model, self.run, self.report, self.error = model, run, report, None
        log.info("Serving model %s (%s)", run["run_id"], report["data_source"])
        return True

    def info(self) -> dict:
        if not self.ready:
            return {"ready": False, "error": self.error}
        r = self.report
        return {
            "ready": True, "run_id": self.run["run_id"], "algorithm": r["selected_model"],
            "data_source": r["data_source"], "warning": r.get("warning"),
            "threshold": r["threshold"]["value"], "threshold_strategy": r["threshold"]["strategy"],
            "trained_at": self.model.metadata.get("trained_at"),
        }

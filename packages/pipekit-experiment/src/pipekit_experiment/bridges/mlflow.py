"""MLflow adapter — an `ExperimentTracker` and `MetricWriter` over MLflow.

`MLflowTracker` logs a run to an MLflow tracking server through
``mlflow.MlflowClient``, so a training loop logs to MLflow without
pipekit code importing MLflow. Every run is tagged with what links it to
the rest of the stack:

- ``pipekit.pipeline_hash`` — the pipeline's content hash
  (`pipekit_ops.pipeline_hash`), from ``config["pipeline_hash"]`` at
  `MLflowTracker.start_run` or from ``Run.pipeline_hash`` at
  `MLflowTracker.end_run`, whichever is known.
- ``pipekit.provenance`` — the JSON of `pipekit_experiment.provenance`.

``Run.run_id`` is the MLflow run id, so an operational record can keep it.

The module imports without MLflow; constructing `MLflowTracker` raises an
`ImportError` naming the ``pipekit-experiment[mlflow]`` extra.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pipekit_experiment.protocols import MetricWriter
from pipekit_experiment.provenance import provenance
from pipekit_experiment.run import Run, RunStatus


__all__ = ["MLflowTracker"]

#: MLflow's limit on metrics in one ``log_batch`` call.
MAX_METRICS_PER_BATCH = 1000
#: MLflow's limit on params in one ``log_batch`` call.
MAX_PARAMS_PER_BATCH = 100
#: MLflow's limit on the length of a parameter value, in characters.
MAX_PARAM_LENGTH = 6000

#: ``end_run`` statuses that mean the run finished.
_DONE = ("ok", "succeeded", "completed")


class MLflowTracker:
    """`ExperimentTracker` and `MetricWriter` over an MLflow tracking server.

    Args:
        experiment: The MLflow experiment's name; created if missing.
        tracking_uri: The tracking server (``"http://mlflow:5000"``,
            ``"sqlite:///mlflow.db"``, …); ``None`` uses MLflow's default
            (``MLFLOW_TRACKING_URI``).
        tags: Tags written on every run, beside the ``pipekit.*`` ones.
        packages: The distributions whose versions the
            ``pipekit.provenance`` tag records.
        repo: A directory inside the git checkout of the run's code, for
            the commit in ``pipekit.provenance``; ``None`` records none.

    Raises:
        ImportError: MLflow is not installed.

    Example::

        tracker = MLflowTracker(experiment="plumenet", tracking_uri=uri)
        run = tracker.start_run("plumenet-v7", {"pipeline_hash": h, "lr": 3e-4})
        for step, metrics in enumerate(training):
            tracker.log_metrics(run, metrics, step)
        tracker.end_run(run, "ok")
        run.run_id  # the MLflow run id
    """

    def __init__(
        self,
        *,
        experiment: str,
        tracking_uri: str | None = None,
        tags: Mapping[str, str] | None = None,
        packages: Sequence[str] = ("pipekit-ops", "pipekit-experiment"),
        repo: str | Path | None = None,
    ) -> None:
        try:
            from mlflow import MlflowClient  # ty: ignore[unresolved-import]
        except ImportError as e:
            raise ImportError(
                "MLflowTracker requires MLflow. Install with "
                "`pip install pipekit-experiment[mlflow]`."
            ) from e
        self.experiment = experiment
        self.tracking_uri = tracking_uri
        self.tags = dict(tags) if tags else {}
        self.packages = tuple(packages)
        self.repo = repo
        self._client = MlflowClient(tracking_uri=tracking_uri)
        found = self._client.get_experiment_by_name(experiment)
        self._experiment_id = (
            found.experiment_id
            if found is not None
            else self._client.create_experiment(experiment)
        )
        self._artifact_uris: dict[str, str] = {}

    # -- ExperimentTracker ------------------------------------------------

    def start_run(self, name: str, config: dict[str, Any]) -> Run:
        """Open an MLflow run named ``name`` and log ``config`` as its params.

        Nested dicts are flattened to dotted keys, and two entries that
        flatten to the same key raise ``ValueError`` before the run is
        created. A value longer than
        MLflow's 6,000-character limit is written to the ``config.json``
        artifact instead, and its key is listed in the
        ``pipekit.truncated_params`` tag.

        Args:
            name: The MLflow run name.
            config: The run's parameters; ``config["pipeline_hash"]``, if
                given, becomes ``Run.pipeline_hash`` and the
                ``pipekit.pipeline_hash`` tag.

        Returns:
            The `Run`, with the MLflow run id as ``run_id``.

        Raises:
            ValueError: Two config entries flatten to the same param key.
        """
        params = _flatten(config)
        pipeline_hash = str(config.get("pipeline_hash", ""))
        tags = {
            **self.tags,
            "pipekit.provenance": json.dumps(
                provenance(self.packages, repo=self.repo), sort_keys=True
            ),
        }
        if pipeline_hash:
            tags["pipekit.pipeline_hash"] = pipeline_hash
        created = self._client.create_run(self._experiment_id, run_name=name, tags=tags)
        run_id = created.info.run_id
        self._artifact_uris[run_id] = created.info.artifact_uri
        self._log_params(run_id, params)
        return Run(run_id=run_id, pipeline_hash=pipeline_hash, config=dict(config))

    def log_metrics(self, run: Run, metrics: dict[str, float], step: int) -> None:
        """Log ``metrics`` at ``step``, in batches of at most 1,000.

        A value that is not finite is logged as NaN, never dropped, so a
        diverging run stays visible. ``run.metrics`` keeps the latest values.
        """
        from mlflow.entities import Metric  # ty: ignore[unresolved-import]

        timestamp = int(time.time() * 1000)
        values = {key: _finite_or_nan(value) for key, value in metrics.items()}
        entries = [
            Metric(key, value, timestamp, int(step)) for key, value in values.items()
        ]
        for batch in _chunks(entries, MAX_METRICS_PER_BATCH):
            self._client.log_batch(run.run_id, metrics=batch)
        run.metrics.update(values)

    def log_artifact(self, run: Run, path: str, name: str) -> None:
        """Attach the file at ``path`` to ``run`` as the artifact ``name``.

        ``name`` may hold ``/`` to put the file in an artifact directory
        (``"plots/loss.png"``). ``run.artifacts[name]`` is its URI.
        """
        target = PurePosixPath(name)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / target.name
            shutil.copyfile(path, copy)
            folder = str(target.parent)
            self._client.log_artifact(
                run.run_id, str(copy), artifact_path=None if folder == "." else folder
            )
        base = self._artifact_uris.get(run.run_id)
        if base is None:
            base = self._client.get_run(run.run_id).info.artifact_uri
        run.artifacts[name] = f"{base.rstrip('/')}/{name}"

    def end_run(self, run: Run, status: str) -> None:
        """Close ``run``.

        ``"ok"``, ``"succeeded"`` and ``"completed"`` end the MLflow run as
        ``FINISHED`` and set ``run.status = "completed"``; ``"failed"``
        ends it as ``FAILED``; anything else (``"cancelled"``, …) ends it as
        ``KILLED``. Both set ``run.status = "failed"``, since `Run` has no
        status for a run that was stopped. ``run.pipeline_hash``, if set by
        now, is written as the ``pipekit.pipeline_hash`` tag, so a hash
        known only after training (the trained model's) is recorded.
        """
        if run.pipeline_hash:
            self._client.set_tag(run.run_id, "pipekit.pipeline_hash", run.pipeline_hash)
        mlflow_status, run_status = _status(status)
        self._client.set_terminated(run.run_id, status=mlflow_status)
        run.status = run_status
        run.ended_at = datetime.now(UTC)

    # -- MetricWriter ------------------------------------------------------

    def writer(self, run: Run) -> MetricWriter:
        """A `MetricWriter` that logs each step's metrics to ``run``.

        Its ``close`` does not end the run; `end_run` does.
        """
        return _MLflowWriter(self, run)

    # -- helpers -----------------------------------------------------------

    def _log_params(self, run_id: str, params: dict[str, Any]) -> None:
        """Log ``params``; write the ones over MLflow's limit to ``config.json``."""
        from mlflow.entities import Param  # ty: ignore[unresolved-import]

        short: list[Any] = []
        long: dict[str, Any] = {}
        for key, value in params.items():
            text = value if isinstance(value, str) else json.dumps(value, default=repr)
            if len(text) > MAX_PARAM_LENGTH:
                long[key] = value
            else:
                short.append(Param(key, text))
        for batch in _chunks(short, MAX_PARAMS_PER_BATCH):
            self._client.log_batch(run_id, params=batch)
        if long:
            self._client.log_dict(
                run_id, json.loads(json.dumps(long, default=repr)), "config.json"
            )
            self._client.set_tag(
                run_id, "pipekit.truncated_params", json.dumps(sorted(long))
            )


class _MLflowWriter:
    """The `MetricWriter` of one MLflow run (`MLflowTracker.writer`)."""

    def __init__(self, tracker: MLflowTracker, run: Run) -> None:
        self._tracker = tracker
        self._run = run

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Log ``metrics`` at ``step`` to the run."""
        self._tracker.log_metrics(self._run, dict(metrics), step)

    def close(self) -> None:
        """Nothing to release: every ``write`` reached MLflow already."""


def _flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested dicts as one dict with dotted keys.

    Raises:
        ValueError: Two entries flatten to the same key, such as
            ``"optimizer.lr"`` beside ``{"optimizer": {"lr": …}}``.
    """
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            entries = _flatten(value, f"{name}.")
        else:
            entries = {name: value}
        for flat_key, flat_value in entries.items():
            if flat_key in flat:
                raise ValueError(
                    f"MLflowTracker: config has two entries for the param "
                    f"{flat_key!r} once nested dicts are flattened to dotted "
                    "keys. Rename one of them."
                )
            flat[flat_key] = flat_value
    return flat


def _finite_or_nan(value: float) -> float:
    """``value`` as a float, with infinities as NaN."""
    number = float(value)
    return number if math.isfinite(number) else math.nan


def _chunks(items: list[Any], size: int) -> Iterator[list[Any]]:
    """Consecutive slices of ``items`` of at most ``size``."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _status(status: str) -> tuple[str, RunStatus]:
    """The MLflow status and the `Run` status of an ``end_run`` status."""
    if status in _DONE:
        return "FINISHED", "completed"
    if status == "failed":
        return "FAILED", "failed"
    return "KILLED", "failed"

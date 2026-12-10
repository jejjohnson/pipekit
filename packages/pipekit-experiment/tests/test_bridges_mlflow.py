"""Tests for `pipekit_experiment.bridges.mlflow` (#430).

They log to a sqlite tracking store in a temporary directory, shared by the
module because creating its tables takes a few seconds. MLflow's file store
refuses to open in MLflow 3, so it is not used. Skipped without MLflow; CI
installs it with the ``experiment-extras`` group.
"""

from __future__ import annotations

import builtins
import json
import math
import sys

import pipekit_experiment.bridges
import pytest
from pipekit_experiment import ExperimentTracker, MetricWriter
from pipekit_experiment.bridges import mlflow as bridge


@pytest.fixture(scope="module")
def tracking_uri(tmp_path_factory):
    pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    return f"sqlite:///{tmp_path_factory.mktemp('mlflow') / 'mlflow.db'}"


@pytest.fixture(scope="module")
def client(tracking_uri):
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=tracking_uri)


@pytest.fixture(scope="module")
def tracker(tracking_uri, client, tmp_path_factory):
    # A sqlite store keeps artifacts under ./mlruns unless the experiment
    # names a place, so the tracker finds one made with a temporary one.
    artifacts = tmp_path_factory.mktemp("artifacts").as_uri()
    client.create_experiment("pipekit-tests", artifact_location=artifacts)
    return bridge.MLflowTracker(
        experiment="pipekit-tests", tracking_uri=tracking_uri, tags={"team": "plumes"}
    )


def test_tracker_and_writer_satisfy_the_protocols(tracker):
    run = tracker.start_run("protocols", {})
    assert isinstance(tracker, ExperimentTracker)
    assert isinstance(tracker.writer(run), MetricWriter)
    tracker.end_run(run, "ok")


def test_a_run_reads_back_from_mlflow(tracker, client):
    h = "a" * 64
    run = tracker.start_run(
        "plumenet-v7", {"pipeline_hash": h, "lr": 3e-4, "model": {"width": 32}}
    )
    for step in range(3):
        tracker.log_metrics(run, {"loss": 1.0 / (step + 1)}, step)
    tracker.end_run(run, "ok")

    got = client.get_run(run.run_id)
    assert got.info.run_name == "plumenet-v7"
    assert got.info.status == "FINISHED"
    assert got.data.params == {"pipeline_hash": h, "lr": "0.0003", "model.width": "32"}
    history = client.get_metric_history(run.run_id, "loss")
    assert [(m.step, m.value) for m in history] == [(0, 1.0), (1, 0.5), (2, 1 / 3)]
    assert got.data.tags["pipekit.pipeline_hash"] == h
    assert got.data.tags["team"] == "plumes"
    recorded = json.loads(got.data.tags["pipekit.provenance"])
    assert set(recorded["packages"]) == {"pipekit-ops", "pipekit-experiment"}
    assert run.pipeline_hash == h
    assert run.status == "completed"
    assert run.ended_at is not None
    assert run.metrics == {"loss": 1 / 3}


def test_the_hash_can_be_known_only_at_the_end(tracker, client):
    run = tracker.start_run("trained", {"lr": 1e-3})
    assert "pipekit.pipeline_hash" not in client.get_run(run.run_id).data.tags
    run.pipeline_hash = "b" * 64
    tracker.end_run(run, "succeeded")
    assert client.get_run(run.run_id).data.tags["pipekit.pipeline_hash"] == "b" * 64


def test_2500_metrics_land_in_3_batches(tracker, client, monkeypatch):
    run = tracker.start_run("wide", {})
    sizes: list[int] = []
    log_batch = tracker._client.log_batch

    def counting(run_id, metrics=(), **kwargs):
        sizes.append(len(metrics))
        return log_batch(run_id, metrics=metrics, **kwargs)

    monkeypatch.setattr(tracker._client, "log_batch", counting)
    tracker.log_metrics(run, {f"m{i}": float(i) for i in range(2500)}, step=0)
    assert sizes == [1000, 1000, 500]
    assert len(client.get_run(run.run_id).data.metrics) == 2500
    tracker.end_run(run, "ok")


def test_metrics_that_are_not_finite_are_logged_as_nan(tracker, client):
    run = tracker.start_run("diverging", {})
    tracker.log_metrics(run, {"loss": math.inf, "grad": math.nan}, step=4)
    metrics = client.get_run(run.run_id).data.metrics
    assert math.isnan(metrics["loss"]) and math.isnan(metrics["grad"])
    tracker.end_run(run, "failed")


def test_a_long_param_goes_to_config_json(tracker, client, tmp_path):
    long = "x" * 10_000
    run = tracker.start_run("long", {"table": long, "lr": 0.1})
    got = client.get_run(run.run_id)
    assert "table" not in got.data.params
    assert got.data.params["lr"] == "0.1"
    assert json.loads(got.data.tags["pipekit.truncated_params"]) == ["table"]
    path = client.download_artifacts(run.run_id, "config.json", str(tmp_path))
    with open(path) as f:
        assert json.load(f) == {"table": long}
    tracker.end_run(run, "ok")


@pytest.mark.parametrize(
    "config",
    [
        {"optimizer.lr": 0.001, "optimizer": {"lr": 0.01}},
        {"optimizer": {"lr": 0.01}, "optimizer.lr": 0.001},
    ],
)
def test_keys_that_flatten_alike_are_refused(tracker, client, config):
    before = len(client.search_runs([tracker._experiment_id], max_results=1000))
    with pytest.raises(ValueError, match=r"'optimizer\.lr'"):
        tracker.start_run("ambiguous", config)
    after = len(client.search_runs([tracker._experiment_id], max_results=1000))
    assert after == before


@pytest.mark.parametrize(
    ("status", "mlflow_status", "run_status"),
    [
        ("ok", "FINISHED", "completed"),
        ("succeeded", "FINISHED", "completed"),
        ("completed", "FINISHED", "completed"),
        ("failed", "FAILED", "failed"),
        ("cancelled", "KILLED", "failed"),
    ],
)
def test_status_mapping(tracker, client, status, mlflow_status, run_status):
    run = tracker.start_run(f"status-{status}", {})
    tracker.end_run(run, status)
    assert client.get_run(run.run_id).info.status == mlflow_status
    assert run.status == run_status


def test_the_writer_logs_to_its_run(tracker, client):
    run = tracker.start_run("writer", {})
    writer = tracker.writer(run)
    writer.write(0, {"loss": 2.0})
    writer.write(1, {"loss": 1.0})
    writer.close()
    history = client.get_metric_history(run.run_id, "loss")
    assert [(m.step, m.value) for m in history] == [(0, 2.0), (1, 1.0)]
    tracker.end_run(run, "ok")


def test_an_artifact_is_stored_under_its_name(tracker, client, tmp_path):
    source = tmp_path / "curve.csv"
    source.write_text("step,loss\n0,1.0\n")
    run = tracker.start_run("artifacts", {})
    tracker.log_artifact(run, str(source), "plots/loss.csv")
    names = [a.path for a in client.list_artifacts(run.run_id, "plots")]
    assert names == ["plots/loss.csv"]
    assert run.artifacts["plots/loss.csv"].endswith("/plots/loss.csv")
    tracker.end_run(run, "ok")


def test_the_module_imports_without_mlflow_and_construction_names_the_extra(
    monkeypatch,
):
    real_import = builtins.__import__

    def no_mlflow(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise ImportError("No module named 'mlflow'")
        return real_import(name, *args, **kwargs)

    for name in [n for n in sys.modules if n == "mlflow" or n.startswith("mlflow.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "pipekit_experiment.bridges.mlflow")
    # the re-import rebinds the package attribute; restore it afterwards
    monkeypatch.setattr(pipekit_experiment.bridges, "mlflow", bridge)
    monkeypatch.setattr(builtins, "__import__", no_mlflow)
    import pipekit_experiment.bridges.mlflow as fresh

    with pytest.raises(ImportError, match=r"pipekit-experiment\[mlflow\]"):
        fresh.MLflowTracker(experiment="x")

"""Tests for `JSONLWriter` and `FanoutWriter` of `pipekit_experiment`."""

from __future__ import annotations

import json
from pathlib import Path

import pipekit_experiment.writers as writers_module
import pytest
from pipekit_experiment import FanoutWriter, JSONLWriter, MetricWriter


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_jsonl_writer_appends_records(tmp_path):
    path = tmp_path / "metrics.jsonl"
    writer = JSONLWriter(path=path, flush_every=1)
    writer.write(0, {"loss": 1.0})
    writer.write(1, {"loss": 0.5, "acc": 0.9})
    writer.close()

    records = _read_jsonl(path)
    assert [r["step"] for r in records] == [0, 1]
    assert records[0]["metrics"] == {"loss": 1.0}
    assert records[1]["metrics"] == {"loss": 0.5, "acc": 0.9}
    assert "timestamp" in records[0]


def test_jsonl_writer_coerces_to_float(tmp_path):
    path = tmp_path / "metrics.jsonl"
    writer = JSONLWriter(path=path, flush_every=1)
    writer.write(0, {"int_metric": 7})
    writer.close()

    record = _read_jsonl(path)[0]
    assert record["metrics"]["int_metric"] == 7.0
    assert isinstance(record["metrics"]["int_metric"], float)


def test_jsonl_writer_creates_parent_dirs(tmp_path):
    path = tmp_path / "nested" / "dir" / "metrics.jsonl"
    writer = JSONLWriter(path=path, flush_every=1)
    writer.write(0, {"loss": 1.0})
    writer.close()
    assert path.exists()


def test_jsonl_writer_close_is_idempotent(tmp_path):
    writer = JSONLWriter(path=tmp_path / "metrics.jsonl", flush_every=1)
    writer.write(0, {"loss": 1.0})
    writer.close()
    writer.close()  # second close is a no-op


def test_jsonl_writer_flush_every_buffers_writes(tmp_path):
    """flush_every=2 means the user-space buffer is flushed every 2 writes."""
    path = tmp_path / "metrics.jsonl"
    writer = JSONLWriter(path=path, flush_every=2)
    writer.write(0, {"loss": 1.0})
    writer.write(1, {"loss": 0.5})  # this triggers the buffer flush
    # Each write goes through json.dumps + file.write immediately, so
    # both lines are visible from another reader once we've flushed.
    # We can't directly observe buffer state without low-level OS hooks;
    # the contract this test pins is "both records readable after
    # flush_every is reached".
    assert len(_read_jsonl(path)) == 2
    writer.close()


def test_jsonl_writer_fsync_on_flush_round_trip(tmp_path):
    """fsync_on_flush=True still produces correct on-disk content."""
    path = tmp_path / "metrics.jsonl"
    writer = JSONLWriter(path=path, flush_every=1, fsync_on_flush=True)
    writer.write(0, {"loss": 1.0})
    writer.close()
    assert _read_jsonl(path) == [
        _read_jsonl(path)[0]  # single record present, well-formed JSON
    ]


def test_jsonl_writer_runtime_state_not_in_repr(tmp_path):
    """_file and _writes_since_flush must not appear in repr / eq."""
    a = JSONLWriter(path=tmp_path / "a.jsonl", flush_every=1)
    b = JSONLWriter(path=tmp_path / "a.jsonl", flush_every=1)
    a.write(0, {"loss": 1.0})  # opens the file on `a`
    assert a == b  # runtime state doesn't participate in equality
    assert "_file" not in repr(a)
    assert "_writes_since_flush" not in repr(a)
    a.close()


def test_default_bytes_match_the_pipekit_train_writer(tmp_path, monkeypatch):
    """The expected bytes are what the pipekit-train writer wrote at be1b64a900."""
    monkeypatch.setattr(writers_module, "_now", lambda: "2025-01-02T03:04:05+00:00")
    path = tmp_path / "m.jsonl"
    writer = JSONLWriter(path)
    writer.write(0, {"loss": 1.0})
    writer.write(1, {"loss": 0.5, "n": 3})
    writer.write(2, {"loss": float("nan")})
    writer.close()
    stamp = '"timestamp": "2025-01-02T03:04:05+00:00"}\n'
    assert path.read_text() == (
        '{"step": 0, "metrics": {"loss": 1.0}, '
        + stamp
        + '{"step": 1, "metrics": {"loss": 0.5, "n": 3.0}, '
        + stamp
        + '{"step": 2, "metrics": {"loss": NaN}, '
        + stamp
    )


def test_flat_layout_with_null_nonfinite(tmp_path):
    path = tmp_path / "m.jsonl"
    writer = JSONLWriter(
        path, layout="flat", nonfinite="null", flush_every=1, timestamp=False
    )
    writer.write(1, {"t": 10.0, "cfl": float("nan")})
    writer.close()
    assert _read_jsonl(path) == [{"step": 1, "t": 10.0, "cfl": None}]


def test_null_output_parses_with_a_strict_parser(tmp_path):
    def strict(constant):
        raise ValueError(constant)

    path = tmp_path / "m.jsonl"
    for layout in ("nested", "flat"):
        writer = JSONLWriter(path, layout=layout, nonfinite="null", flush_every=1)
        writer.write(0, {"a": float("nan"), "b": float("inf"), "c": -float("inf")})
        writer.close()
    for line in path.read_text().splitlines():
        record = json.loads(line, parse_constant=strict)
        assert record["step"] == 0


def test_flush_every_one_is_visible_to_a_second_reader(tmp_path):
    path = tmp_path / "m.jsonl"
    writer = JSONLWriter(path, flush_every=1)
    for step in range(3):
        writer.write(step, {"loss": float(step)})
        assert len(_read_jsonl(path)) == step + 1
    writer.close()


def test_invalid_options_raise(tmp_path):
    with pytest.raises(ValueError):
        JSONLWriter(tmp_path / "m.jsonl", layout="wide")
    with pytest.raises(ValueError):
        JSONLWriter(tmp_path / "m.jsonl", nonfinite="drop")


class _Recorder:
    def __init__(self, log, name):
        self.log, self.name, self.closed = log, name, False

    def write(self, step, metrics):
        self.log.append((self.name, step, dict(metrics)))

    def close(self):
        self.closed = True


def test_fanout_hands_every_step_to_each_writer_in_order():
    log: list = []
    a, b = _Recorder(log, "a"), _Recorder(log, "b")
    fan = FanoutWriter([a, b])
    fan.write(0, {"x": 1.0})
    fan.write(1, {"x": 2.0})
    assert log == [
        ("a", 0, {"x": 1.0}),
        ("b", 0, {"x": 1.0}),
        ("a", 1, {"x": 2.0}),
        ("b", 1, {"x": 2.0}),
    ]
    fan.close()
    assert a.closed and b.closed


def test_fanout_closes_the_rest_when_one_close_raises():
    class Bad(_Recorder):
        def close(self):
            raise RuntimeError("bad")

    good = _Recorder([], "g")
    with pytest.raises(RuntimeError):
        FanoutWriter([Bad([], "b"), good]).close()
    assert good.closed


def test_both_classes_satisfy_metric_writer(tmp_path):
    assert isinstance(JSONLWriter(tmp_path / "m.jsonl"), MetricWriter)
    assert isinstance(FanoutWriter([]), MetricWriter)

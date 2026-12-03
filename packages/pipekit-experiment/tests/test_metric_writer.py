"""Structural checks for the `MetricWriter` protocol of `pipekit_experiment`."""

from __future__ import annotations

from collections.abc import Mapping

from pipekit_experiment import MetricWriter


class _ListWriter:
    """A writer that keeps every step in a list."""

    def __init__(self) -> None:
        self.lines: list[tuple[int, dict[str, float]]] = []

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        self.lines.append((step, dict(metrics)))

    def close(self) -> None: ...


class _NoClose:
    def write(self, step: int, metrics: Mapping[str, float]) -> None: ...


def test_plain_class_satisfies_metric_writer():
    assert isinstance(_ListWriter(), MetricWriter)


def test_writer_without_close_does_not_satisfy_metric_writer():
    assert not isinstance(_NoClose(), MetricWriter)

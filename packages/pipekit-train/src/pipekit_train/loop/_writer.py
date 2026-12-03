"""The default JSON Lines metric writer, and the protocol it follows.

`MetricWriter` is the carrier-agnostic seam where per-step metrics
land when no `ExperimentTracker` is attached. `MetricWriter` and `JSONLWriter`
live in pipekit-experiment, so that one writer serves this loop and
sesmax-experiment's run record; both are re-exported here.
`JSONLWriter` is the default; W&B, TensorBoard, and other writers are
user-supplied per ``docs/design/examples/integration.md``.
"""

from __future__ import annotations

from pipekit_experiment.protocols import MetricWriter
from pipekit_experiment.writers import JSONLWriter


__all__ = ["JSONLWriter", "MetricWriter"]

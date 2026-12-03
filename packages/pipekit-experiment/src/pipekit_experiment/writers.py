"""Metric writers that implement the `MetricWriter` protocol.

`JSONLWriter` appends one JSON line per step and can be read while a run goes.
`FanoutWriter` hands each step to several writers. Both use the standard
library only.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pipekit_experiment.protocols import MetricWriter


__all__ = ["FanoutWriter", "JSONLWriter"]


def _now() -> str:
    """The current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


@dataclass
class JSONLWriter:
    """Append-only JSON Lines metric writer.

    With the defaults each ``write`` appends one line of the form::

        {"step": int, "metrics": {name: float, ...}, "timestamp": iso8601}

    ``layout="flat"`` writes ``{"step": int, name: float, ...}`` instead, so a
    metric named ``"step"`` or ``"timestamp"`` would shadow the field of that
    name. By default a number that is not finite is written as Python's
    ``json`` writes it (``NaN``, ``Infinity``, ``-Infinity``), which strict JSON
    parsers reject; ``nonfinite="null"`` writes ``null`` instead, so every line
    is valid JSON.

    The file is opened lazily on the first ``write`` in append mode. Lines are
    written into Python's text-IO buffer immediately and that buffer is flushed
    to the OS every ``flush_every`` writes (``flush_every=1`` lets a second
    reader see each line before the next ``write``); flushing does not
    guarantee durability against a kernel crash or power loss. Set
    ``fsync_on_flush=True`` to also call ``os.fsync`` on each flush.

    Args:
        path: Output file path. Parent directories are created on first write.
        flush_every: Number of writes between explicit ``flush()`` calls.
        fsync_on_flush: Call ``os.fsync`` on each flush as well.
        layout: ``"nested"`` keeps the metrics under a ``"metrics"`` key;
            ``"flat"`` puts them beside ``"step"``.
        nonfinite: ``"literal"`` writes ``NaN`` and ``Infinity``; ``"null"``
            writes ``null`` for NaN and plus or minus infinity.
        timestamp: Add an ISO 8601 ``"timestamp"`` field to each line.

    Examples:
        >>> import json, tempfile
        >>> from pathlib import Path
        >>> root = Path(tempfile.mkdtemp())
        >>> nested = JSONLWriter(root / "a.jsonl", timestamp=False)
        >>> nested.write(1, {"loss": 0.5})
        >>> nested.close()
        >>> (root / "a.jsonl").read_text()
        '{"step": 1, "metrics": {"loss": 0.5}}\\n'
        >>> flat = JSONLWriter(
        ...     root / "b.jsonl", layout="flat", nonfinite="null", timestamp=False
        ... )
        >>> flat.write(1, {"t": 10.0, "cfl": float("nan")})
        >>> flat.close()
        >>> json.loads((root / "b.jsonl").read_text())
        {'step': 1, 't': 10.0, 'cfl': None}
    """

    path: str | Path
    flush_every: int = 100
    fsync_on_flush: bool = False
    layout: Literal["nested", "flat"] = "nested"
    nonfinite: Literal["literal", "null"] = "literal"
    timestamp: bool = True

    _file: Any = field(default=None, init=False, repr=False, compare=False)
    _writes_since_flush: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.layout not in ("nested", "flat"):
            raise ValueError(f"layout must be 'nested' or 'flat', got {self.layout!r}")
        if self.nonfinite not in ("literal", "null"):
            raise ValueError(
                f"nonfinite must be 'literal' or 'null', got {self.nonfinite!r}"
            )

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Append one record."""
        if self._file is None:
            path = Path(self.path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")
        values: dict[str, float | None] = {}
        for name, value in metrics.items():
            number = float(value)
            if self.nonfinite == "null" and not math.isfinite(number):
                values[name] = None
            else:
                values[name] = number
        record: dict[str, Any]
        if self.layout == "nested":
            record = {"step": int(step), "metrics": values}
        else:
            record = {"step": int(step), **values}
        if self.timestamp:
            record["timestamp"] = _now()
        self._file.write(
            json.dumps(record, allow_nan=self.nonfinite == "literal") + "\n"
        )
        self._writes_since_flush += 1
        if self._writes_since_flush >= self.flush_every:
            self._flush()
            self._writes_since_flush = 0

    def close(self) -> None:
        """Close the underlying file."""
        if self._file is not None:
            self._flush()
            self._file.close()
            self._file = None
            self._writes_since_flush = 0

    def _flush(self) -> None:
        """Flush the text-IO buffer and optionally fsync."""
        assert self._file is not None
        self._file.flush()
        if self.fsync_on_flush:
            os.fsync(self._file.fileno())


class FanoutWriter:
    """Hands each step to several writers, in order; ``close()`` closes each.

    Args:
        writers: The writers that receive every step.

    Examples:
        >>> class Show:
        ...     def write(self, step, metrics):
        ...         print("show", step, dict(metrics))
        ...     def close(self):
        ...         print("closed")
        >>> fan = FanoutWriter([Show(), Show()])
        >>> fan.write(3, {"loss": 1.0})
        show 3 {'loss': 1.0}
        show 3 {'loss': 1.0}
        >>> fan.close()
        closed
        closed
    """

    def __init__(self, writers: Sequence[MetricWriter]) -> None:
        self.writers = tuple(writers)

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Hand one step to every writer, in order."""
        for writer in self.writers:
            writer.write(step, metrics)

    def close(self) -> None:
        """Close every writer, even if one of them raises; re-raise the first error."""
        first: BaseException | None = None
        for writer in self.writers:
            try:
                writer.close()
            except Exception as error:
                first = first or error
        if first is not None:
            raise first

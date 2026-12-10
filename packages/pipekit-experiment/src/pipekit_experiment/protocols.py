"""Four protocols — `ExperimentTracker`, `MetricWriter`, `ModelRegistry`, `TagStore`.

The seam between pipekit pipelines and external orchestration tools.
Adapters (MLflow, W&B, DVC, Hydra, Metaflow) satisfy these protocols
structurally — no inheritance from pipekit-experiment is required.
`MetricWriter` is the one sink for the numbers of a loop's steps, used by
pipekit-train's `TrainingLoop` and by sesmax-experiment's run record.
`TagStore` is where a registry's tag names live, so promotion can stay with
whoever owns it (a database) while the bytes stay in the registry.

All four protocols are runtime-checkable.

See master plan Report 12, section 2.2.
"""

from __future__ import annotations

import builtins
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable


if TYPE_CHECKING:
    from pipekit_ops import Operator

    from pipekit_experiment.run import Run


@runtime_checkable
class ExperimentTracker(Protocol):
    """Log metrics, parameters, and artifacts from a training run.

    Implementations wrap external trackers — MLflow, W&B, ClearML,
    Neptune, ad-hoc CSV writers. Pipekit pipelines call these methods;
    the adapter translates to the tool's API.
    """

    def start_run(self, name: str, config: dict[str, Any]) -> Run:
        """Open a run named ``name`` with hyperparameters ``config``."""
        ...

    def log_metrics(self, run: Run, metrics: dict[str, float], step: int) -> None:
        """Record scalar ``metrics`` for ``run`` at global ``step``."""
        ...

    def log_artifact(self, run: Run, path: str, name: str) -> None:
        """Attach the file at ``path`` to ``run`` under ``name``."""
        ...

    def end_run(self, run: Run, status: str) -> None:
        """Close ``run`` with a final ``status`` (e.g. ``"ok"``/``"failed"``)."""
        ...


@runtime_checkable
class MetricWriter(Protocol):
    """Where the numbers of a loop's steps go: a file, a tracker, a list.

    A loop calls ``write`` once per logged step and ``close`` once when it
    ends. The protocol says only where the numbers go: the format of a line,
    what a number that is not finite becomes, and when buffered numbers reach
    their destination are each writer's to choose and document. A writer that
    must be readable while the loop runs flushes in ``write``.

    Implementations: ``pipekit_train.JSONLWriter``, a capturing list in tests,
    and adapters over an `ExperimentTracker` or any tool's own client.
    """

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Take the scalar ``metrics`` of global ``step``."""
        ...

    def close(self) -> None:
        """Release the destination; nothing more will be written."""
        ...


@runtime_checkable
class ModelRegistry(Protocol):
    """Store and retrieve trained models by content hash.

    Implementations: filesystem-backed, S3-backed, MLflow-registry-backed.
    The canonical identifier is the content hash; ``name`` is a
    mutable tag that resolves to a hash.
    """

    def store(
        self,
        model_op: Operator,
        *,
        name: str | None = None,
        tags: dict[str, Any] | None = None,
        weights: bytes | None = None,
    ) -> str:
        """Persist ``model_op`` (and optional weights). Return the hash."""

    def load(self, ref: str) -> Operator:
        """Resolve ``ref`` (hash or name) and return the rebuilt operator."""

    def load_weights(self, ref: str) -> bytes | None:
        """Return the raw weight bytes stored for ``ref``, or ``None``."""

    def list(self, *, tags: dict[str, Any] | None = None) -> builtins.list[str]:
        """Return content hashes, optionally filtered by tag values."""

    def tag(self, hash: str, name: str, *, force: bool = False) -> None:
        """Bind ``name`` to ``hash``. ``force=True`` allows re-tagging."""


@runtime_checkable
class TagStore(Protocol):
    """Where a model registry binds tag names to content hashes.

    The registries delegate `ModelRegistry.tag` and ``resolve_tag`` to a
    tag store and keep the bytes themselves. The default,
    `pipekit_experiment.FileTagStore`, writes the ``_tags/<name>`` files
    beside the models; an application whose promotion lives elsewhere (a
    database with an audit trail) passes its own store as ``tags=``.

    The registry validates ``name`` and ``hash`` and checks that it holds
    ``hash`` before it calls `set`, so a store never sees an unknown hash.
    """

    def set(self, name: str, hash: str, *, force: bool = False) -> None:
        """Bind ``name`` to ``hash``.

        Raises:
            FileExistsError: ``name`` is already bound and ``force`` is
                false.
        """
        ...

    def get(self, name: str) -> str:
        """Return the hash bound to ``name``.

        Raises:
            KeyError: ``name`` is not bound.
        """
        ...

    def names(self) -> builtins.list[str]:
        """Return every bound tag name, sorted."""
        ...

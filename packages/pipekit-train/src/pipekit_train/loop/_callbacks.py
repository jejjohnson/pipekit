"""Callback protocol + bundled callbacks.

The five-hook callback surface and three bundled callbacks
(`EarlyStopping`, `Checkpoint`, `LogToExperiment`) per
``docs/design/api/components.md``.

The Callback Protocol is intentionally **not** ``@runtime_checkable``:
structural ``isinstance`` would reject partial implementations (a
metric-logger that only cares about ``on_step_end``), which
contradicts the design's optional-hook model. Adapters dispatch via
``getattr(cb, hook, None)``. See ADR D9.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

from pipekit_ops import Operator


if TYPE_CHECKING:
    from pipekit_ops import CarryState


# ---------------------------------------------------------------------
# Callback Protocol
# ---------------------------------------------------------------------


class Callback(Protocol):
    """Per-step / per-epoch / per-eval hooks.

    Each of the five hooks, and ``artifact_metadata``, is **optional** at
    runtime. Adapters dispatch via ``getattr(cb, hook_name, None)`` so a callback that
    only cares about one hook (say, ``on_step_end`` for a metric
    logger) implements just that method.

    This Protocol is intentionally **not** ``@runtime_checkable``:
    structural ``isinstance`` would require every callback to
    implement all five methods, which contradicts the
    partial-implementation model documented in
    ``docs/design/api/components.md``. The Protocol exists as the
    type-checker contract describing the *full* hook surface; the
    runtime contract is "ducks with the methods you actually use".

    See ADR D9 in ``docs/design/decisions.md``.
    """

    def on_train_begin(self, loop: Any, state: CarryState) -> None: ...

    def on_step_end(
        self,
        loop: Any,
        state: CarryState,
        metrics: dict[str, float],
    ) -> None: ...

    def on_epoch_end(
        self,
        loop: Any,
        state: CarryState,
        metrics: dict[str, float],
    ) -> None: ...

    def on_eval_end(
        self,
        loop: Any,
        state: CarryState,
        eval_metrics: dict[str, float],
    ) -> None: ...

    def on_train_end(self, loop: Any, state: CarryState) -> None: ...

    def artifact_metadata(self) -> Mapping[str, Any]:
        """What this callback adds to the run's ``TrainingArtifact.metadata``.

        Optional like the hooks: the loop calls it once, after ``on_train_end``,
        through ``getattr``, so a callback without it contributes nothing. The
        result must be JSON-serialisable. It lands in ``metadata`` under the
        callback's class name, or ``Name#2``, ``Name#3`` for further callbacks of
        the same class, so two callbacks never write the same key.
        """
        ...


# ---------------------------------------------------------------------
# EarlyStopping
# ---------------------------------------------------------------------


class EarlyStopping(Operator):
    """Signal stop when a monitored metric hasn't improved for N evals.

    The callback only triggers on ``on_eval_end``. It updates internal
    "best so far" state and sets ``should_stop`` to True once
    ``patience`` consecutive eval rounds pass without a meaningful
    improvement (``min_delta``).

    Args:
        metric: Metric name as it appears in the on_eval_end dict.
        patience: Number of consecutive evals without improvement
            before signalling stop.
        mode: ``"min"`` for losses, ``"max"`` for accuracies.
        min_delta: Minimum change to count as improvement. A NaN metric is
            never one.
        restore_best: Keep the model of the best evaluation and have the
            backend return it in place of the last one, as Keras's
            ``restore_best_weights`` does (ADR D27). The Equinox backend
            implements it; the others raise ``NotImplementedError``. With a
            ``patience`` of at least the number of evaluations, the callback
            keeps the best model without ever stopping.

    Attributes (runtime state, not part of the operator config):
        should_stop: Read by the adapter's outer loop on each
            on_eval_end to decide whether to break early.
        best: Current best value of the monitored metric.
        wait: Consecutive eval rounds since last improvement.
        best_model: The model operator at the best evaluation, kept only
            when ``restore_best`` is set.
    """

    # Runtime state lives on the operator but doesn't participate in
    # get_config (the dataclass-style discipline; tested below).
    __config_exclude__: ClassVar[tuple[str, ...]] = (
        "should_stop",
        "best",
        "wait",
        "best_model",
    )

    def __init__(
        self,
        metric: str,
        patience: int = 10,
        mode: Literal["min", "max"] = "min",
        min_delta: float = 0.0,
        restore_best: bool = False,
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(
                f"EarlyStopping.mode must be 'min' or 'max'; got {mode!r}."
            )
        if patience < 1:
            raise ValueError(f"EarlyStopping.patience must be >= 1; got {patience}.")
        if min_delta < 0:
            raise ValueError(
                f"EarlyStopping.min_delta must be non-negative; got {min_delta}."
            )
        self.metric = metric
        self.patience = int(patience)
        self.mode = mode
        self.min_delta = float(min_delta)
        self.restore_best = bool(restore_best)
        # Runtime state. These are deliberately not in get_config.
        self.should_stop: bool = False
        self.best: float | None = None
        self.wait: int = 0
        self.best_model: Any = None

    def _is_improvement(self, value: float) -> bool:
        if math.isnan(value):
            return False
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def on_eval_end(
        self,
        loop: Any,
        state: Any,
        eval_metrics: dict[str, float],
    ) -> None:
        del loop
        if self.metric not in eval_metrics:
            return  # silently skip; design choice — adapter need not error
        value = float(eval_metrics[self.metric])
        if self._is_improvement(value):
            self.best = value
            self.wait = 0
            if self.restore_best:
                # a reference, not a copy: JAX arrays are immutable
                self.best_model = state.model
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.should_stop = True

    def reset(self) -> None:
        """Clear runtime state — useful for re-running the same loop."""
        self.should_stop = False
        self.best = None
        self.wait = 0
        self.best_model = None

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            "EarlyStopping is a callback, not a pipeline operator. "
            "Pass it via TrainingLoop(callbacks=...)."
        )


# ---------------------------------------------------------------------
# History
# ---------------------------------------------------------------------


class History(Operator):
    """Every metric of a run, kept in memory: the training metrics of each step and
    the validation metrics of each evaluation.

    The callback for a notebook or a script that plots its loss curves after
    `TrainingLoop.run`, where a `MetricWriter` would write them to a file. It
    clears itself when a run begins, so one instance serves a re-run.

    Attributes (runtime state, not part of the operator config):
        train: ``(step, metrics)`` after every optimiser step.
        eval: ``(step, eval_metrics)`` after every evaluation.

    Examples:
        >>> from pipekit_train import History
        >>> history = History()
        >>> history.on_step_end(None, None, {"loss": 2.0})
        >>> history.on_step_end(None, None, {"loss": 1.0})
        >>> history.on_eval_end(None, None, {"loss": 1.5})
        >>> history.series("loss")
        ([1, 2], [2.0, 1.0])
        >>> history.series("loss", split="eval")
        ([2], [1.5])
    """

    __config_exclude__: ClassVar[tuple[str, ...]] = ("train", "eval")

    def __init__(self) -> None:
        self.train: list[tuple[int, dict[str, float]]] = []
        self.eval: list[tuple[int, dict[str, float]]] = []

    def on_train_begin(self, loop: Any, state: Any) -> None:
        del loop, state
        self.train = []
        self.eval = []

    def on_step_end(self, loop: Any, state: Any, metrics: dict[str, float]) -> None:
        del loop
        step = getattr(state, "step", None)
        step = int(step) if step is not None else len(self.train) + 1
        self.train.append((step, {k: float(v) for k, v in metrics.items()}))

    def on_eval_end(
        self, loop: Any, state: Any, eval_metrics: dict[str, float]
    ) -> None:
        del loop
        step = getattr(state, "step", None)
        step = (
            int(step) if step is not None else (self.train[-1][0] if self.train else 0)
        )
        self.eval.append((step, {k: float(v) for k, v in eval_metrics.items()}))

    def series(
        self, name: str, *, split: Literal["train", "eval"] = "train"
    ) -> tuple[list[int], list[float]]:
        """The steps and the values of metric ``name``, for a plot.

        Args:
            name: The metric's key, as the loss or the task reports it.
            split: ``"train"`` for the per-step metrics, ``"eval"`` for the
                validation metrics.

        Returns:
            The steps at which ``name`` was recorded, and its values there.
        """
        rows = self.train if split == "train" else self.eval
        kept = [(step, metrics[name]) for step, metrics in rows if name in metrics]
        return [step for step, _ in kept], [value for _, value in kept]

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            "History is a callback, not a pipeline operator. "
            "Pass it via TrainingLoop(callbacks=...)."
        )


# ---------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------


class Checkpoint(Operator):
    """Save (model_op, optimizer_state) every N steps; final to a registry.

    The Equinox adapter saves into ``TrainingLoop.checkpoint_dir`` or
    ``save_dir`` on this cadence, and always saves the final step. (The
    actual save call lives in the adapter; this callback only configures it.)
    Only the Equinox backend writes on-disk snapshots.

    When ``registry`` is set, ``on_train_end`` stores the final model
    operator in the registry by content hash, and the URI is recorded
    on ``last_uri`` / ``last_hash`` for the loop to fold into its
    `TrainingArtifact`.

    Args:
        every_n_steps: Cadence for on-disk snapshots.
        keep_last: Number of recent checkpoints to retain on disk.
            Honored by the adapter's native checkpoint manager
            (Orbax `CheckpointManager.max_to_keep`).
        save_dir: Local directory for snapshots, used when
            ``TrainingLoop.checkpoint_dir`` isn't set. Setting the two to
            different directories raises ``ValueError``. With neither set,
            nothing is written to disk, which suits a callback that only uses
            ``registry``.
        registry: Optional anything satisfying
            ``pipekit_experiment.ModelRegistry``. When set, the final
            checkpoint is also stored by content hash and the URI is
            wired back into `TrainingArtifact.model_registry_uri` /
            `.trained_model_hash`.

    Attributes (runtime state):
        last_uri: Set after ``on_train_end`` if a registry was provided.
        last_hash: Set after ``on_train_end`` if a registry was provided.
    """

    __config_exclude__: ClassVar[tuple[str, ...]] = ("last_uri", "last_hash")
    # `registry` is a runtime object that doesn't round-trip cleanly.
    # We surface it as a constructor argument but mark the operator
    # forbid_in_yaml so YAML loaders refuse to round-trip a Checkpoint
    # that carries a non-serialisable registry handle.
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        every_n_steps: int = 1000,
        keep_last: int = 3,
        save_dir: str | os.PathLike[str] | None = None,
        registry: Any | None = None,
    ) -> None:
        if every_n_steps < 1:
            raise ValueError(
                f"Checkpoint.every_n_steps must be >= 1; got {every_n_steps}."
            )
        if keep_last < 1:
            raise ValueError(f"Checkpoint.keep_last must be >= 1; got {keep_last}.")
        self.every_n_steps = int(every_n_steps)
        self.keep_last = int(keep_last)
        self.save_dir = None if save_dir is None else os.fspath(save_dir)
        self.registry = registry
        self.last_uri: str | None = None
        self.last_hash: str | None = None

    def should_snapshot(self, step: int) -> bool:
        """Pure predicate the adapter can call from on_step_end."""
        return step > 0 and step % self.every_n_steps == 0

    def on_train_end(self, loop: Any, state: Any) -> None:
        """Persist the final model to the registry, if one is configured."""
        del loop
        if self.registry is None:
            return
        model = getattr(state, "model", None)
        if model is None:
            return
        # `registry.store` is the pipekit_experiment.ModelRegistry protocol.
        # Duck-type the registry: any object with `.store` is accepted,
        # so callers need not subclass the protocol.
        if not hasattr(self.registry, "store"):
            raise TypeError(
                "Checkpoint.registry must satisfy pipekit_experiment."
                "ModelRegistry (missing `.store`). Got "
                f"{type(self.registry).__name__}."
            )
        # If the model exposes `serialize_weights() -> bytes` (e.g.
        # `pipekit_jax.JaxModelOp`), pass the weight blob through so
        # the registry can store it alongside the operator state.
        # That's the round-trip path that closes the v0.1 reproducibility
        # caveat documented in `docs/design/boundaries.md §13.1` —
        # duck-typed so pipekit-train doesn't import pipekit-jax.
        serialize = getattr(model, "serialize_weights", None)
        if callable(serialize):
            h = self.registry.store(model, weights=serialize())
        else:
            h = self.registry.store(model)
        self.last_hash = h
        self.last_uri = f"registry://{h}"

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            "Checkpoint is a callback, not a pipeline operator. "
            "Pass it via TrainingLoop(callbacks=...)."
        )


# ---------------------------------------------------------------------
# LogToExperiment
# ---------------------------------------------------------------------


class LogToExperiment(Operator):
    """Forward metrics / params / artifacts to a pipekit-experiment tracker.

    On ``on_train_begin``, calls ``tracker.start_run`` with the loop's
    config (plus any user-supplied extra config). On ``on_step_end`` /
    ``on_eval_end``, forwards metrics to ``tracker.log_metrics``. On
    ``on_train_end``, calls ``tracker.end_run``.

    Args:
        tracker: Anything satisfying
            ``pipekit_experiment.ExperimentTracker``.
        run_name: Name passed to ``tracker.start_run``.
        config: Extra config dict merged into the run start. The
            tracker also sees the TrainingLoop's ``get_config()``.

    Attributes (runtime state):
        run: The Run object returned by ``tracker.start_run``,
            available after ``on_train_begin``.
    """

    __config_exclude__: ClassVar[tuple[str, ...]] = ("run",)
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        tracker: Any,
        run_name: str,
        config: dict[str, Any] | None = None,
    ) -> None:
        for method in ("start_run", "log_metrics", "end_run"):
            if not hasattr(tracker, method):
                raise TypeError(
                    "LogToExperiment.tracker must satisfy pipekit_experiment."
                    f"ExperimentTracker (missing `.{method}`). Got "
                    f"{type(tracker).__name__}."
                )
        self.tracker = tracker
        self.run_name = run_name
        self.config = dict(config) if config is not None else None
        self.run: Any = None

    def on_train_begin(self, loop: Any, state: Any) -> None:
        del state
        run_config: dict[str, Any] = {}
        if loop is not None and hasattr(loop, "get_config"):
            run_config.update(loop.get_config())
        if self.config is not None:
            run_config.update(self.config)
        self.run = self.tracker.start_run(name=self.run_name, config=run_config)

    def on_step_end(
        self,
        loop: Any,
        state: Any,
        metrics: dict[str, float],
    ) -> None:
        del loop
        if self.run is None or not metrics:
            return
        step = getattr(state, "step", 0)
        self.tracker.log_metrics(self.run, dict(metrics), step=step)

    def on_eval_end(
        self,
        loop: Any,
        state: Any,
        eval_metrics: dict[str, float],
    ) -> None:
        del loop
        if self.run is None or not eval_metrics:
            return
        step = getattr(state, "step", 0)
        tagged = {f"eval/{k}": v for k, v in eval_metrics.items()}
        self.tracker.log_metrics(self.run, tagged, step=step)

    def on_train_end(self, loop: Any, state: Any) -> None:
        del loop, state
        if self.run is None:
            return
        self.tracker.end_run(self.run, status="completed")

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            "LogToExperiment is a callback, not a pipeline operator. "
            "Pass it via TrainingLoop(callbacks=...)."
        )

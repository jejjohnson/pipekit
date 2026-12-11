"""Layer 3 — TrainingLoop.

The headline composable. `TrainingLoop` is a
`pipekit_ops.StatefulOperator` carrying ``(model, opt_state, step, epoch,
metrics, rng)``; running it produces ``(trained_model_op, artifact)``.

This module also ships the supporting `TrainerCarryState` (subclass of
`pipekit_ops.CarryState`) and `ValidationStep` (an `Operator` that
evaluates a trained model against a held-out dataset).

See ``docs/design/api/models.md``.
"""

from __future__ import annotations

import json
import subprocess
import warnings
from collections.abc import Iterable, Iterator, Mapping
from importlib import import_module
from typing import Any, ClassVar, Literal

from pipekit_experiment.artifacts import TrainingArtifact
from pipekit_ops import CarryState, Operator, StatefulOperator, dumps
from pipekit_ops.saving import pipeline_hash

from pipekit_train.data._datasets import TrainingDataset, hash_config
from pipekit_train.loop._writer import MetricWriter
from pipekit_train.losses._losses import Loss


# ---------------------------------------------------------------------
# TrainerCarryState
# ---------------------------------------------------------------------


class TrainerCarryState(CarryState):
    """Carry-state for `TrainingLoop`.

    The optimizer state and RNG are backend-specific opaque types
    (an `optax.OptState` and a `jax.Array` PRNG key for the Equinox
    adapter). The pipekit-train side carries them as `Any` and
    delegates serialisation to the adapter's native checkpoint
    machinery.

    Attributes:
        model: Current model operator (possibly partially trained).
        opt_state: Backend-specific optimizer state.
        step: Global step counter.
        epoch: Derived from step // steps_per_epoch (0 if not set).
        metrics: Latest per-step metric snapshot (cleared on epoch end).
        rng: Backend-specific PRNG state.
    """

    def __init__(
        self,
        model: Operator,
        opt_state: Any,
        step: int = 0,
        epoch: int = 0,
        metrics: dict[str, float] | None = None,
        rng: Any = None,
    ) -> None:
        self.model = model
        self.opt_state = opt_state
        self.step = int(step)
        self.epoch = int(epoch)
        self.metrics = dict(metrics) if metrics is not None else {}
        self.rng = rng

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot.

        Backend-specific fields (``model``, ``opt_state``, ``rng``)
        are stored as repr strings — the adapter's native checkpoint
        is the round-trip path for those.
        """
        return {
            "model": repr(self.model),
            "opt_state": repr(self.opt_state),
            "step": self.step,
            "epoch": self.epoch,
            "metrics": dict(self.metrics),
            "rng": repr(self.rng),
        }


# ---------------------------------------------------------------------
# ValidationStep
# ---------------------------------------------------------------------


def _trained_model_hash(trained_model_op: Operator) -> str:
    """Return the hash a registry would store this model under.

    It identifies the weights with or without a registry. An operator whose
    config can't be recorded has no such hash, and that must not lose a run
    that has already finished training.

    Args:
        trained_model_op: The operator the backend returned.

    Returns:
        The content hash, or an empty string if it can't be computed.
    """
    serialize = getattr(trained_model_op, "serialize_weights", None)
    try:
        weights = serialize() if callable(serialize) else None
        return pipeline_hash(trained_model_op, weights)
    except TypeError as error:
        warnings.warn(
            f"Can't hash the trained {type(trained_model_op).__name__}, so "
            f"trained_model_hash stays empty: {error}",
            UserWarning,
            stacklevel=2,
        )
        return ""


class ValidationStep(Operator):
    """Compute validation metrics on a held-out dataset.

    Iterates ``dataset``, calls ``model_op`` on each input, applies
    each metric `Operator` to ``(predicted, target)``, and returns
    the mean-over-batches metric values.

    Args:
        model_op: The model `Operator` (trained or otherwise).
        dataset: The held-out `TrainingDataset`.
        metrics: Tuple of `Operator`s. Each takes ``(predicted, target)``
            and returns either a scalar or ``(scalar, aux_dict)``; the
            scalar is averaged. The aux dict from `MSE` etc. is
            *also* averaged per-key.

    Returns from ``__call__``:
        ``dict[str, float]`` with one entry per metric (plus any aux
        keys), each averaged over the dataset.
    """

    __config_mixin_auto__ = False
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        model_op: Operator,
        dataset: TrainingDataset,
        metrics: tuple[Operator, ...],
    ) -> None:
        if not isinstance(model_op, Operator):
            raise TypeError(
                "ValidationStep.model_op must be an Operator; got "
                f"{type(model_op).__name__}."
            )
        if not isinstance(dataset, TrainingDataset):
            raise TypeError(
                "ValidationStep.dataset must be a TrainingDataset; got "
                f"{type(dataset).__name__}."
            )
        if not metrics:
            raise ValueError("ValidationStep.metrics must be non-empty.")
        self.model_op = model_op
        self.dataset = dataset
        self.metrics = tuple(metrics)

    def _apply(self) -> dict[str, float]:
        sums: dict[str, float] = {}
        count = 0
        for x, y in self.dataset:
            predicted = self.model_op(x)
            for metric in self.metrics:
                result = metric(predicted, y)
                name = type(metric).__name__
                if isinstance(result, tuple):
                    scalar, aux = result
                    # Aggregate the primary scalar under the metric
                    # class name (in addition to the aux dict) so a
                    # metric that doesn't repeat its scalar in aux
                    # still has a recoverable headline value.
                    sums[name] = sums.get(name, 0.0) + float(scalar)
                    for k, v in aux.items():
                        sums[k] = sums.get(k, 0.0) + float(v)
                else:
                    sums[name] = sums.get(name, 0.0) + float(result)
            count += 1
        if count == 0:
            return {}
        return {k: v / count for k, v in sums.items()}

    def get_config(self) -> dict[str, Any]:
        return {
            "model_op": type(self.model_op).__name__,
            "dataset": type(self.dataset).__name__,
            "metrics": [type(m).__name__ for m in self.metrics],
        }


# ---------------------------------------------------------------------
# TrainingLoop
# ---------------------------------------------------------------------


#: each backend: the module of its area and the function that runs it
_BACKEND_MODULES: dict[str, tuple[str, str]] = {
    "equinox": ("pipekit_train.backends.equinox", "run"),
    "keras": ("pipekit_train.backends.keras", "run"),
    "numpyro-svi": ("pipekit_train.backends.numpyro", "run_svi"),
    "numpyro-mcmc": ("pipekit_train.backends.numpyro", "run_mcmc"),
    "blackjax": ("pipekit_train.backends.blackjax", "run"),
}


class TrainingLoop(StatefulOperator):
    """Train a ``model_op`` on a ``dataset``, producing a trained model_op.

    The headline composable. Delegates the actual training to a
    backend adapter (``pipekit_train.backends.<backend>.run``). The
    adapter sees the full loop config and is responsible for the
    per-step gradient update and the per-eval validation pass. The
    `TrainingLoop` itself owns the artifact assembly and the callback
    threading.

    Args:
        model_op: Untrained model Operator. Backend-specific (an
            equinox/keras module wrapped in a
            pipekit_ops.Operator).
        dataset: A `TrainingDataset`, which the backend batches, or any
            iterable of ``(x, y)`` batches, which it reads as given: a Grain
            pipeline, a generator, a library's own reader. The iterable should
            yield batches without end (a Grain pipeline with ``.repeat()``);
            one with ``get_state()`` and ``set_state()`` is saved and restored
            with each checkpoint, and any other is resumed by reading it again
            and skipping the batches already trained on.
        val_dataset: Optional held-out data for eval: a `TrainingDataset`, or an
            iterable of ``(x, y)`` batches that starts again at each ``iter()``
            (a Grain dataset does; a generator does not).
        loss: A `Loss`. Ignored if ``task`` is supplied.
        task: Optional backend-native task interface. Lets power users
            bypass the auto-synthesised `Loss` path.
        optimizer_config: Flat dict, e.g.
            ``{"name": "adamw", "lr": 3e-4, "weight_decay": 0.01}``.
            Translated by the adapter into the backend's optimizer.
        max_steps: Total optimisation steps. (Per-step is the unit;
            see ADR D10.)
        steps_per_epoch: Optional. Controls when on_epoch_end fires.
        batch_size: Per-step minibatch size. Not used for an iterable of
            batches, which sets its own.
        backend: One of ``"equinox"``, ``"keras"``,
            ``"numpyro-svi"``, ``"numpyro-mcmc"``, ``"blackjax"``.
        callbacks: Tuple of `Callback` instances.
        metric_writer: Optional `MetricWriter`.
        eval_every_n_steps: Validation cadence.
        log_every_n_steps: Metric logging cadence.
        checkpoint_dir: Optional. When set, the adapter wires up its
            native checkpoint machinery here.
        sharding: Optional backend-specific sharding configuration for
            multi-device / multi-host training. For the Equinox backend
            this is a ``pipekit_train.backends.equinox.ShardingSpec``;
            ``None`` keeps single-device behaviour. Typed loosely here so
            the carrier-agnostic core never imports JAX.
        seed: Master PRNG seed.

    Raises:
        TypeError: If ``dataset`` or ``val_dataset`` is neither a
            `TrainingDataset` nor iterable.
        ValueError: If ``val_dataset`` is a one-shot iterator, which would be
            empty at the second validation.

    Raises (at run-time):
        ValueError: if neither ``loss`` nor ``task`` is supplied.
        ValueError: if ``backend`` isn't recognised.
    """

    __config_mixin_auto__ = False
    # The training loop carries closures (model_op, dataset, callbacks)
    # that often don't round-trip cleanly; mark accordingly.
    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        model_op: Operator,
        dataset: TrainingDataset | Iterable[Any],
        val_dataset: TrainingDataset | Iterable[Any] | None = None,
        loss: Loss | None = None,
        task: Any | None = None,
        optimizer_config: dict[str, Any] | None = None,
        max_steps: int = 10_000,
        steps_per_epoch: int | None = None,
        batch_size: int = 32,
        backend: Literal[
            "equinox",
            "keras",
            "numpyro-svi",
            "numpyro-mcmc",
            "blackjax",
        ] = "equinox",
        callbacks: tuple[Any, ...] = (),
        metric_writer: MetricWriter | None = None,
        eval_every_n_steps: int = 500,
        log_every_n_steps: int = 100,
        checkpoint_dir: str | None = None,
        sharding: Any | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(model_op, Operator):
            raise TypeError(
                "TrainingLoop.model_op must be an Operator; got "
                f"{type(model_op).__name__}."
            )
        if not isinstance(dataset, TrainingDataset | Iterable):
            raise TypeError(
                "TrainingLoop.dataset must be a TrainingDataset or an iterable "
                f"of (x, y) batches; got {type(dataset).__name__}."
            )
        if val_dataset is not None and not isinstance(
            val_dataset, TrainingDataset | Iterable
        ):
            raise TypeError(
                "TrainingLoop.val_dataset must be a TrainingDataset, an iterable "
                f"of (x, y) batches, or None; got {type(val_dataset).__name__}."
            )
        if isinstance(val_dataset, Iterator):
            raise ValueError(
                f"TrainingLoop.val_dataset is a one-shot iterator "
                f"({type(val_dataset).__name__}), which would be empty at the "
                "second validation. Pass an iterable that starts again at each "
                "iter(): a Grain dataset rather than its iterator, an object "
                "whose __iter__ returns a new generator, or a TrainingDataset."
            )
        if backend not in _BACKEND_MODULES:
            raise ValueError(
                f"TrainingLoop.backend must be one of "
                f"{sorted(_BACKEND_MODULES)}; got {backend!r}."
            )
        if max_steps < 1:
            raise ValueError(f"TrainingLoop.max_steps must be >= 1; got {max_steps}.")
        if batch_size < 1:
            raise ValueError(f"TrainingLoop.batch_size must be >= 1; got {batch_size}.")
        self.model_op = model_op
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.loss = loss
        self.task = task
        self.optimizer_config = (
            dict(optimizer_config)
            if optimizer_config
            else {
                "name": "adamw",
                "lr": 3e-4,
            }
        )
        self.max_steps = int(max_steps)
        self.steps_per_epoch = steps_per_epoch
        self.batch_size = int(batch_size)
        self.backend = backend
        self.callbacks = tuple(callbacks)
        self.metric_writer = metric_writer
        self.eval_every_n_steps = int(eval_every_n_steps)
        self.log_every_n_steps = int(log_every_n_steps)
        self.checkpoint_dir = checkpoint_dir
        self.sharding = sharding
        self.seed = int(seed)

    # --- StatefulOperator hook ----------------------------------------

    def _apply(
        self,
        carrier: Any = None,
        state: TrainerCarryState | None = None,
    ) -> tuple[Operator, TrainerCarryState]:
        """Run training; return ``(trained_model_op, final_state)``.

        v0.1 scope: ``carrier`` is ignored (the loop's own ``model_op``
        is always used). ``state`` is also ignored (resume happens
        through the adapter's native checkpoint manager via
        ``checkpoint_dir``). Sequential composition with prior-stage
        model handoff is documented but unsupported until v0.2.
        """
        del carrier, state
        trained_model_op, backend_info = self._run_adapter()
        # Honour the adapter's actual final_step — the loop may have
        # terminated early (EarlyStopping) and self.max_steps would
        # otherwise inflate step/epoch in the returned carry-state.
        final_step = int(backend_info.get("final_step", self.max_steps))
        final_epoch = final_step // self.steps_per_epoch if self.steps_per_epoch else 0
        final_state = TrainerCarryState(
            model=trained_model_op,
            opt_state=None,
            step=final_step,
            epoch=final_epoch,
            metrics=dict(backend_info.get("final_metrics", {})),
            rng=None,
        )
        # The artifact build path uses _run_adapter's backend_info too.
        # Re-use the backend_info dict so .run() can pull it without
        # re-running adapter.run().
        self._last_backend_info = backend_info
        return trained_model_op, final_state

    # --- Convenience entry --------------------------------------------

    def run(self) -> tuple[Operator, Any]:
        """Run training end-to-end and return ``(trained_model_op, artifact)``.

        Equivalent to ``self._apply(None, None)`` followed by an
        artifact build. The artifact is a
        `pipekit_experiment.TrainingArtifact` when that package is
        installed; otherwise a local `_LocalArtifact` dataclass with
        the same field names.
        """
        trained_model_op, _ = self._apply()
        artifact = self._build_artifact(
            trained_model_op,
            getattr(self, "_last_backend_info", {}),
        )
        return trained_model_op, artifact

    # --- Adapter dispatch ---------------------------------------------

    def _run_adapter(self) -> tuple[Operator, dict[str, Any]]:
        """Resolve and call the configured backend adapter."""
        module_name, function = _BACKEND_MODULES[self.backend]
        if self.backend != "equinox" and any(
            getattr(cb, "restore_best", False) for cb in self.callbacks
        ):
            raise NotImplementedError(
                "EarlyStopping(restore_best=True) is implemented by the equinox "
                f"backend only; got backend={self.backend!r}."
            )
        module = import_module(module_name)
        return getattr(module, function)(self)

    # --- Artifact assembly --------------------------------------------

    def _build_artifact(
        self,
        trained_model_op: Operator,
        backend_info: dict[str, Any],
    ) -> Any:
        """Assemble the `TrainingArtifact`."""
        # Pull tracker/registry references from callbacks (if any).
        tracker_run_id: str | None = None
        model_registry_uri: str = ""
        trained_model_hash: str = ""
        for cb in self.callbacks:
            run = getattr(cb, "run", None)
            if run is not None and hasattr(run, "__getitem__"):
                # LogToExperiment.run is a tracker-specific record.
                # We surface a stable string representation.
                tracker_run_id = repr(run)
            last_uri = getattr(cb, "last_uri", None)
            last_hash = getattr(cb, "last_hash", None)
            if last_uri:
                model_registry_uri = last_uri
            if last_hash:
                trained_model_hash = last_hash

        if not trained_model_hash:
            trained_model_hash = _trained_model_hash(trained_model_op)

        # `pipekit_ops.dumps` already returns a JSON string; don't re-encode it.
        # Pretty-print by round-tripping through json.loads for readability.
        try:
            training_pipeline_yaml = json.dumps(
                json.loads(dumps(self)), indent=2, sort_keys=True
            )
        except Exception:
            # forbid_in_yaml means we may not round-trip cleanly;
            # surface a JSON repr of get_config() instead.
            training_pipeline_yaml = json.dumps(
                self.get_config(), indent=2, default=repr
            )

        return TrainingArtifact(
            training_pipeline_yaml=training_pipeline_yaml,
            dataset_hash=self._dataset_hash(),
            trained_model_hash=trained_model_hash,
            tracker_run_id=tracker_run_id,
            model_registry_uri=model_registry_uri,
            backend_info=backend_info,
            deps_lock=_capture_deps_lock(),
            metadata=self._callback_metadata(),
        )

    def _callback_metadata(self) -> dict[str, Any]:
        """What the callbacks add to the artifact, under each class name.

        Each callback with an ``artifact_metadata()`` method contributes its
        mapping under its class name, or ``Name#2``, ``Name#3`` for further
        callbacks of the same class, in callback order. Callbacks without the
        method, or that return nothing, add no key, so two callbacks can never
        write the same key.

        Raises:
            TypeError: If a callback's result is not a mapping or is not
                JSON-serialisable (a NumPy array, say), naming the callback.
        """
        metadata: dict[str, Any] = {}
        seen: dict[str, int] = {}
        for cb in self.callbacks:
            method = getattr(cb, "artifact_metadata", None)
            if not callable(method):
                continue
            name = type(cb).__name__
            seen[name] = seen.get(name, 0) + 1
            key = name if seen[name] == 1 else f"{name}#{seen[name]}"
            entries = method()
            if not isinstance(entries, Mapping):
                raise TypeError(
                    f"{key}.artifact_metadata() must return a mapping; "
                    f"got {type(entries).__name__}."
                )
            try:
                # Strict: unlike `stable_json`, no `repr` fallback for arrays.
                encoded = json.loads(json.dumps(dict(entries), sort_keys=True))
            except (TypeError, ValueError) as err:
                raise TypeError(
                    f"{key}.artifact_metadata() must be JSON-serialisable: {err}"
                ) from err
            if encoded:
                metadata[key] = encoded
        return metadata

    def _dataset_hash(self) -> str | None:
        """The content hash of the data the run read: training and validation.

        Without a validation set it is the training set's ``content_hash()``,
        as it always was. With one it is `hash_config` over both sets' hashes,
        so a different validation set, which steers early stopping, the best
        checkpoint and a sweep's ranking, gives a different hash.

        Returns:
            The hash, or ``None`` when a set has no ``content_hash()``.
        """
        train = _content_hash(self.dataset)
        if self.val_dataset is None:
            return train
        val = _content_hash(self.val_dataset)
        if train is None or val is None:
            return None
        return hash_config(train, val)

    # --- Config / repr -------------------------------------------------

    def get_config(self) -> dict[str, Any]:
        return {
            "model_op": type(self.model_op).__name__,
            "dataset": type(self.dataset).__name__,
            "dataset_hash": _content_hash(self.dataset),
            "val_dataset": (
                type(self.val_dataset).__name__
                if self.val_dataset is not None
                else None
            ),
            "loss": type(self.loss).__name__ if self.loss is not None else None,
            "task": type(self.task).__name__ if self.task is not None else None,
            "optimizer_config": dict(self.optimizer_config),
            "max_steps": self.max_steps,
            "steps_per_epoch": self.steps_per_epoch,
            "batch_size": self.batch_size,
            "backend": self.backend,
            "callbacks": [type(c).__name__ for c in self.callbacks],
            "eval_every_n_steps": self.eval_every_n_steps,
            "log_every_n_steps": self.log_every_n_steps,
            "checkpoint_dir": self.checkpoint_dir,
            "sharding": repr(self.sharding) if self.sharding is not None else None,
            "seed": self.seed,
        }


def _content_hash(data: Any) -> str | None:
    """``data.content_hash()``, or ``None`` when ``data`` has no such method."""
    content_hash = getattr(data, "content_hash", None)
    return content_hash() if callable(content_hash) else None


def _capture_deps_lock() -> str:
    """Best-effort capture of the env lock for reproducibility.

    Tries ``uv pip freeze`` first; falls back to empty string. The
    artifact stores the result verbatim — it's a reproducibility hint,
    not a hard contract.
    """
    try:
        result = subprocess.run(
            ["uv", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return ""

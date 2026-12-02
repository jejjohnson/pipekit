"""The end-to-end Keras training run, `run(loop)` (ADRs D18 and D19)."""

from __future__ import annotations

import copy
import math
import time
import warnings
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from pipekit_ops import Operator

from pipekit_train.backends import _common
from pipekit_train.backends._batches import (
    BatchSource,
    eval_batches,
    is_batches,
)
from pipekit_train.backends.keras import _checkpoint
from pipekit_train.backends.keras._backend import import_keras
from pipekit_train.backends.keras._losses import (
    aux_metrics,
    aux_names,
    bridge_loss,
    requires_key,
)
from pipekit_train.backends.keras._model import KerasModelOp
from pipekit_train.backends.keras._optim import build_keras_optimizer
from pipekit_train.backends.keras._task import KerasTask


if TYPE_CHECKING:
    from pipekit_train.loop._loop import TrainingLoop


#: `TrainingLoop`'s own default, to tell a config the user chose from none
_DEFAULT_OPTIMIZER = {"name": "adamw", "lr": 3e-4}


def run(loop: TrainingLoop) -> tuple[Operator, dict[str, Any]]:
    """Train ``loop`` with Keras's ``compile`` and ``fit``, on JAX.

    One Keras epoch is one evaluation period of ``loop.eval_every_n_steps``
    steps, and a Keras callback stops ``fit`` at exactly ``loop.max_steps``. The
    same callback drives the loop's callbacks and metric writer. Keras logs the
    running mean of each metric since the period began; for the loss and the
    auxiliary terms of a bridged `pipekit_train.Loss`, which are means, the
    callback recovers each step's own value from two successive means, so the
    log matches the Equinox backend's. Other Keras metrics are logged as Keras
    reports them.

    ``loop.model_op`` is a `KerasModelOp`, or an operator that is or holds an
    Equinox module (``pipekit_jax.JaxOperator``, ``pipekit_jax.JaxModelOp``,
    `EquinoxModelOp`), which trains as an `EquinoxLayer` (ADR D21). The
    operator the loop's callbacks see during training is ``loop.model_op``: a
    `KerasModelOp`'s model is trained in place, while an Equinox-backed
    operator keeps its weights until the end.

    Returns:
        ``(trained_model_op, backend_info)``. ``trained_model_op`` is a copy of
        ``loop.model_op`` holding the trained model: the Keras model, trained in
        place, or the Equinox module rebuilt from its layer, in the wrapper
        ``loop.model_op`` had.
        ``backend_info`` has ``backend``, ``keras_version``, ``keras_backend``,
        ``jax_version``, ``devices``, ``total_seconds``, ``final_step``,
        ``final_metrics`` (the last step) and ``final_eval_metrics`` (the last
        validation, empty without a ``val_dataset``).

    Raises:
        TypeError: If ``loop.model_op`` is neither a `KerasModelOp` nor
            Equinox-backed, or ``loop.task`` is not a `KerasTask`.
        ImportError: For an Equinox-backed operator without Equinox.
        ValueError: If there is nothing to compile the model with.
        NotImplementedError: If ``loop.sharding`` is set.
    """
    keras = import_keras()
    import jax

    t0 = time.time()
    if loop.sharding is not None:
        raise NotImplementedError(
            "backend='keras' does not shard yet; leave TrainingLoop.sharding unset."
        )
    task = _resolve_task(loop)
    _check_model_op(loop.model_op)
    # The first training batch: the shapes to build and compile with. It is read
    # from the training source, as an iterator of batches may not restart, and
    # trains the first step unless a checkpoint moves the source.
    source = BatchSource(loop.dataset, loop.batch_size, loop.seed)
    first = source.next_batch()
    model, finish = _keras_model(keras, loop, task, first)
    per_step: tuple[str, ...] = ("loss",)
    if not task.keep_compile:
        per_step = _compile(model, loop, task, first)
    elif loop.optimizer_config != _DEFAULT_OPTIMIZER:
        warnings.warn(
            "KerasTask(keep_compile=True) keeps the model's own optimiser, so "
            "TrainingLoop.optimizer_config is not used.",
            UserWarning,
            stacklevel=2,
        )
    if getattr(model, "optimizer", None) is None:
        raise ValueError(
            "KerasTask(keep_compile=True) needs a compiled model; call "
            "model.compile(...) first."
        )
    if int(getattr(model, "steps_per_execution", 1)) != 1:
        raise ValueError(
            "backend='keras' runs the loop's callbacks after every step, so the "
            "model must be compiled with steps_per_execution=1; got "
            f"{model.steps_per_execution}."
        )

    period = loop.eval_every_n_steps
    mngr = _checkpoint.manager(loop, period)
    start = 0
    restored = _checkpoint.restore(mngr, model) if mngr is not None else None
    if restored is not None:
        start, data_state = restored
        source.set_state(data_state)
        feed = _checkpoint.Feed(source, start)
    else:
        feed = _checkpoint.Feed(source, start, first=first)
    # A model may arrive with optimiser steps taken (a kept compile, or a
    # restored checkpoint); the loop's budget and cadences count this run's.
    offset = int(model.optimizer.iterations.numpy()) - start
    bridge = _bridge(keras)(loop, period, per_step, feed, mngr, offset)
    n_val = (
        _validation_steps(loop.val_dataset, loop.batch_size)
        if loop.val_dataset is not None
        else 0
    )
    try:
        for steps, epochs, initial_epoch in _fit_calls(start, loop.max_steps, period):
            fit_kwargs: dict[str, Any] = {}
            if loop.val_dataset is not None:
                fit_kwargs = {
                    "validation_data": _repeat_eval(loop.val_dataset, loop.batch_size),
                    "validation_steps": n_val,
                }
            model.fit(
                feed.batches(),
                steps_per_epoch=steps,
                epochs=epochs,
                initial_epoch=initial_epoch,
                callbacks=[bridge, *task.keras_callbacks],
                verbose=0,
                **fit_kwargs,
            )
            if model.stop_training and _common.any_should_stop(loop.callbacks):
                break
        bridge.begin()
        final_step = int(model.optimizer.iterations.numpy()) - offset
        if mngr is not None and final_step > start and mngr.latest_step() != final_step:
            _checkpoint.save(
                mngr, model, final_step, feed.state_at(final_step), force=True
            )
    finally:
        if mngr is not None:
            mngr.wait_until_finished()
        if loop.metric_writer is not None:
            loop.metric_writer.close()

    trained_model_op = finish()
    _common.dispatch(
        loop.callbacks,
        "on_train_end",
        loop,
        _carry(trained_model_op, final_step, loop, bridge.last_metrics),
    )
    backend_info = {
        "backend": "keras",
        "keras_version": keras.__version__,
        "keras_backend": keras.config.backend(),
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "total_seconds": time.time() - t0,
        "final_step": final_step,
        "final_metrics": dict(bridge.last_metrics),
        "final_eval_metrics": dict(bridge.last_eval_metrics),
    }
    return trained_model_op, backend_info


def _check_model_op(model_op: Any) -> None:
    """Refuse an operator the backend cannot train, before any data is read."""
    if isinstance(model_op, KerasModelOp):
        return
    if isinstance(model_op, Operator) and _holds_equinox_module(model_op):
        return
    raise TypeError(
        "backend='keras' trains a pipekit_train.backends.keras.KerasModelOp, "
        "or an operator that is or holds an eqx.Module (JaxOperator, "
        f"JaxModelOp, EquinoxModelOp); got {type(model_op).__name__}."
    )


def _holds_equinox_module(model_op: Any) -> bool:
    """True if ``model_op`` is or holds an ``eqx.Module``; False without Equinox."""
    try:
        from pipekit_train.backends._equinox_ops import unwrap_module
    except ImportError:
        return False
    return unwrap_module(model_op) is not None


def _keras_model(
    keras: Any, loop: TrainingLoop, task: KerasTask, first: Any
) -> tuple[Any, Callable[[], Operator]]:
    """The Keras model to fit, and how to wrap it once trained."""
    model_op = loop.model_op
    if isinstance(model_op, KerasModelOp):
        return model_op.model, lambda: copy.copy(model_op)
    try:
        from pipekit_train.backends._equinox_ops import rewrap_module, unwrap_module
    except ImportError as exc:
        raise ImportError(
            f"backend='keras' trains this {type(model_op).__name__} as an Equinox "
            "module, which needs `pip install pipekit-train[keras,equinox]`."
        ) from exc
    module = unwrap_module(model_op)
    if module is None:
        raise TypeError(
            "backend='keras' trains a pipekit_train.backends.keras.KerasModelOp, "
            "or an operator that is or holds an eqx.Module (JaxOperator, "
            f"JaxModelOp, EquinoxModelOp); got {type(model_op).__name__}."
        )
    if task.keep_compile:
        raise ValueError(
            "KerasTask(keep_compile=True) keeps a Keras model's own compile, and an "
            "Equinox module has none; use a KerasModelOp, or drop keep_compile."
        )
    from pipekit_train.backends.keras._equinox import EquinoxLayer

    layer = EquinoxLayer(module, seed=loop.seed)
    model = keras.Sequential([layer])
    model(first[0])
    return model, lambda: rewrap_module(model_op, layer.module)


def _resolve_task(loop: TrainingLoop) -> KerasTask:
    task = loop.task
    if task is None:
        if loop.loss is None:
            raise ValueError(
                "backend='keras' needs loop.loss or loop.task: a pipekit_train.Loss, "
                "or a KerasTask with a Keras loss or keep_compile=True."
            )
        return KerasTask()
    if not isinstance(task, KerasTask):
        raise TypeError(
            "backend='keras' takes a pipekit_train.backends.keras.KerasTask as "
            f"loop.task; got {type(task).__name__}."
        )
    if task.loss is None and loop.loss is None and not task.keep_compile:
        raise ValueError(
            "KerasTask has no loss and loop.loss is unset; give one of them, or "
            "keep_compile=True."
        )
    return task


def _compile(
    model: Any, loop: TrainingLoop, task: KerasTask, first: Any
) -> tuple[str, ...]:
    """Compile ``model`` with the task's loss and the loop's optimiser.

    Returns:
        The logged metrics that are means of per-step values: the loss, and
        the auxiliary terms of a bridged `pipekit_train.Loss`.
    """
    metrics = list(task.metrics)
    per_step: tuple[str, ...] = ("loss",)
    if task.loss is not None:
        loss = task.loss
    else:
        if requires_key(loop.loss):
            raise NotImplementedError(
                f"{type(loop.loss).__name__} needs a PRNG key, which a Keras loss "
                "does not receive yet (pipekit#330). Use backend='equinox', or a "
                "KerasTask with a Keras loss."
            )
        x, y = first
        names = aux_names(loop.loss, model(x, training=False), y)
        loss = bridge_loss(loop.loss)
        metrics = aux_metrics(loop.loss, names) + metrics
        per_step = ("loss", *names)
    model.compile(
        optimizer=build_keras_optimizer(loop.optimizer_config),
        loss=loss,
        metrics=metrics,
        steps_per_execution=1,
    )
    return per_step


def _fit_calls(start: int, max_steps: int, period: int) -> list[tuple[int, int, int]]:
    """The ``fit`` calls from step ``start`` to ``max_steps``.

    Each is ``(steps_per_epoch, epochs, initial_epoch)``. A run that starts on
    the period grid is one call of ``ceil(max_steps / period)`` epochs, stopped
    at ``max_steps`` by the bridge. A run resumed off the grid (from the final
    checkpoint of a run whose ``max_steps`` the period did not divide) first
    trains one short epoch back onto the grid.
    """
    calls: list[tuple[int, int, int]] = []
    if start >= max_steps:
        return calls
    if start % period:
        catch_up = min(period - start % period, max_steps - start)
        calls.append((catch_up, 1, 0))
        start += catch_up
    if start < max_steps:
        calls.append((period, math.ceil(max_steps / period), start // period))
    return calls


def _validation_steps(dataset: Any, batch_size: int) -> int:
    """The number of batches in one pass of `eval_batches` over ``dataset``.

    Keras needs it to read one pass from an endless generator; data with no
    length is counted once, by iterating it. An iterable of batches counts its
    batches.

    Raises:
        ValueError: If ``dataset`` is empty.
    """
    size = len(dataset) if hasattr(dataset, "__len__") else sum(1 for _ in dataset)
    if size == 0:
        raise ValueError("TrainingLoop.val_dataset is empty.")
    return size if is_batches(dataset) else math.ceil(size / batch_size)


def _repeat_eval(dataset: Any, batch_size: int) -> Iterator[Any]:
    """`eval_batches` over ``dataset``, pass after pass; ``fit`` reads one each time."""
    while True:
        yield from eval_batches(dataset, batch_size)


def _carry(
    model_op: Operator,
    step: int,
    loop: TrainingLoop,
    metrics: dict[str, float],
) -> Any:
    from pipekit_train.loop._loop import TrainerCarryState

    epoch = step // loop.steps_per_epoch if loop.steps_per_epoch else 0
    return TrainerCarryState(
        model=model_op, opt_state=None, step=step, epoch=epoch, metrics=metrics
    )


def _bridge(keras: Any) -> type:
    """The Keras callback that drives the loop (a class, since Keras is lazy)."""

    class _PipekitBridge(keras.callbacks.Callback):
        def __init__(
            self,
            loop: TrainingLoop,
            period: int,
            per_step: tuple[str, ...],
            feed: _checkpoint.Feed,
            mngr: Any,
            offset: int = 0,
        ) -> None:
            super().__init__()
            self.offset = offset
            self.loop = loop
            self.period = period
            self.per_step = per_step
            self.feed = feed
            self.mngr = mngr
            self._begun = False
            self.last_metrics: dict[str, float] = {}
            self.last_eval_metrics: dict[str, float] = {}
            self._means: dict[str, float] = {}

        def _step(self) -> int:
            """This run's step: the optimiser's count less the steps it came with."""
            return int(self.model.optimizer.iterations.numpy()) - self.offset

        def _state(self, metrics: dict[str, float]) -> Any:
            return _carry(self.loop.model_op, self._step(), self.loop, metrics)

        def begin(self) -> None:
            """Fire the loop's ``on_train_begin`` once, however many fit calls."""
            if not self._begun:
                self._begun = True
                _common.dispatch(
                    self.loop.callbacks,
                    "on_train_begin",
                    self.loop,
                    _carry(self.loop.model_op, self.feed.trained, self.loop, {}),
                )

        def on_train_begin(self, logs: Any = None) -> None:
            self.begin()

        def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
            step = self._step()
            if self.mngr is not None and self.mngr.should_save(step):
                _checkpoint.save(self.mngr, self.model, step, self.feed.state_at(step))

        def on_train_batch_end(self, batch: int, logs: Any = None) -> None:
            loop = self.loop
            step = self._step()
            self.feed.trained_through(step)
            means = {name: float(value) for name, value in (logs or {}).items()}
            metrics = self._own_values(batch, means)
            self.last_metrics = metrics
            stop = step >= loop.max_steps
            if loop.metric_writer is not None and step % loop.log_every_n_steps == 0:
                loop.metric_writer.write(step, metrics)
            state = self._state(metrics)
            _common.dispatch(loop.callbacks, "on_step_end", loop, state, metrics)
            if loop.steps_per_epoch and step % loop.steps_per_epoch == 0:
                _common.dispatch(loop.callbacks, "on_epoch_end", loop, state, metrics)
            if stop or _common.any_should_stop(loop.callbacks):
                self.model.stop_training = True

        def _own_values(self, batch: int, means: dict[str, float]) -> dict[str, float]:
            """Each step's own value of the metrics that Keras averages.

            Keras reports the running mean m_j after the j-th step of an epoch,
            so the j-th value is j m_j - (j - 1) m_{j-1}. Reading it off the
            means leaves Keras's own metrics alone, so its epoch logs, which a
            user's Keras callbacks read, stay the means of the epoch.
            """
            j = batch + 1
            values = dict(means)
            for name in self.per_step:
                if name not in means:
                    continue
                previous = self._means.get(name) if batch > 0 else None
                if previous is not None:
                    values[name] = j * means[name] - (j - 1) * previous
                self._means[name] = means[name]
            return values

        def on_test_end(self, logs: Any = None) -> None:
            loop = self.loop
            metrics = {
                name.removeprefix("val_"): float(value)
                for name, value in (logs or {}).items()
            }
            self.last_eval_metrics = metrics
            state = self._state(self.last_metrics)
            _common.dispatch(loop.callbacks, "on_eval_end", loop, state, metrics)
            if _common.any_should_stop(loop.callbacks):
                self.model.stop_training = True

    return _PipekitBridge

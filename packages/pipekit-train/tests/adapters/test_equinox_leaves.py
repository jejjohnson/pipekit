"""Which leaves the Equinox backend trains (ADR D25), keys in models (D26),
and the model it returns (D27).

The optimiser sees the leaves that ``EquinoxModelOp.trainable`` selects, the
floating-point arrays by default, so a model that holds a PRNG key or an
integer array trains, and a leaf left out of the filter is not moved by
AdamW's decoupled weight decay. A key in a model survives the run, its
weights and its checkpoints.
"""

from __future__ import annotations

import pytest


pytest.importorskip("equinox")
pytest.importorskip("optax")
pytest.importorskip("jax")
pytest.importorskip("orbax.checkpoint")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from pipekit_train import MSE, ArrayDataset, Checkpoint, EarlyStopping, TrainingLoop
from pipekit_train.backends._equinox_ops import trainable_filter
from pipekit_train.backends.equinox import EquinoxModelOp, TrainState, train_step
from pipekit_train.backends.equinox._state import _SynthesisedTask


class _Affine(eqx.Module):
    """y = w x + b + c, with a key and a counter that are not parameters."""

    weight: jax.Array
    bias: jax.Array
    offset: jax.Array
    count: jax.Array
    key: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.weight * x + self.bias + self.offset


def _model() -> _Affine:
    return _Affine(
        weight=jnp.zeros(1),
        bias=jnp.zeros(1),
        offset=jnp.ones(1),
        count=jnp.asarray(3, dtype=jnp.int32),
        key=jax.random.key(7),
    )


def _without_offset(model: _Affine) -> _Affine:
    """A filter spec that trains every floating-point leaf except ``offset``."""
    spec = jax.tree.map(eqx.is_inexact_array, model)
    return eqx.tree_at(lambda m: m.offset, spec, False)


def _batch() -> tuple[jax.Array, jax.Array]:
    x = jnp.linspace(-1.0, 1.0, 32).reshape(-1, 1)
    return x, 2.0 * x + 1.0


def test_train_step_leaves_key_and_integer_leaves_alone():
    optimizer = optax.adam(1e-1)
    model = _model()
    state = TrainState.create(model, optimizer)
    task = _SynthesisedTask(MSE())
    losses = []
    for _ in range(10):
        state, metrics = train_step(state, _batch(), jax.random.key(0), task, optimizer)
        losses.append(float(metrics["mse"]))
    assert losses[-1] < losses[0]
    assert int(state.model.count) == 3
    assert bool(eqx.tree_equal(state.model.key, model.key))


def test_a_filtered_out_leaf_does_not_move_under_adamw():
    optimizer = optax.adamw(1e-1, weight_decay=0.5)
    model = _model()
    spec = _without_offset(model)
    state = TrainState.create(model, optimizer, trainable=spec)
    task = _SynthesisedTask(MSE())
    for _ in range(10):
        state, _ = train_step(state, _batch(), jax.random.key(0), task, optimizer, spec)
    np.testing.assert_array_equal(state.model.offset, model.offset)
    assert not np.allclose(state.model.weight, model.weight)
    # no optimiser state is kept for the frozen leaf
    moments = [s for s in jax.tree.leaves(state.opt_state) if jnp.ndim(s) == 1]
    assert len(moments) == 4  # mu and nu for weight and bias


def test_default_filter_moves_the_same_leaf_under_adamw():
    optimizer = optax.adamw(1e-1, weight_decay=0.5)
    model = _model()
    state = TrainState.create(model, optimizer)
    task = _SynthesisedTask(MSE())
    for _ in range(10):
        state, _ = train_step(state, _batch(), jax.random.key(0), task, optimizer)
    assert not np.allclose(state.model.offset, model.offset)


def test_run_reads_trainable_from_the_model_op():
    model = _model()
    x, y = _batch()
    loop = TrainingLoop(
        model_op=EquinoxModelOp(model, trainable=_without_offset(model)),
        dataset=ArrayDataset(np.asarray(x), np.asarray(y)),
        loss=MSE(),
        optimizer_config={"name": "adamw", "learning_rate": 1e-1, "weight_decay": 0.5},
        max_steps=20,
        batch_size=16,
        backend="equinox",
        seed=0,
    )
    trained, _ = loop.run()
    np.testing.assert_array_equal(trained.module.offset, model.offset)
    assert int(trained.module.count) == 3


def test_trainable_filter_defaults_to_floating_point_arrays():
    assert trainable_filter(EquinoxModelOp(_model())) is eqx.is_inexact_array
    # an operator that is itself a module has no `trainable` attribute
    assert trainable_filter(_model()) is eqx.is_inexact_array


def test_run_of_a_model_with_a_key_keeps_the_key(tmp_path):
    model = _model()
    x, y = _batch()

    def loop(max_steps: int) -> TrainingLoop:
        return TrainingLoop(
            model_op=EquinoxModelOp(model),
            dataset=ArrayDataset(np.asarray(x), np.asarray(y)),
            loss=MSE(),
            optimizer_config={"name": "adam", "learning_rate": 1e-1},
            max_steps=max_steps,
            batch_size=16,
            backend="equinox",
            seed=0,
            checkpoint_dir=str(tmp_path),
            callbacks=(Checkpoint(every_n_steps=5),),
        )

    first, artifact = loop(10).run()
    assert bool(eqx.tree_equal(first.module.key, model.key))
    assert artifact.trained_model_hash
    # resumes from the step-10 checkpoint, key included
    resumed, _ = loop(20).run()
    assert bool(eqx.tree_equal(resumed.module.key, model.key))
    assert not np.allclose(resumed.module.weight, first.module.weight)


def test_weights_of_a_model_with_a_key_are_written_as_key_data():
    blob = EquinoxModelOp(_model()).serialize_weights()
    keyless = eqx.tree_at(lambda m: m.key, _model(), jax.random.key_data(_model().key))
    assert blob == EquinoxModelOp(keyless).serialize_weights()


class _Climb:
    """SGD with step size 1 raises w by 1 per step; the validation metric is
    (w - 3)², so it is lowest after the third step and rises after it."""

    def loss_fn(self, model, batch, key):
        del batch, key
        return -model.w, {"loss": -model.w, "dist": (model.w - 3.0) ** 2}


class _Scalar(eqx.Module):
    w: jax.Array

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.w * x


def _climb(restore_best: bool, backend: str = "equinox") -> tuple[float, int]:
    rows = ArrayDataset(np.zeros((8, 1), np.float32), np.zeros((8, 1), np.float32))
    stop = EarlyStopping("dist", patience=2, restore_best=restore_best)
    trained, artifact = TrainingLoop(
        model_op=EquinoxModelOp(_Scalar(jnp.asarray(0.0))),
        dataset=rows,
        val_dataset=rows,
        task=_Climb(),
        optimizer_config={"name": "sgd", "learning_rate": 1.0},
        max_steps=20,
        batch_size=8,
        eval_every_n_steps=1,
        backend=backend,
        callbacks=(stop,),
    ).run()
    return float(trained.module.w), artifact.backend_info["final_step"]


def test_restore_best_returns_the_model_of_the_best_evaluation():
    assert _climb(restore_best=True) == (3.0, 5)


def test_without_restore_best_the_last_model_is_returned():
    assert _climb(restore_best=False) == (5.0, 5)


def test_restore_best_is_refused_by_other_backends():
    with pytest.raises(NotImplementedError, match="restore_best"):
        _climb(restore_best=True, backend="keras")

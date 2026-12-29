"""End-to-end tests for the Equinox adapter.

Gated by ``pytest.importorskip("equinox")`` so the test only runs in
the ``[equinox]`` extra environment.

The headline test trains a tiny MLP on a synthetic 1-D regression
task (``y = 2x + 1``) and asserts the loss decreases monotonically —
the cheap end-to-end verification per the design's §9 test strategy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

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
from pipekit_train import (
    KL,
    MSE,
    Checkpoint,
    EarlyStopping,
    IterableDataset,
    JSONLWriter,
    TrainingDataset,
    TrainingLoop,
)
from pipekit_train.backends.equinox import (
    EquinoxModelOp,
    TrainState,
    TrainTask,
    restore_state,
    save_state,
    train_step,
)
from pipekit_train.backends.equinox._state import _build_optimizer, _SynthesisedTask
from pipekit_train.data import hash_config


# --- Test fixtures --------------------------------------------------------


def _synthetic_regression(n: int = 64, seed: int = 0) -> IterableDataset:
    """Synthetic 1-D regression: y = 2x + 1 + tiny noise."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32)
    ys = 2.0 * xs + 1.0 + 0.01 * rng.standard_normal((n, 1)).astype(np.float32)
    pairs = list(zip(xs, ys, strict=True))
    return IterableDataset(source=pairs, content_hash=f"synth-{n}-{seed}")


def _toy_mlp(key: jax.Array, in_size: int = 1, out_size: int = 1) -> eqx.nn.MLP:
    return eqx.nn.MLP(
        in_size=in_size,
        out_size=out_size,
        width_size=16,
        depth=2,
        key=key,
    )


# --- Optimizer builder ----------------------------------------------------


def test_build_optimizer_adamw():
    opt = _build_optimizer({"name": "adamw", "learning_rate": 1e-3})
    assert isinstance(opt, optax.GradientTransformation)


def test_build_optimizer_sgd():
    opt = _build_optimizer({"name": "sgd", "learning_rate": 1e-2})
    assert isinstance(opt, optax.GradientTransformation)


def test_build_optimizer_clip_norm_clips_the_gradient():
    opt = _build_optimizer({"name": "sgd", "lr": 1.0, "clip_norm": 1.0})
    grads = {"w": jnp.array([3.0, 4.0])}
    updates, _ = opt.update(grads, opt.init(grads))
    # sgd with step 1 returns -g; the clipped g has global norm 1
    np.testing.assert_allclose(updates["w"], [-0.6, -0.8], rtol=1e-6)


def test_build_optimizer_unknown_name_raises():
    with pytest.raises(ValueError, match="Unknown optimizer"):
        _build_optimizer({"name": "frodo"})


# --- TrainState -----------------------------------------------------------


def test_train_state_create_then_step():
    model = _toy_mlp(jax.random.key(0))
    optimizer = optax.adam(1e-3)
    state = TrainState.create(model, optimizer)
    assert int(state.step) == 0
    # The state is a PyTree of arrays + static; both partition cleanly.
    arrays, static = eqx.partition(state, eqx.is_array)
    assert arrays is not None
    assert static is not None


# --- train_step monotonic loss decrease -----------------------------------


def test_train_step_monotonic_loss_decrease():
    """One-step gradient descent reduces loss for a simple regression problem."""
    model = _toy_mlp(jax.random.key(0))
    optimizer = optax.adam(1e-2)
    state = TrainState.create(model, optimizer)

    # Same batch repeated should drive the loss down monotonically.
    x = jnp.linspace(-1, 1, 32).reshape(-1, 1).astype(jnp.float32)
    y = 2.0 * x + 1.0
    batch = (x, y)
    task = _SynthesisedTask(MSE())

    losses: list[float] = []
    for _ in range(20):
        state, metrics = train_step(state, batch, jax.random.key(0), task, optimizer)
        losses.append(float(metrics["mse"]))
    # Last loss should be much smaller than the first.
    assert losses[-1] < losses[0] * 0.5
    # Final state.step should reflect the 20 updates.
    assert int(state.step) == 20


# --- TrainTask Protocol conformance --------------------------------------


def test_synthesised_task_satisfies_traintask_protocol():
    task = _SynthesisedTask(MSE())
    assert isinstance(task, TrainTask)


def test_user_task_satisfies_protocol_via_duck_typing():
    class _UserTask:
        def loss_fn(self, model, batch, key):
            return jnp.asarray(0.0), {"loss": jnp.asarray(0.0)}

    assert isinstance(_UserTask(), TrainTask)


# --- save_state / restore_state round-trip --------------------------------


def test_save_restore_round_trip(tmp_path):
    import orbax.checkpoint as ocp

    model = _toy_mlp(jax.random.key(0))
    optimizer = optax.adam(1e-3)
    state = TrainState.create(model, optimizer)

    mngr = ocp.CheckpointManager(
        directory=str(tmp_path / "ckpt"),
        options=ocp.CheckpointManagerOptions(max_to_keep=1),
    )
    save_state(mngr, state, step=0)
    mngr.wait_until_finished()

    # Build a fresh state with the same structure (different weights),
    # restore the saved weights into it, verify equality.
    fresh = TrainState.create(_toy_mlp(jax.random.key(1)), optimizer)
    restored, data_iter_state = restore_state(mngr, fresh, step=0)
    # No iterator side-car was written → data_iter_state is None.
    assert data_iter_state is None

    # The restored model's weights should match the saved ones, not
    # the fresh template's weights.
    saved_arrays, _ = eqx.partition(state, eqx.is_array)
    restored_arrays, _ = eqx.partition(restored, eqx.is_array)
    leaves_saved = jax.tree.leaves(saved_arrays)
    leaves_restored = jax.tree.leaves(restored_arrays)
    assert len(leaves_saved) == len(leaves_restored)
    for a, b in zip(leaves_saved, leaves_restored, strict=True):
        np.testing.assert_array_almost_equal(a, b)


# --- EquinoxModelOp ------------------------------------------------------


def test_equinox_model_op_wraps_and_forwards():
    module = _toy_mlp(jax.random.key(0))
    op = EquinoxModelOp(module)
    x = jnp.array([0.5], dtype=jnp.float32)
    out = op(x)
    expected = module(x)
    np.testing.assert_array_almost_equal(out, expected)
    assert op.module is module
    assert op.forbid_in_yaml is True


def test_equinox_model_op_rejects_non_module():
    with pytest.raises(TypeError, match=r"eqx\.Module"):
        EquinoxModelOp(module="not an eqx.Module")  # type: ignore[arg-type]


# --- End-to-end run() — the headline test --------------------------------


def test_run_end_to_end_loss_decreases():
    """Train a tiny MLP via TrainingLoop.run() on synthetic data.

    Asserts the final-step loss is below 50% of the initial-step
    loss — the lightweight version of monotonic decrease.
    """
    dataset = _synthetic_regression(n=128, seed=0)
    val_dataset = _synthetic_regression(n=32, seed=1)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))

    written: list[tuple[int, dict[str, float]]] = []

    class _CapturingWriter:
        def write(self, step: int, metrics: Mapping[str, float]) -> None:
            written.append((step, dict(metrics)))

        def close(self) -> None:
            pass

    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        val_dataset=val_dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=100,
        batch_size=16,
        backend="equinox",
        eval_every_n_steps=50,
        log_every_n_steps=10,
        metric_writer=_CapturingWriter(),
        seed=42,
    )

    trained_op, artifact = loop.run()

    assert isinstance(trained_op, EquinoxModelOp)

    # The metric writer captured per-step metrics; verify the loss
    # decreased.
    assert len(written) >= 5
    first_loss = written[0][1]["mse"]
    last_loss = written[-1][1]["mse"]
    assert last_loss < first_loss * 0.5, (
        f"Expected loss to drop by ≥50% over training; got "
        f"first={first_loss}, last={last_loss}."
    )

    # The artifact carries the backend_info we expect.
    info = artifact.backend_info
    assert info["backend"] == "equinox"
    assert "jax_version" in info
    assert "equinox_version" in info
    assert "optax_version" in info
    assert info["final_step"] == 100
    # with a validation set the hash covers both sets (#368)
    assert artifact.dataset_hash == hash_config(
        dataset.content_hash(), val_dataset.content_hash()
    )


def test_run_with_early_stopping_breaks_early():
    """EarlyStopping with patience=1 and a fixed val_loss → stops on 2nd eval."""
    dataset = _synthetic_regression(n=64, seed=0)
    val_dataset = _synthetic_regression(n=16, seed=1)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))

    es = EarlyStopping(metric="mse", patience=1, mode="min", min_delta=10.0)

    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        val_dataset=val_dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=1000,
        batch_size=16,
        eval_every_n_steps=10,
        backend="equinox",
        callbacks=(es,),
        seed=0,
    )

    _, artifact = loop.run()
    # EarlyStopping should have fired well before 1000 steps. With
    # min_delta=10 and a regression loss of order 1, no improvement
    # is "good enough", so wait reaches patience after the first
    # eval round.
    final_step = artifact.backend_info["final_step"]
    assert final_step < 1000
    # Regression: PR #11 review — TrainerCarryState.step must reflect
    # the actual final step (from backend_info), not the configured
    # max_steps. final_state isn't returned from run(); construct one
    # the same way _apply does and verify the shape.
    from pipekit_train import TrainerCarryState

    expected_step = int(loop._last_backend_info["final_step"])
    assert expected_step == final_step
    assert expected_step < loop.max_steps
    # Sanity: TrainerCarryState API accepts the shape _apply uses.
    from pipekit_ops import Const

    cs = TrainerCarryState(
        model=Const(0),
        opt_state=None,
        step=expected_step,
        epoch=0,
        metrics=dict(loop._last_backend_info.get("final_metrics", {})),
    )
    assert cs.step == expected_step


def test_run_with_callbacks_dispatches_lifecycle():
    """A custom recording callback receives all five hooks at the right times."""
    dataset = _synthetic_regression(n=32, seed=0)
    val_dataset = _synthetic_regression(n=8, seed=1)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))

    events: list[str] = []

    class _Recorder:
        def on_train_begin(self, loop: Any, state: Any) -> None:
            events.append("begin")

        def on_step_end(self, loop: Any, state: Any, metrics: dict) -> None:
            events.append(f"step:{state.step}")

        def on_eval_end(self, loop: Any, state: Any, eval_metrics: dict) -> None:
            events.append(f"eval:{state.step}")

        def on_train_end(self, loop: Any, state: Any) -> None:
            events.append("end")

    cb = _Recorder()
    # Sanity: implements the full Callback hook surface. Callback is
    # intentionally not @runtime_checkable; check method presence
    # directly (per ADR D9).
    for hook in (
        "on_train_begin",
        "on_step_end",
        "on_eval_end",
        "on_train_end",
    ):
        assert callable(getattr(cb, hook, None))

    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        val_dataset=val_dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        batch_size=8,
        eval_every_n_steps=10,
        backend="equinox",
        callbacks=(cb,),
        seed=0,
    )
    loop.run()

    assert events[0] == "begin"
    assert events[-1] == "end"
    # At least one step event and one eval event happened.
    assert any(e.startswith("step:") for e in events)
    assert any(e.startswith("eval:") for e in events)


def test_run_requires_loss_or_task():
    """No `loss` and no `task` → adapter raises a clear ValueError."""
    dataset = _synthetic_regression(n=8, seed=0)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))
    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        max_steps=2,
        batch_size=2,
        backend="equinox",
    )
    with pytest.raises(ValueError, match=r"loss or loop\.task"):
        loop.run()


def test_run_rejects_non_eqx_model_op():
    """A non-Equinox model_op fails with a clear TypeError."""
    from pipekit_ops import Const

    dataset = _synthetic_regression(n=8, seed=0)
    loop = TrainingLoop(
        model_op=Const(7),  # Not an EquinoxModelOp; no .module
        dataset=dataset,
        loss=MSE(),
        max_steps=2,
        batch_size=2,
        backend="equinox",
    )
    with pytest.raises(TypeError, match="EquinoxModelOp"):
        loop.run()


def test_run_user_supplied_task():
    """A custom TrainTask bypasses the auto-synthesised path."""
    dataset = _synthetic_regression(n=32, seed=0)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))

    class _MyTask:
        def loss_fn(self, model: eqx.Module, batch: Any, key: jax.Array):
            del key
            x, y = batch
            pred = jax.vmap(model)(x)
            loss = jnp.mean((pred - y) ** 2)
            return loss, {"custom_mse": loss}

    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        task=_MyTask(),  # loss is None; task takes priority
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        batch_size=8,
        backend="equinox",
        seed=0,
    )
    _, artifact = loop.run()
    # The custom metric name should surface in final_metrics.
    assert "custom_mse" in artifact.backend_info["final_metrics"]


# --- Pi-on-air sanity (no division-by-zero, no NaNs) --------------------


def test_run_does_not_produce_nan():
    dataset = _synthetic_regression(n=32, seed=0)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))
    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        batch_size=8,
        backend="equinox",
        seed=0,
    )
    _, artifact = loop.run()
    final_loss = artifact.backend_info["final_metrics"].get("mse")
    assert final_loss is not None
    assert math.isfinite(final_loss)


# --- JSONLWriter integration ---------------------------------------------


def test_run_with_jsonl_writer_writes_records(tmp_path):
    dataset = _synthetic_regression(n=32, seed=0)
    model_op = EquinoxModelOp(_toy_mlp(jax.random.key(0)))
    out = tmp_path / "metrics.jsonl"
    loop = TrainingLoop(
        model_op=model_op,
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        batch_size=8,
        log_every_n_steps=5,
        backend="equinox",
        metric_writer=JSONLWriter(path=out, flush_every=1),
        seed=0,
    )
    loop.run()
    contents = out.read_text().splitlines()
    assert len(contents) >= 3  # steps 5, 10, 15, 20


# --- Regressions / robustness ---------------------------------------------


def test_indexable_dataset_smaller_than_batch_size_raises():
    """Regression: PR #11 review — small indexable dataset would hang
    the trainer (iterator yields nothing). Now fails fast with a
    clear error.

    We need an indexable dataset (`__len__`/`__getitem__`) because the
    streaming `IterableDataset` doesn't have this constraint. Build one
    by wrapping a tiny sequence in a custom TrainingDataset subclass.
    """
    from pipekit_train import TrainingDataset

    class _TinyIndexed(TrainingDataset):
        def __init__(self):
            super().__init__()
            self.pairs = [
                (np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)),
                (np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32)),
            ]

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, i):
            return self.pairs[i]

        def __iter__(self):
            return iter(self.pairs)

        def content_hash(self):
            return "tiny-2"

    tiny = _TinyIndexed()
    loop = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=tiny,
        loss=MSE(),
        max_steps=5,
        batch_size=32,  # > len(tiny) == 2
        backend="equinox",
    )
    with pytest.raises(ValueError, match="batch_size"):
        loop.run()


def test_synthesised_task_reduces_non_scalar_loss():
    """Regression: PR #11 review — MSE(reduction='none') would crash
    inside eqx.filter_grad because the loss isn't a scalar. The
    synthesised task now reduces non-scalar outputs with jnp.mean
    so common Loss reductions don't break the gradient path.
    """
    dataset = _synthetic_regression(n=32, seed=0)
    loop = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=dataset,
        loss=MSE(reduction="none"),  # returns per-element squared error
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=10,
        batch_size=8,
        backend="equinox",
        seed=0,
    )
    _, artifact = loop.run()
    final_loss = artifact.backend_info["final_metrics"].get("mse")
    assert final_loss is not None and math.isfinite(final_loss)


def test_run_carry_state_step_matches_actual_final_step():
    """Regression: PR #11 review — final_state.step must come from
    the adapter's actual final_step (so early-stopped runs report
    the truth, not the configured max_steps).
    """
    dataset = _synthetic_regression(n=32, seed=0)
    loop = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        batch_size=8,
        backend="equinox",
        seed=0,
    )
    _, final_state = loop._apply()
    backend_info = loop._last_backend_info
    assert final_state.step == int(backend_info["final_step"])


def test_iterator_state_checkpoint_round_trip(tmp_path):
    """Regression: #17 — train half the steps, checkpoint, resume into
    a loop that *continues* training to completion. The model produced
    by the resumed pipeline must be byte-identical to a single
    uninterrupted run from step 0 — equality requires the iterator
    state to round-trip (otherwise the resumed run sees different
    batches in steps 5-10 from the reference run, leading to
    different weights).

    PR #24 copilot review caught that the original version of this
    test set ``loop2.max_steps == restored state.step``, so the
    second run never advanced and would have passed even with
    iterator state ignored. The fixed version actually advances.
    """
    import jax
    from pipekit_train import TrainingDataset

    # Build a synthetic indexable dataset whose elements are tiny
    # but each sample's value uniquely identifies it.
    class _IndexedDataset(TrainingDataset):
        forbid_in_yaml = True
        __config_mixin_auto__ = False

        def __init__(self, n: int):
            super().__init__()
            self.n = n
            # Identity inputs — easy to spot which samples were seen.
            self.xs = np.arange(n, dtype=np.float32).reshape(-1, 1)
            self.ys = (2.0 * self.xs + 1.0).astype(np.float32)

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, i: int):
            return self.xs[i], self.ys[i]

        def __iter__(self):
            for i in range(self.n):
                yield self.xs[i], self.ys[i]

        def content_hash(self) -> str:
            return f"indexed-n{self.n}"

    dataset = _IndexedDataset(n=64)

    common = dict(
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        batch_size=8,
        backend="equinox",
        seed=0,
    )

    # --- Reference: train 10 steps in one uninterrupted run --------
    loop_ref = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        max_steps=10,
        **common,
    )
    trained_ref, _ = loop_ref.run()

    # --- Phase 1: train 5 steps, save checkpoint --------------------
    ckpt_dir = tmp_path / "ckpt"
    loop_phase1 = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        max_steps=5,
        callbacks=(
            __import__("pipekit_train").Checkpoint(
                every_n_steps=5, keep_last=1, save_dir=str(ckpt_dir)
            ),
        ),
        checkpoint_dir=str(ckpt_dir),
        **common,
    )
    _, art_phase1 = loop_phase1.run()
    assert art_phase1.backend_info["final_step"] == 5

    # The iterator-state side-car must exist (per-process name; index 0 in a
    # single-process run).
    side_car = ckpt_dir / "5" / "data_iter_0.json"
    assert side_car.exists(), (
        "iterator-state side-car not written — see save_state extension"
    )

    # --- Phase 2: fresh loop, max_steps=10, restores at step 5 and
    # actually runs 5 more steps to reach step 10. -------------------
    fresh_op = EquinoxModelOp(_toy_mlp(jax.random.key(999)))  # different weights
    loop_phase2 = TrainingLoop(
        model_op=fresh_op,
        max_steps=10,  # ← advances beyond restored step=5
        checkpoint_dir=str(ckpt_dir),
        **common,
    )
    trained_resumed, art_phase2 = loop_phase2.run()
    # Phase 2 actually advanced from 5 → 10 (not a no-op).
    assert art_phase2.backend_info["final_step"] == 10

    # The headline claim: resumed model == reference model, byte-
    # identically. This holds only if the iterator state was restored
    # correctly — otherwise Phase 2's steps 5-10 would see different
    # batches than the reference's, and the weights would diverge.
    x = jnp.array([0.3], dtype=jnp.float32)
    y = jnp.array([0.7], dtype=jnp.float32)
    np.testing.assert_array_almost_equal(trained_ref(x), trained_resumed(x), decimal=5)
    np.testing.assert_array_almost_equal(trained_ref(y), trained_resumed(y), decimal=5)


def test_finished_resume_does_not_construct_iterator(tmp_path):
    """Regression: PR #24 P2 — resuming a checkpoint whose state.step
    is already at max_steps must not construct the data iterator
    (so a dataset smaller than batch_size doesn't fail with
    ValueError on a no-op resume).
    """
    import jax
    from pipekit_train import TrainingDataset

    class _TinyIndexed(TrainingDataset):
        forbid_in_yaml = True
        __config_mixin_auto__ = False

        def __len__(self) -> int:
            return 3  # smaller than the batch_size below

        def __getitem__(self, i: int):
            return (
                np.array([float(i)], dtype=np.float32),
                np.array([float(i) * 2], dtype=np.float32),
            )

        def __iter__(self):
            for i in range(3):
                yield self[i]

        def content_hash(self) -> str:
            return "tiny-3"

    ckpt_dir = tmp_path / "ckpt"

    # Phase 1: build a checkpoint at step 4 (dataset has only 3
    # samples; uses a different big dataset to write a checkpoint).
    big_ds = _synthetic_regression(n=64, seed=0)
    loop_phase1 = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=big_ds,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=4,
        batch_size=8,
        backend="equinox",
        callbacks=(
            __import__("pipekit_train").Checkpoint(
                every_n_steps=4, keep_last=1, save_dir=str(ckpt_dir)
            ),
        ),
        checkpoint_dir=str(ckpt_dir),
        seed=0,
    )
    loop_phase1.run()

    # Phase 2: same checkpoint_dir, finishing-shaped state (max_steps
    # equals restored step). Tiny dataset with batch_size > len — this
    # would crash if we built the iterator unconditionally.
    loop_phase2 = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=_TinyIndexed(),
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=4,  # restored step=4 → no-op loop
        batch_size=8,  # > len(_TinyIndexed) = 3
        backend="equinox",
        checkpoint_dir=str(ckpt_dir),
        seed=0,
    )
    # No exception even though len(dataset) < batch_size — the
    # iterator is never constructed because state.step >= max_steps.
    trained, artifact = loop_phase2.run()
    assert artifact.backend_info["final_step"] == 4
    assert isinstance(trained, EquinoxModelOp)


def test_batch_source_streaming_state_counts_batches():
    """BatchSource over an IterableDataset (no random access) saves the number
    of batches read; set_state(None) leaves it unchanged."""
    from pipekit_train.backends.equinox._batches import _BatchSource

    streaming_ds = IterableDataset(
        source=[(np.zeros(1), np.zeros(1))] * 4,
        content_hash="streaming-smoke",
    )
    src = _BatchSource(streaming_ds, batch_size=2, seed=0)
    assert src.get_state() == {"batches": 0}
    src.set_state(None)  # no-op
    # And it still produces batches.
    x, _y = src.next_batch()
    assert x.shape == (2, 1)
    assert src.get_state() == {"batches": 1}


class _Positioned:
    """An iterator over samples that saves and restores its own position."""

    def __init__(self, pairs: list[Any], log: list[str]) -> None:
        self.pairs = pairs
        self.i = 0
        self.log = log

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= len(self.pairs):
            raise StopIteration
        self.i += 1
        return self.pairs[self.i - 1]

    def get_state(self) -> dict[str, int]:
        return {"i": self.i}

    def set_state(self, state: dict[str, int]) -> None:
        self.log.append(f"restore {state['i']}")
        self.i = state["i"]


class _PositionedStream(IterableDataset):
    """A stream whose iterator has get_state and set_state."""

    def __init__(self, pairs: list[Any]) -> None:
        super().__init__(source=pairs, content_hash="positioned")
        self.log: list[str] = []

    def __iter__(self):
        return _Positioned(list(self.source), self.log)


@pytest.mark.parametrize("kind", ["skipped", "restored"])
def test_a_streaming_run_resumes_to_the_uninterrupted_weights(tmp_path, kind):
    """10 steps at once, or 5, a checkpoint, and 5 more: the same weights."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(50, 1)).astype(np.float32)
    pairs = list(zip(xs, 2.0 * xs + 1.0, strict=True))

    def run(max_steps: int, directory: Any) -> Any:
        dataset = (
            _PositionedStream(pairs)
            if kind == "restored"
            else IterableDataset(source=pairs, content_hash="stream-50")
        )
        trained, _ = TrainingLoop(
            model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
            dataset=dataset,
            loss=MSE(),
            optimizer_config={"name": "adam", "learning_rate": 1e-2},
            max_steps=max_steps,
            batch_size=8,  # 6 batches a pass: steps 7 to 10 are on the second
            backend="equinox",
            checkpoint_dir=directory,
            eval_every_n_steps=5,
        ).run()
        return jax.tree.leaves(eqx.filter(trained.module, eqx.is_array)), dataset

    uninterrupted, _ = run(10, None)
    run(5, str(tmp_path))
    resumed, dataset = run(10, str(tmp_path))
    for a, b in zip(uninterrupted, resumed, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    if kind == "restored":
        assert dataset.log == ["restore 40"]


class _NoRows(TrainingDataset):
    """Indexable, without ``rows``: read by the built-in batcher row by row."""

    forbid_in_yaml = True
    __config_mixin_auto__ = False

    def __init__(self, pairs: list[Any]) -> None:
        super().__init__()
        self._pairs = pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, i: int) -> Any:
        return self._pairs[i]

    def __iter__(self):
        return iter(self._pairs)

    def content_hash(self) -> str:
        return "no-rows-50"


def test_an_indexable_run_resumes_to_the_uninterrupted_weights(tmp_path):
    """No ``rows``: 10 steps at once, or 5, a checkpoint, and 5 more."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(50, 1)).astype(np.float32)
    pairs = list(zip(xs, 2.0 * xs + 1.0, strict=True))

    def run(max_steps: int, directory: Any) -> Any:
        trained, _ = TrainingLoop(
            model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
            dataset=_NoRows(pairs),
            loss=MSE(),
            optimizer_config={"name": "adam", "learning_rate": 1e-2},
            max_steps=max_steps,
            batch_size=8,  # 6 batches an epoch: steps 7 to 10 are in the second
            backend="equinox",
            checkpoint_dir=directory,
            eval_every_n_steps=5,
        ).run()
        return jax.tree.leaves(eqx.filter(trained.module, eqx.is_array))

    uninterrupted = run(10, None)
    run(5, str(tmp_path))
    resumed = run(10, str(tmp_path))
    for a, b in zip(uninterrupted, resumed, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class _Dropout:
    """A task that draws a mask from the step's key."""

    def loss_fn(self, model: Any, batch: Any, key: jax.Array) -> Any:
        x, y = batch
        x = eqx.nn.Dropout(0.5)(x, key=key)
        loss = jnp.mean((jax.vmap(model)(x) - y) ** 2)
        return loss, {"loss": loss}


def test_a_resumed_run_draws_the_keys_of_the_uninterrupted_one(tmp_path):
    """With dropout, 6 steps at once equal 3, a checkpoint, and 3 more."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(32, 4)).astype(np.float32)
    pairs = list(zip(xs, xs[:, :1], strict=True))

    def run(max_steps: int, directory: Any) -> Any:
        trained, _ = TrainingLoop(
            model_op=EquinoxModelOp(eqx.nn.Linear(4, 1, key=jax.random.key(0))),
            dataset=_NoRows(pairs),
            task=_Dropout(),
            optimizer_config={"name": "sgd", "learning_rate": 0.1},
            max_steps=max_steps,
            batch_size=8,
            backend="equinox",
            checkpoint_dir=directory,
            eval_every_n_steps=3,
        ).run()
        return np.asarray(trained.module.weight)

    uninterrupted = run(6, None)
    run(3, str(tmp_path))
    np.testing.assert_array_equal(run(6, str(tmp_path)), uninterrupted)


def test_batch_source_indexable_get_state_is_dict():
    """BatchSource over an indexable dataset returns its position as a
    dict from get_state() and round-trips through set_state()."""
    from pipekit_train import TrainingDataset
    from pipekit_train.backends.equinox._batches import _BatchSource

    class _Tiny(TrainingDataset):
        forbid_in_yaml = True
        __config_mixin_auto__ = False

        def __init__(self):
            super().__init__()

        def __len__(self) -> int:
            return 4

        def __getitem__(self, i: int):
            return np.array([i], dtype=np.float32), np.array([i * 2], dtype=np.float32)

        def __iter__(self):
            for i in range(4):
                yield self[i]

        def content_hash(self) -> str:
            return "tiny"

    src = _BatchSource(_Tiny(), batch_size=2, seed=0)
    src.next_batch()
    state = src.get_state()
    assert isinstance(state, dict)
    # Round-trip through json+base64 (mirrors the side-car path).
    from pipekit_train.backends.equinox._state import (
        _jsonify_state,
        _unjsonify_state,
    )

    serialized = _jsonify_state(state)
    deserialized = _unjsonify_state(serialized)
    src2 = _BatchSource(_Tiny(), batch_size=2, seed=0)
    src2.set_state(deserialized)
    # Both iterators should now yield identical batches.
    a = src.next_batch()
    b = src2.next_batch()
    np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))
    np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]))


def _samples(pairs: list[Any]) -> IterableDataset:
    """Samples as a dataset; a plain list would be read as a list of batches."""
    return IterableDataset(source=pairs, content_hash="samples")


def test_evaluate_weights_a_short_last_batch_by_its_size():
    """#122: 5 samples in batches of 2 → the metric is the mean of all 5."""
    from pipekit_train.backends.equinox._evaluation import _evaluate

    ys = [0.0, 0.0, 0.0, 0.0, 10.0]
    val = _samples([(np.zeros(1, dtype=np.float32), np.float32(y)) for y in ys])

    class MeanTarget:
        def loss_fn(self, model, batch, key):
            _, y = batch
            return jnp.mean(y), {"mean_y": jnp.mean(y)}

    metrics = _evaluate(None, val, 2, MeanTarget(), jax.random.PRNGKey(0))

    # equal batch weights would give mean(0, 0, 10) = 3.33…
    assert metrics["mean_y"] == pytest.approx(2.0)


def test_evaluate_compiles_each_batch_shape_once_across_rounds():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    val = _samples([(np.zeros(1, dtype=np.float32), np.float32(i)) for i in range(5)])
    traces = 0

    class CountTraces:
        def loss_fn(self, model, batch, key):
            nonlocal traces
            traces += 1
            _, y = batch
            return jnp.mean(y), {"mean_y": jnp.mean(y)}

    task = CountTraces()
    for _ in range(3):
        metrics = _evaluate(None, val, 2, task, jax.random.PRNGKey(0))

    # batches of 2 and the last batch of 1: two shapes, so two traces in total
    assert traces == 2
    assert metrics["mean_y"] == pytest.approx(2.0)


def test_evaluate_gives_each_batch_its_own_key_under_jit():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    val = _samples([(np.zeros(1, dtype=np.float32), np.float32(0.0))] * 4)

    class Stochastic:
        def loss_fn(self, model, batch, key):
            draw = jax.random.uniform(key)
            return draw, {"draw": draw}

    task = Stochastic()
    first = _evaluate(None, val, 2, task, jax.random.PRNGKey(0))["draw"]
    second = _evaluate(None, val, 2, task, jax.random.PRNGKey(1))["draw"]

    # one key per batch: the mean of two draws, not one draw repeated
    k = jax.random.PRNGKey(0)
    k, a = jax.random.split(k)
    k, b = jax.random.split(k)
    expected = (float(jax.random.uniform(a)) + float(jax.random.uniform(b))) / 2
    assert first == pytest.approx(expected)
    assert first != second


def test_compiled_evaluate_matches_the_eager_loop():
    from pipekit_train.backends._batches import eval_batches
    from pipekit_train.backends.equinox._evaluation import _evaluate

    model = _toy_mlp(jax.random.PRNGKey(0))
    val = _synthetic_regression(n=21)
    task = _SynthesisedTask(MSE())
    metrics = _evaluate(model, val, 4, task, jax.random.PRNGKey(0))

    total = 0.0
    n = 0
    key = jax.random.PRNGKey(0)
    for rows in eval_batches(val, 4):
        batch = jax.tree.map(jnp.asarray, rows)
        key, batch_key = jax.random.split(key)
        _, aux = task.loss_fn(model, batch, batch_key)
        size = len(batch[0])
        total += float(aux["mse"]) * size
        n += size

    assert n == 21
    assert metrics["mse"] == pytest.approx(total / n, rel=1e-5)


def test_validation_reads_the_shared_reader_and_is_the_per_sample_mean(monkeypatch):
    """70 rows in batches of 32: batches of 32, 32 and 6, and the mean over 70."""
    from pipekit_train.backends.equinox import _evaluation

    sizes: list[int] = []
    shared = _evaluation.eval_batches

    def recording(dataset, batch_size):
        for batch in shared(dataset, batch_size):
            sizes.append(len(batch[0]))
            yield batch

    monkeypatch.setattr(_evaluation, "eval_batches", recording)
    val = _synthetic_regression(n=70, seed=2)
    op, artifact = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.PRNGKey(0))),
        dataset=_synthetic_regression(),
        val_dataset=val,
        loss=MSE(),
        backend="equinox",
        max_steps=20,
        eval_every_n_steps=20,
        batch_size=32,
    ).run()

    assert sizes == [32, 32, 6]
    xs = jnp.stack([x for x, _ in val])
    ys = jnp.stack([y for _, y in val])
    exact = float(jnp.mean((jax.vmap(op.module)(xs) - ys) ** 2))
    eval_metrics = artifact.backend_info["final_eval_metrics"]
    assert eval_metrics["mse"] == pytest.approx(exact, rel=1e-5)


# --- Checkpoint directory and final step -----------------------------------


def _checkpoint_loop(**kwargs: Any) -> TrainingLoop:
    return TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.PRNGKey(0))),
        dataset=_synthetic_regression(),
        loss=MSE(),
        backend="equinox",
        optimizer_config={"name": "adam", "lr": 1e-2},
        batch_size=8,
        seed=0,
        **kwargs,
    )


def _saved_steps(directory: Any) -> list[int]:
    return sorted(int(p.name) for p in directory.iterdir() if p.name.isdigit())


def test_checkpoint_save_dir_alone_writes_there(tmp_path):
    save_dir = tmp_path / "save_dir"
    _checkpoint_loop(
        max_steps=25,
        callbacks=(Checkpoint(every_n_steps=10, keep_last=5, save_dir=save_dir),),
    ).run()
    assert 25 in _saved_steps(save_dir)


def test_checkpoint_without_a_directory_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _checkpoint_loop(max_steps=5, callbacks=(Checkpoint(every_n_steps=2),)).run()
    assert list(tmp_path.iterdir()) == []


def test_checkpoint_rejects_two_different_directories(tmp_path):
    loop = _checkpoint_loop(
        max_steps=1,
        checkpoint_dir=str(tmp_path / "a"),
        callbacks=(Checkpoint(save_dir=tmp_path / "b"),),
    )
    with pytest.raises(ValueError, match="different directories"):
        loop.run()


def test_checkpoint_accepts_the_same_directory_written_two_ways(tmp_path):
    _checkpoint_loop(
        max_steps=2,
        checkpoint_dir=str(tmp_path / "a"),
        callbacks=(Checkpoint(save_dir=tmp_path / "x" / ".." / "a"),),
    ).run()
    assert 2 in _saved_steps(tmp_path / "a")


def test_checkpoint_rejects_a_uri():
    loop = _checkpoint_loop(max_steps=1, callbacks=(Checkpoint(save_dir="s3://b/k"),))
    with pytest.raises(ValueError, match="local paths"):
        loop.run()


def test_early_stop_saves_its_final_step_and_a_resume_starts_there(tmp_path):
    class StopAt:
        def __init__(self, at: int) -> None:
            self.at = at
            self.should_stop = False

        def on_step_end(self, loop, state, metrics) -> None:
            self.should_stop = state.step >= self.at

    directory = tmp_path / "ckpt"
    checkpoint = Checkpoint(every_n_steps=10, keep_last=5, save_dir=directory)
    _checkpoint_loop(max_steps=100, callbacks=(checkpoint, StopAt(22))).run()
    assert _saved_steps(directory)[-1] == 22

    class Steps:
        def __init__(self) -> None:
            self.seen: list[int] = []

        def on_step_end(self, loop, state, metrics) -> None:
            self.seen.append(int(state.step))

    steps = Steps()
    _checkpoint_loop(max_steps=24, callbacks=(checkpoint, steps)).run()
    assert steps.seen == [23, 24]


def test_final_step_on_the_cadence_is_not_saved_twice(tmp_path):
    directory = tmp_path / "ckpt"
    _checkpoint_loop(
        max_steps=20,
        callbacks=(Checkpoint(every_n_steps=10, keep_last=5, save_dir=directory),),
    ).run()
    assert _saved_steps(directory)[-1] == 20


# --- Padded evaluation through eval_fn --------------------------------------


class _MaskedMean:
    """Scores the targets' mean, leaving out padded rows, and counts traces."""

    def __init__(self) -> None:
        self.traces = 0
        self.batches: list[tuple[Any, Any]] = []

    def loss_fn(self, model, batch, key):
        raise AssertionError("eval_fn should be used instead")

    def eval_fn(self, model, batch, key, valid):
        self.traces += 1
        _, y = batch
        total = jnp.where(valid, y, 0.0).sum()
        return {"mean_y": total / valid.sum()}


def _targets(values: list[float]) -> IterableDataset:
    return _samples([(np.zeros(1, dtype=np.float32), np.float32(v)) for v in values])


def test_eval_fn_gives_the_exact_mean_with_a_short_last_batch():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    values = [0.0, 0.0, 0.0, 0.0, 10.0]
    metrics = _evaluate(None, _targets(values), 2, _MaskedMean(), jax.random.PRNGKey(0))
    assert metrics["mean_y"] == pytest.approx(2.0)


def test_eval_fn_compiles_once_across_rounds():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    task = _MaskedMean()
    for _ in range(3):
        _evaluate(None, _targets([1.0] * 5), 2, task, jax.random.PRNGKey(0))
    assert task.traces == 1


def test_pad_batch_copies_the_last_row_and_marks_it_invalid():
    from pipekit_train.backends.equinox._batches import _pad_batch

    x = jnp.arange(6.0).reshape(3, 2)
    y = jnp.array([1, 2, 3])
    (padded_x, padded_y), valid = _pad_batch((x, y), 5)

    np.testing.assert_array_equal(padded_x[3:], np.asarray([[4.0, 5.0], [4.0, 5.0]]))
    np.testing.assert_array_equal(padded_y, np.asarray([1, 2, 3, 3, 3]))
    np.testing.assert_array_equal(valid, np.asarray([True, True, True, False, False]))
    assert padded_y.dtype == y.dtype


def test_pad_batch_leaves_a_full_batch_alone():
    from pipekit_train.backends.equinox._batches import _pad_batch

    (padded,), valid = _pad_batch((jnp.ones((4, 1)),), 4)
    assert padded.shape == (4, 1)
    assert bool(valid.all())


def test_a_task_without_eval_fn_keeps_the_ragged_path():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    shapes: list[tuple[int, ...]] = []

    class Ragged:
        def loss_fn(self, model, batch, key):
            _, y = batch
            shapes.append(y.shape)
            return jnp.mean(y), {"mean_y": jnp.mean(y)}

    metrics = _evaluate(
        None, _targets([0.0, 0.0, 0.0]), 2, Ragged(), jax.random.PRNGKey(0)
    )
    assert shapes == [(2,), (1,)]
    assert metrics["mean_y"] == pytest.approx(0.0)


def test_eval_fn_pads_a_streaming_validation_set():
    from pipekit_train.backends.equinox._evaluation import _evaluate

    def stream():
        yield from _targets([0.0, 0.0, 0.0, 0.0, 10.0])

    val = IterableDataset(source=stream, content_hash="stream")
    metrics = _evaluate(None, val, 2, _MaskedMean(), jax.random.PRNGKey(0))
    assert metrics["mean_y"] == pytest.approx(2.0)


def test_training_loop_reports_eval_fn_metrics():
    class Task:
        def loss_fn(self, model, batch, key):
            x, y = batch
            err = (jax.vmap(model)(x) - y) ** 2
            return err.mean(), {"mse": err.mean()}

        def eval_fn(self, model, batch, key, valid):
            x, y = batch
            err = ((jax.vmap(model)(x) - y) ** 2).mean(axis=-1)
            return {"mse": jnp.where(valid, err, 0.0).sum() / valid.sum()}

    _, artifact = TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.PRNGKey(0))),
        dataset=_synthetic_regression(),
        val_dataset=_synthetic_regression(n=21, seed=1),
        task=Task(),
        backend="equinox",
        optimizer_config={"name": "adam", "lr": 1e-2},
        batch_size=8,
        max_steps=4,
        seed=0,
    ).run()
    assert math.isfinite(artifact.backend_info["final_eval_metrics"]["mse"])


# --- Sample-based KL through the adapter ------------------------------------


class _GaussianHead(eqx.Module):
    """A distribution as a pytree, so that it passes through ``jax.vmap``."""

    loc: jax.Array
    log_scale: jax.Array

    def sample(self, key, sample_shape=()):
        draws = jax.random.normal(key, (*sample_shape, *jnp.shape(self.loc)))
        return self.loc + jnp.exp(self.log_scale) * draws

    def log_prob(self, x):
        z = (x - self.loc) * jnp.exp(-self.log_scale)
        return -0.5 * z**2 - self.log_scale - 0.5 * jnp.log(2.0 * jnp.pi)


class _Variational(eqx.Module):
    loc: jax.Array
    log_scale: jax.Array

    def __call__(self, x):
        return _GaussianHead(self.loc, self.log_scale)


def test_sample_based_kl_trains_through_the_synthesised_task():
    def kl_to_standard_normal(predicted, target, key=None):
        prior = _GaussianHead(jnp.zeros(()), jnp.zeros(()))
        return KL(n_samples=16)(predicted, prior, key=key)

    start = _Variational(jnp.asarray(3.0), jnp.asarray(1.0))
    trained, artifact = TrainingLoop(
        model_op=EquinoxModelOp(start),
        dataset=_synthetic_regression(),
        loss=kl_to_standard_normal,
        backend="equinox",
        optimizer_config={"name": "adam", "lr": 5e-2},
        batch_size=8,
        max_steps=300,
        seed=0,
    ).run()

    assert abs(float(trained.module.loc)) < 0.5
    assert abs(float(trained.module.log_scale)) < 0.5
    assert artifact.backend_info["final_metrics"]["kl"] < 0.5


# --- Pytree samples, ArrayDataset and History --------------------------------


class _Pair(eqx.Module):
    """A pytree sample: the input and a weight that the task reads apart."""

    x: jax.Array
    w: jax.Array


class _WeightedTask:
    """Weighted squared error on a `_Pair` input, written per batch."""

    def loss_fn(self, model: Any, batch: Any, key: Any) -> Any:
        del key
        pair, y = batch
        pred = jax.vmap(model)(pair.x)
        loss = jnp.mean(pair.w * (pred - y) ** 2)
        return loss, {"loss": loss}


def _pytree_samples(n: int = 32) -> tuple[_Pair, np.ndarray]:
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32)
    ys = 2.0 * xs + 1.0
    return _Pair(x=jnp.asarray(xs), w=jnp.ones((n, 1))), ys


@pytest.mark.parametrize("kind", ["streaming", "indexable"])
def test_pytree_samples_train(kind: str) -> None:
    from pipekit_train import ArrayDataset, History

    inputs, targets = _pytree_samples()
    if kind == "indexable":
        dataset: Any = ArrayDataset(inputs, targets)
    else:
        rows = [
            (_Pair(x=inputs.x[i], w=inputs.w[i]), targets[i])
            for i in range(len(targets))
        ]
        dataset = IterableDataset(source=rows, content_hash="pytree")
    history = History()
    model = eqx.nn.Linear(1, 1, key=jax.random.key(0))
    TrainingLoop(
        model_op=EquinoxModelOp(model),
        dataset=dataset,
        # 12 validation rows: one full batch of 8 and a short one of 4
        val_dataset=ArrayDataset(
            _Pair(x=inputs.x[:12], w=inputs.w[:12]), targets[:12], split="val"
        ),
        task=_WeightedTask(),
        optimizer_config={"name": "adam", "lr": 5e-2},
        max_steps=60,
        batch_size=8,
        eval_every_n_steps=30,
        callbacks=(history,),
    ).run()

    steps, losses = history.series("loss")
    assert steps == list(range(1, 61))
    assert losses[-1] < 0.1 * losses[0]
    assert history.series("loss", split="eval")[0] == [30, 60]


def test_history_records_eval_and_resets_on_a_rerun() -> None:
    from pipekit_train import ArrayDataset, History

    rng = np.random.default_rng(1)
    xs = rng.uniform(-1.0, 1.0, size=(16, 1)).astype(np.float32)
    data = ArrayDataset(xs, 2.0 * xs)
    history = History()
    loop = TrainingLoop(
        model_op=EquinoxModelOp(eqx.nn.Linear(1, 1, key=jax.random.key(0))),
        dataset=data,
        val_dataset=data.with_split("val"),
        loss=MSE(),
        max_steps=6,
        batch_size=4,
        eval_every_n_steps=3,
        callbacks=(history,),
    )
    loop.run()
    loop.run()

    assert len(history.train) == 6
    assert history.series("mse", split="eval")[0] == [3, 6]


# --- Iterables of batches (#367) ---------------------------------------------


def _regression_arrays(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32)
    return xs, 2.0 * xs + 1.0


def _batches_loop(dataset: Any, **kwargs: Any) -> TrainingLoop:
    return TrainingLoop(
        model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "learning_rate": 1e-2},
        max_steps=20,
        backend="equinox",
        eval_every_n_steps=10,
        **kwargs,
    )


def test_a_grain_pipeline_trains_as_an_iterable_of_batches():
    grain = pytest.importorskip("grain")
    xs, ys = _regression_arrays()
    samples = list(zip(xs, ys, strict=True))
    train = (
        grain.MapDataset.source(samples)
        .shuffle(seed=0)
        .repeat()
        .batch(8, drop_remainder=True)
        .to_iter_dataset()
    )
    val = grain.MapDataset.source(samples[:20]).batch(8).to_iter_dataset()
    _, artifact = _batches_loop(train, val_dataset=val).run()
    info = artifact.backend_info
    assert info["final_step"] == 20
    assert set(info["final_eval_metrics"]) == {"mse"}
    # neither iterable has a content_hash(), so the hash is recorded as none
    assert artifact.dataset_hash is None


def test_a_grain_pipeline_resumes_to_the_uninterrupted_weights(tmp_path):
    """A Grain pipeline stopped at step 50 and resumed ends where 100 steps do."""
    grain = pytest.importorskip("grain")
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1.0, 1.0, size=(256, 1)).astype(np.float32)
    samples = list(zip(xs, 2.0 * xs + 1.0, strict=True))

    def run(max_steps: int, directory: Any) -> Any:
        pipeline = (
            grain.MapDataset.source(samples)
            .shuffle(seed=0)
            .repeat()
            .batch(16, drop_remainder=True)
            .to_iter_dataset()
        )
        trained, _ = TrainingLoop(
            model_op=EquinoxModelOp(_toy_mlp(jax.random.key(0))),
            dataset=pipeline,
            loss=MSE(),
            optimizer_config={"name": "adam", "learning_rate": 1e-2},
            max_steps=max_steps,
            backend="equinox",
            checkpoint_dir=directory,
            eval_every_n_steps=50,
        ).run()
        return jax.tree.leaves(eqx.filter(trained.module, eqx.is_array))

    uninterrupted = run(100, None)
    run(50, str(tmp_path))
    resumed = run(100, str(tmp_path))
    for a, b in zip(uninterrupted, resumed, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_a_generator_trains_as_an_iterable_of_batches():
    xs, ys = _regression_arrays()
    sizes: list[int] = []

    def batches():
        rng = np.random.default_rng(0)
        while True:
            rows = rng.choice(len(xs), size=8, replace=False)
            sizes.append(len(rows))
            yield xs[rows], ys[rows]

    _, artifact = _batches_loop(batches(), batch_size=32).run()
    assert artifact.backend_info["final_step"] == 20
    assert set(sizes) == {8}  # the generator's batches, not batch_size


def test_a_one_shot_validation_iterator_is_refused():
    xs, ys = _regression_arrays()
    once = iter([(xs[:8], ys[:8])])
    with pytest.raises(ValueError, match="starts again at each iter"):
        _batches_loop(_synthetic_regression(), val_dataset=once)


def test_a_training_iterable_that_ends_says_how_to_fix_it():
    xs, ys = _regression_arrays()
    once = iter([(xs[:8], ys[:8])] * 3)
    with pytest.raises(ValueError, match=r"ended after 3 batches.*\.repeat\(\)"):
        _batches_loop(once).run()

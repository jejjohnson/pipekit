"""Tests for `pipekit_train.loop` — TrainerCarryState, ValidationStep, TrainingLoop.

End-to-end Equinox adapter behaviour lives in
``tests/adapters/test_equinox.py``. These tests cover the layer-3
plumbing in isolation: state shape, validation aggregation, adapter
dispatch, artifact assembly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pipekit_ops import Const, Operator, StatefulOperator
from pipekit_train import (
    MSE,
    ArrayDataset,
    IterableDataset,
    MixtureDataset,
    TrainerCarryState,
    TrainingLoop,
    ValidationStep,
)


# --- Helpers --------------------------------------------------------------


class _IdentityModel(Operator):
    def _apply(self, x: Any) -> Any:
        return x


class _ScaleModel(Operator):
    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    def _apply(self, x: Any) -> Any:
        return x * self.factor


def _toy_dataset(n: int = 4) -> IterableDataset:
    pairs = [
        (np.array([i], dtype=float), np.array([i * 2], dtype=float)) for i in range(n)
    ]
    return IterableDataset(source=pairs, content_hash=f"toy-{n}")


# --- TrainerCarryState ----------------------------------------------------


def test_trainer_carry_state_default_fields():
    state = TrainerCarryState(model=Const(7), opt_state=None)
    assert state.step == 0
    assert state.epoch == 0
    assert state.metrics == {}
    assert state.rng is None


def test_trainer_carry_state_to_dict_is_json_safe():
    import json

    state = TrainerCarryState(
        model=Const(7),
        opt_state="opaque",
        step=10,
        epoch=1,
        metrics={"loss": 0.5},
        rng="rng_repr",
    )
    d = state.to_dict()
    # All values must be JSON-safe (no opaque objects).
    json.dumps(d)
    assert d["step"] == 10
    assert d["epoch"] == 1
    assert d["metrics"] == {"loss": 0.5}


# --- ValidationStep -------------------------------------------------------


def test_validation_step_averages_metrics():
    dataset = _toy_dataset(n=4)  # pairs: (i, 2i) for i in 0..3
    # Model predicts x*2 = correct target, so MSE = 0
    step = ValidationStep(
        model_op=_ScaleModel(factor=2.0),
        dataset=dataset,
        metrics=(MSE(),),
    )
    metrics = step()
    # Both the aux key ("mse") AND the class name ("MSE") are present —
    # ValidationStep surfaces the primary scalar under the metric class
    # name so that aux-less or differently-named metrics don't lose
    # their headline value (regression: PR #11 review).
    assert metrics["mse"] == pytest.approx(0.0)
    assert metrics["MSE"] == pytest.approx(0.0)


def test_validation_step_aggregates_aux_metrics():
    dataset = _toy_dataset(n=4)
    # Model predicts x * 3, target is x * 2 → diff per pair: x.
    # mse per pair: x^2 for x in [0, 1, 2, 3] → 0, 1, 4, 9 → mean 3.5
    step = ValidationStep(
        model_op=_ScaleModel(factor=3.0),
        dataset=dataset,
        metrics=(MSE(),),
    )
    metrics = step()
    assert metrics["mse"] == pytest.approx(3.5)
    assert metrics["MSE"] == pytest.approx(3.5)


def test_validation_step_surfaces_class_name_without_aux():
    """A metric that returns aux without echoing its primary scalar
    must still have a recoverable headline value under its class name.
    """

    class _ScalarOnlyMetric(Operator):
        """Returns (scalar, aux) where aux is differently named."""

        def _apply(self, predicted: Any, target: Any) -> tuple[Any, dict[str, Any]]:
            err = predicted - target
            mse = float((err * err).mean())
            # Aux uses a different key than 'mse' — this is the case
            # the regression test pins: the primary scalar must still
            # be recoverable under the class name.
            return mse, {"renamed_key": mse * 2}

    dataset = _toy_dataset(n=4)
    step = ValidationStep(
        model_op=_ScaleModel(factor=2.0),
        dataset=dataset,
        metrics=(_ScalarOnlyMetric(),),
    )
    metrics = step()
    # Primary scalar accessible under the class name.
    assert metrics["_ScalarOnlyMetric"] == pytest.approx(0.0)
    # Aux key also aggregated.
    assert metrics["renamed_key"] == pytest.approx(0.0)


def test_validation_step_empty_dataset_returns_empty():
    empty = IterableDataset(source=[], content_hash="empty")
    step = ValidationStep(
        model_op=_IdentityModel(),
        dataset=empty,
        metrics=(MSE(),),
    )
    assert step() == {}


def test_validation_step_rejects_bad_args():
    dataset = _toy_dataset()
    with pytest.raises(TypeError, match="Operator"):
        ValidationStep(
            model_op="not an op",  # type: ignore[arg-type]
            dataset=dataset,
            metrics=(MSE(),),
        )
    with pytest.raises(TypeError, match="TrainingDataset"):
        ValidationStep(
            model_op=_IdentityModel(),
            dataset="not a dataset",  # type: ignore[arg-type]
            metrics=(MSE(),),
        )
    with pytest.raises(ValueError, match="non-empty"):
        ValidationStep(
            model_op=_IdentityModel(),
            dataset=dataset,
            metrics=(),
        )


# --- TrainingLoop — construction & validation ----------------------------


def test_training_loop_is_stateful_operator():
    loop = TrainingLoop(
        model_op=_IdentityModel(),
        dataset=_toy_dataset(),
        loss=MSE(),
        max_steps=10,
        backend="equinox",
    )
    assert isinstance(loop, StatefulOperator)
    # Verify the class-level marker that pipekit_ops.Sequential uses.
    assert TrainingLoop._is_stateful is True


def test_training_loop_rejects_bad_model_op():
    with pytest.raises(TypeError, match="Operator"):
        TrainingLoop(
            model_op="not an op",  # type: ignore[arg-type]
            dataset=_toy_dataset(),
            loss=MSE(),
            max_steps=10,
        )


def test_training_loop_rejects_bad_dataset():
    with pytest.raises(TypeError, match="TrainingDataset or an iterable"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=42,  # type: ignore[arg-type]
            loss=MSE(),
            max_steps=10,
        )


def test_training_loop_rejects_bad_val_dataset():
    with pytest.raises(TypeError, match="TrainingDataset, an iterable"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=_toy_dataset(),
            val_dataset=42,  # type: ignore[arg-type]
            loss=MSE(),
            max_steps=10,
        )


def test_training_loop_rejects_bad_backend():
    with pytest.raises(ValueError, match="backend"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=_toy_dataset(),
            loss=MSE(),
            max_steps=10,
            backend="tensorflow",  # type: ignore[arg-type]
        )


def test_training_loop_rejects_nonpositive_max_steps():
    with pytest.raises(ValueError, match="max_steps"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=_toy_dataset(),
            loss=MSE(),
            max_steps=0,
        )


def test_training_loop_rejects_nonpositive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=_toy_dataset(),
            loss=MSE(),
            max_steps=10,
            batch_size=0,
        )


def test_training_loop_default_optimizer_config():
    loop = TrainingLoop(
        model_op=_IdentityModel(),
        dataset=_toy_dataset(),
        loss=MSE(),
        max_steps=10,
    )
    assert loop.optimizer_config == {"name": "adamw", "lr": 3e-4}


# --- TrainingLoop — adapter dispatch -------------------------------------


def test_training_loop_has_no_lightning_backend():
    with pytest.raises(ValueError, match="equinox"):
        TrainingLoop(
            model_op=_IdentityModel(),
            dataset=_toy_dataset(),
            loss=MSE(),
            max_steps=10,
            backend="lightning",
        )


def test_training_loop_dispatches_to_keras_with_clear_error():
    """An operator the Keras backend can't train is named; so is a missing extra."""
    loop = TrainingLoop(
        model_op=_IdentityModel(),
        dataset=_toy_dataset(),
        loss=MSE(),
        max_steps=10,
        backend="keras",
    )
    with pytest.raises(
        (TypeError, ImportError), match=r"KerasModelOp|pipekit-train\[keras"
    ):
        loop.run()


# --- TrainingLoop — config & artifact assembly ---------------------------


def test_training_loop_get_config_surfaces_key_fields():
    loop = TrainingLoop(
        model_op=_ScaleModel(),
        dataset=_toy_dataset(n=8),
        loss=MSE(),
        max_steps=42,
        backend="equinox",
        seed=7,
    )
    config = loop.get_config()
    assert config["model_op"] == "_ScaleModel"
    assert config["dataset"] == "IterableDataset"
    assert config["loss"] == "MSE"
    assert config["max_steps"] == 42
    assert config["seed"] == 7
    assert config["backend"] == "equinox"


def test_training_loop_build_artifact_returns_training_artifact():
    """`_build_artifact` returns a `pipekit_experiment.TrainingArtifact`."""
    from pipekit_experiment import TrainingArtifact

    loop = TrainingLoop(
        model_op=_ScaleModel(),
        dataset=_toy_dataset(),
        loss=MSE(),
        max_steps=10,
    )
    artifact = loop._build_artifact(
        trained_model_op=_ScaleModel(),
        backend_info={"backend": "equinox"},
    )
    assert isinstance(artifact, TrainingArtifact)
    assert artifact.dataset_hash == loop.dataset.content_hash()
    assert artifact.backend_info == {"backend": "equinox"}


def _artifact_hash(val_dataset: Any) -> str | None:
    loop = TrainingLoop(
        model_op=_ScaleModel(),
        dataset=_toy_dataset(),
        val_dataset=val_dataset,
        loss=MSE(),
        max_steps=10,
    )
    artifact = loop._build_artifact(_ScaleModel(), {"backend": "equinox"})
    return artifact.dataset_hash


def test_dataset_hash_covers_the_validation_set():
    """Two runs that differ only in their validation set get different hashes."""
    first = _artifact_hash(_toy_dataset(n=3))
    second = _artifact_hash(_toy_dataset(n=5))
    assert first != second
    assert first != _artifact_hash(None)


def test_dataset_hash_without_validation_is_the_training_hash():
    """Without a validation set the hash is the one `main` recorded."""
    assert _artifact_hash(None) == _toy_dataset().content_hash()


def _mixture(seed: int = 5) -> MixtureDataset:
    real = ArrayDataset(np.arange(12.0), np.arange(12.0))
    simulated = ArrayDataset(100.0 + np.arange(9.0), 100.0 + np.arange(9.0))
    return MixtureDataset([real, simulated], [0.5, 0.5], n_samples=40, seed=seed)


def test_mixture_dataset_hash_reaches_the_artifact():
    """A mixture records a hash that names its parts, unlike an iterable of batches."""
    loop = TrainingLoop(
        model_op=_ScaleModel(), dataset=_mixture(), loss=MSE(), max_steps=10
    )
    artifact = loop._build_artifact(_ScaleModel(), {"backend": "equinox"})
    assert artifact.dataset_hash is not None
    assert artifact.dataset_hash == _mixture().content_hash()
    assert artifact.dataset_hash != _mixture(seed=6).content_hash()


def test_mixture_dataset_resumes_on_the_next_batch():
    """The built-in batcher resumes a mixture on the batch an unbroken run reads."""
    from pipekit_train.backends._batches import BatchSource

    whole = BatchSource(_mixture(), 4, seed=2)
    seen = [whole.next_batch() for _ in range(3)]
    interrupted = BatchSource(_mixture(), 4, seed=2)
    interrupted.next_batch()
    state = interrupted.get_state()
    resumed = BatchSource(_mixture(), 4, seed=2)
    resumed.set_state(state)
    for expected in seen[1:]:
        np.testing.assert_array_equal(resumed.next_batch()[0], expected[0])


class _Ledger:
    """A callback that adds its own entries to the artifact."""

    def __init__(self, entries: Any) -> None:
        self.entries = entries

    def artifact_metadata(self) -> Any:
        return self.entries


class _Other(_Ledger):
    pass


def _artifact_with(*callbacks: Any):
    loop = TrainingLoop(
        model_op=_ScaleModel(),
        dataset=_toy_dataset(),
        loss=MSE(),
        max_steps=10,
        callbacks=callbacks,
    )
    return loop._build_artifact(_ScaleModel(), {"backend": "equinox"})


def test_callback_metadata_lands_under_the_class_name():
    artifact = _artifact_with(_Ledger({"a": 1}))
    assert artifact.metadata == {"_Ledger": {"a": 1}}


def test_callbacks_of_one_class_get_numbered_keys_in_order():
    artifact = _artifact_with(
        _Ledger({"a": 1}), _Other({"b": 2}), _Ledger({"a": 3}), _Ledger({"a": 4})
    )
    assert artifact.metadata == {
        "_Ledger": {"a": 1},
        "_Other": {"b": 2},
        "_Ledger#2": {"a": 3},
        "_Ledger#3": {"a": 4},
    }


def test_callback_metadata_must_be_json_and_names_the_callback():
    with pytest.raises(TypeError, match=r"_Ledger.*JSON-serialisable"):
        _artifact_with(_Ledger({"a": np.zeros(2)}))
    with pytest.raises(TypeError, match=r"_Other#2.*mapping"):
        _artifact_with(_Other({}), _Other([1, 2]))


def test_callbacks_without_the_method_leave_metadata_empty():
    class _OnlyStep:
        def on_step_end(self, loop: Any, state: Any, metrics: Any) -> None:
            return None

    assert _artifact_with().metadata == {}
    assert _artifact_with(_OnlyStep()).metadata == {}
    assert _artifact_with(_Ledger({})).metadata == {}


def test_callback_metadata_round_trips_through_save_and_load(tmp_path):
    from pipekit_experiment.artifacts import TrainingArtifact

    artifact = _artifact_with(_Ledger({"ledger_hash": "abc", "versions": 3}))
    artifact.save(tmp_path / "artifact")
    loaded = TrainingArtifact.load(tmp_path / "artifact")
    assert loaded.metadata == {"_Ledger": {"ledger_hash": "abc", "versions": 3}}


def test_training_loop_forbid_in_yaml():
    """TrainingLoop carries closures (model_op, dataset, callbacks) so
    is marked forbid_in_yaml = True."""
    assert TrainingLoop.forbid_in_yaml is True

"""fitted_state(): the learned attributes of an operator with their shapes (#455)."""

from __future__ import annotations

import numpy as np
import pytest
from pipekit_ops import FittedAttr, Identity, Operator, Sequential


class Standardise(Operator):
    """A toy fitted operator: learns a per-band mean and covariance."""

    def __init__(self, *, ddof: int = 0) -> None:
        self.ddof = ddof

    def fit(self, x: np.ndarray) -> Standardise:
        self.mean_ = x.mean(axis=0)
        self.cov_ = np.cov(x, rowvar=False, ddof=self.ddof)
        self.n_samples_ = x.shape[0]
        self.note_ = "not a value"  # strings are not fitted values
        self._cache_ = np.zeros(2)  # private: never reported
        return self

    def _apply(self, x: np.ndarray) -> np.ndarray:
        return x - self.mean_


def test_it_is_empty_before_fit_and_lists_every_value_after() -> None:
    op = Standardise()
    assert op.fitted_state() == {}
    assert op.is_fitted is False
    op.fit(np.ones((10, 4), dtype=np.float32))
    state = op.fitted_state()
    assert list(state) == ["mean_", "cov_", "n_samples_"]
    assert state["mean_"] == FittedAttr((4,), "float32", 16)
    assert state["cov_"].shape == (4, 4)
    assert state["n_samples_"] == FittedAttr((), "int64", 8)
    assert op.is_fitted is True


def test_nbytes_and_size_sum_for_a_footer() -> None:
    op = Standardise().fit(np.ones((10, 4)))
    state = op.fitted_state().values()
    assert sum(attr.size or 0 for attr in state) == 4 + 16 + 1
    assert sum(attr.nbytes or 0 for attr in state) == (4 + 16) * 8 + 8


def test_an_operator_that_learns_nothing_is_neither_fitted_nor_unfitted() -> None:
    assert Identity().fitted_state() == {}
    assert Identity().is_fitted is None


def test_a_container_is_fitted_when_every_child_that_fits_is() -> None:
    first, second = Standardise(), Standardise()
    pipe = Sequential([Identity(), first, second])
    assert pipe.is_fitted is False
    first.fit(np.ones((3, 2)))
    assert pipe.is_fitted is False
    second.fit(np.ones((3, 2)))
    assert pipe.is_fitted is True
    assert Sequential([Identity()]).is_fitted is None


def test_an_operator_can_override_what_it_reports() -> None:
    class Remote(Operator):
        def fit(self, x: object) -> Remote:
            return self

        def fitted_state(self) -> dict[str, FittedAttr]:
            return {"weights": FittedAttr((None, 8), "float32", None)}

        def _apply(self, x: object) -> object:
            return x

    state = Remote().fitted_state()
    assert state["weights"].size is None
    assert Remote().is_fitted is True


def test_an_unknown_size_leaves_nbytes_unknown() -> None:
    class Lazy:
        shape = (None, 3)
        dtype = np.dtype("float32")

    assert FittedAttr.of(Lazy()) == FittedAttr((None, 3), "float32", None)


def test_the_values_are_never_read() -> None:
    class Unreadable:
        shape = (2, 3)
        dtype = np.dtype("float64")

        def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
            raise AssertionError("read the values")

    assert FittedAttr.of(Unreadable()) == FittedAttr((2, 3), "float64", 48)


def test_a_traced_jax_attribute_reports_its_shape() -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    seen: list[FittedAttr] = []

    def learn(x: object) -> object:
        op = Standardise()
        op.mean_ = jnp.mean(x, axis=0)  # a tracer: no values to read
        seen.append(op.fitted_state()["mean_"])
        return op.mean_

    jax.jit(learn)(jnp.ones((5, 3), dtype=jnp.float32))
    assert seen == [FittedAttr((3,), "float32", 12)]


class Wrapper(Operator):
    """Learns a wrapped object, not an array, like the sklearn `Estimator`."""

    def __init__(self) -> None:
        self.estimator_: object = None

    def fit(self, x: np.ndarray) -> Wrapper:
        self.estimator_ = object()
        return self

    def _apply(self, x: np.ndarray) -> np.ndarray:
        return x


def test_learned_state_that_is_not_an_array_still_counts_as_fitted() -> None:
    op = Wrapper()
    assert op.is_fitted is False  # set to None in the constructor
    op.fit(np.zeros(2))
    assert op.fitted_state() == {}  # nothing with a shape to report
    assert op.is_fitted is True
    assert Sequential([op, Standardise().fit(np.ones((4, 2)))]).is_fitted is True

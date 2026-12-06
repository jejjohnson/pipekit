"""`cumulative_max`: the running maximum on NumPy, JAX and the array API standard."""

from __future__ import annotations

import importlib.util

import pytest


pytest.importorskip("array_api_compat")
strict = pytest.importorskip("array_api_strict")

import numpy as np
from pipekit_array.arrays import cumulative_max
from pipekit_ops import BackendError


needs_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="JAX is not installed"
)
RNG = np.random.default_rng(0)
X = RNG.normal(size=(3, 4, 5))


def reference(x: np.ndarray, axis: int, reverse: bool) -> np.ndarray:
    """The running maximum of NumPy, flipped for ``reverse``."""
    if reverse:
        return np.flip(np.maximum.accumulate(np.flip(x, axis), axis=axis), axis)
    return np.maximum.accumulate(x, axis=axis)


@pytest.mark.parametrize("axis", [-1, 0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_numpy_equals_maximum_accumulate(axis: int, reverse: bool) -> None:
    got = cumulative_max(X, axis=axis, reverse=reverse)
    assert isinstance(got, np.ndarray)
    np.testing.assert_array_equal(got, reference(X, axis, reverse))


def test_the_defaults_are_the_last_axis_and_forward() -> None:
    np.testing.assert_array_equal(cumulative_max(X), np.maximum.accumulate(X, axis=-1))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_numpy_keeps_the_dtype(dtype) -> None:
    x = (X * 10).astype(dtype)
    assert cumulative_max(x, axis=1).dtype == dtype


def test_a_nan_propagates_to_every_later_value() -> None:
    x = np.asarray([1.0, 3.0, np.nan, 2.0, 5.0])
    np.testing.assert_array_equal(cumulative_max(x), [1.0, 3.0, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(
        cumulative_max(x, reverse=True), [np.nan, np.nan, np.nan, 5.0, 5.0]
    )


def test_a_list_runs_as_numpy() -> None:
    assert cumulative_max([1, 3, 2]).tolist() == [1, 3, 3]


def test_a_value_that_is_no_array_raises() -> None:
    with pytest.raises(BackendError):
        cumulative_max(object())


@pytest.mark.parametrize("axis", [-1, 0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_the_array_api_loop_equals_numpy(axis: int, reverse: bool) -> None:
    got = cumulative_max(strict.asarray(X), axis=axis, reverse=reverse)
    assert isinstance(got, type(strict.asarray(X)))
    np.testing.assert_array_equal(np.asarray(got), reference(X, axis, reverse))


def test_the_array_api_loop_keeps_the_dtype_and_propagates_a_nan() -> None:
    ints = cumulative_max(strict.asarray([2, 1, 3], dtype=strict.int32))
    assert ints.dtype == strict.int32
    floats = strict.asarray([1.0, np.nan, 0.0], dtype=strict.float32)
    got = np.asarray(cumulative_max(floats))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, [1.0, np.nan, np.nan])


@needs_jax
@pytest.mark.parametrize("axis", [-1, 0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_jax_equals_lax_cummax(axis: int, reverse: bool) -> None:
    import jax

    x = jax.numpy.asarray(X)
    got = cumulative_max(x, axis=axis, reverse=reverse)
    assert isinstance(got, jax.Array)
    want = jax.lax.cummax(x, axis=axis % x.ndim, reverse=reverse)
    np.testing.assert_array_equal(got, want)
    x32 = X.astype(np.float32)
    np.testing.assert_array_equal(np.asarray(got), reference(x32, axis, reverse))


@needs_jax
def test_jax_keeps_the_dtype_propagates_a_nan_and_jits() -> None:
    import jax

    assert cumulative_max(jax.numpy.asarray([2, 1, 3], dtype="int32")).dtype == "int32"
    x = jax.numpy.asarray([1.0, np.nan, 0.0], dtype="float32")
    got = jax.jit(cumulative_max)(x)
    assert got.dtype == "float32"
    np.testing.assert_array_equal(np.asarray(got), [1.0, np.nan, np.nan])


def test_an_array_input_is_not_rebuilt(monkeypatch) -> None:
    """An array is used as given, so a torch tensor keeps its autograd graph."""
    import types

    from pipekit_array.arrays import _cumulative

    x = strict.asarray(X)
    xp = x.__array_namespace__()

    def refuse(*args, **kwargs):
        raise AssertionError("asarray was called on an array")

    proxy = types.ModuleType("proxy")
    for name in dir(xp):
        if not name.startswith("_"):
            setattr(proxy, name, getattr(xp, name))
    proxy.asarray = refuse
    monkeypatch.setattr(_cumulative, "namespace_of", lambda _: proxy)
    np.testing.assert_array_equal(
        np.asarray(cumulative_max(x)), reference(X, -1, False)
    )


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)
def test_a_torch_tensor_keeps_its_gradient() -> None:
    import torch

    x = torch.tensor([1.0, 3.0, 2.0], requires_grad=True)
    y = cumulative_max(x)
    assert y.requires_grad
    y.sum().backward()
    assert x.grad.tolist() == [1.0, 2.0, 0.0]

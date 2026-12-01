"""Each check of `pipekit_array.testing` passes on a right function and fails on
a wrong one."""

from __future__ import annotations

import importlib.util
import itertools
import subprocess
import sys
from typing import Any

import pytest


pytest.importorskip("array_api_compat")
strict = pytest.importorskip("array_api_strict")

import numpy as np
from pipekit_array.arrays import floating_inputs, like, table_like
from pipekit_array.kernels import elementwise
from pipekit_array.testing import (
    adjoint_error,
    array_kinds,
    assert_adjoint,
    assert_backends_agree,
    assert_equivariant,
    assert_finite_gradient,
    assert_grad_matches_fd,
    assert_idempotent,
    assert_invariant,
    assert_matches_oracle,
    assert_mean,
    assert_order,
    assert_refuses_dataarrays,
    assert_taylor,
    assert_traces,
    assert_uniform,
    assert_variance,
    equivariance_error,
    grad_fd_error,
    idempotence_error,
    invariant_ratio,
    ks_critical_value,
    ks_statistic,
    observed_order,
    oracle_error,
    taylor_slopes,
)


def _missing(library: str) -> bool:
    return importlib.util.find_spec(library) is None


needs_jax = pytest.mark.skipif(_missing("jax"), reason="JAX is not installed")
needs_xarray = pytest.mark.skipif(_missing("xarray"), reason="xarray is not installed")
SLOPE = 0.3
X = np.linspace(0.1, 2.0, 6).reshape(2, 3)
VALID = np.asarray([[True, False, True], [True, True, False]])


@pytest.fixture(autouse=True)
def x64():
    """JAX in its 64-bit mode, if it is installed."""
    if _missing("jax"):
        yield
        return
    import jax

    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@elementwise(n_outputs=2)
def toy(values, offset=0.0) -> Any:
    """sin(0.3 x) + o, and x²: an elementwise function."""
    xp, (values, offset) = floating_inputs(values, offset)
    return xp.sin(like(SLOPE, values, xp) * values) + offset, values**2


def toy_mean(values, valid) -> Any:
    """The mean of the valid samples: a function along an axis."""
    xp, (values,) = floating_inputs(values, params=(valid,))
    kept = xp.where(valid, values, xp.zeros_like(values))
    return xp.sum(kept, axis=-1) / xp.sum(xp.astype(valid, values.dtype), axis=-1)


def test_the_module_imports_neither_pytest_nor_another_library() -> None:
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from pipekit_array.testing import assert_matches_oracle, check_adapter\n"
        "assert_matches_oracle(np.ones(2), np.ones(2), rtol=0.0)\n"
        "names = {'pytest', 'jax', 'torch', 'dask', 'xarray', 'array_api_compat'}\n"
        "assert not names & set(sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_the_checks_run_on_numpy_alone() -> None:
    code = (
        "import sys\n"
        "for name in ('jax', 'torch', 'dask', 'xarray', 'array_api_strict'):\n"
        "    sys.modules[name] = None\n"
        "import importlib.util\n"
        "importlib.util.find_spec = lambda name: None\n"
        "import unittest\n"
        "import numpy as np\n"
        "import pipekit_array.testing as t\n"
        "assert [kind.name for kind in t.array_kinds()] == ['numpy']\n"
        "t.assert_backends_agree(np.sqrt, np.ones(2), labelled=True)\n"
        "for check in (\n"
        "    lambda: t.assert_traces(np.sqrt, np.ones(2)),\n"
        "    lambda: t.assert_grad_matches_fd(np.sqrt, np.ones(2)),\n"
        "    lambda: t.assert_finite_gradient(np.sqrt, np.ones(2)),\n"
        "    lambda: t.assert_invariant(np.sum, np.sqrt, np.ones(2)),\n"
        "    lambda: t.grad_fd_error(np.sqrt, np.ones(2)),\n"
        "    lambda: t.invariant_ratio(np.sum, np.sqrt, np.ones(2)),\n"
        "    lambda: t.assert_taylor(np.sum, np.ones(2)),\n"
        "    lambda: t.taylor_slopes(np.sum, np.ones(2)),\n"
        "    lambda: t.assert_refuses_dataarrays(np.sqrt, np.ones(2)),\n"
        "):\n"
        "    try:\n"
        "        check()\n"
        "    except unittest.SkipTest:\n"
        "        continue\n"
        "    raise SystemExit('a check did not skip')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# --- right functions pass ---


def test_every_check_on_a_right_function() -> None:
    assert_matches_oracle(toy(X)[0], np.sin(SLOPE * X), rtol=1e-15)
    assert_backends_agree(toy, X, np.asarray([1.0, 2.0, 3.0]), labelled=True)
    assert_backends_agree(toy_mean, X, VALID)


@needs_jax
def test_every_check_of_jax_on_a_right_function() -> None:
    assert_traces(toy, X, np.asarray([1.0, 2.0]))
    assert_traces(toy_mean, X, VALID)
    assert_traces(lambda tree: {"out": tree["x"] * 2.0}, {"x": X})
    assert_grad_matches_fd(lambda x: toy(x)[0], X)
    assert_grad_matches_fd(lambda tree: tree["x"] * tree["y"], {"x": X, "y": X})
    assert_finite_gradient(lambda x: toy_mean(x, VALID), X)


@needs_xarray
def test_refusing_dataarrays() -> None:
    assert_refuses_dataarrays(toy_mean, X, VALID)
    with pytest.raises(AssertionError, match="argument 0 accepted"):
        assert_refuses_dataarrays(lambda x: x, X)


# --- the oracle and the adjoint ---


def test_an_oracle_names_the_worst_index() -> None:
    with pytest.raises(AssertionError, match=r"worst at index \(1,\)"):
        assert_matches_oracle([1.0, 2.5], [1.0, 2.0], rtol=1e-12)


def test_an_oracle_matches_nan_and_infinity_only_with_themselves() -> None:
    assert_matches_oracle([np.nan, np.inf], [np.nan, np.inf], rtol=0.0)
    bad = [([np.nan], [1.0]), ([1.0], [np.nan]), ([np.inf], [1.0]), ([1.0], [np.inf])]
    for actual, expected in bad:
        for rtol in (0.0, 1.0):
            with pytest.raises(AssertionError):
                assert_matches_oracle(actual, expected, rtol=rtol)


def test_an_oracle_masks_and_compares_integers_exactly() -> None:
    assert_matches_oracle([1.0, 9.0], [1.0, 2.0], rtol=0.0, where=[True, False])
    with pytest.raises(AssertionError):
        assert_matches_oracle([1], [2], rtol=10.0)
    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_matches_oracle([1.0], [[1.0]], rtol=0.0)


def test_the_adjoint_of_the_wrong_matrix() -> None:
    h = np.random.default_rng(0).normal(size=(3, 4))
    assert_adjoint(lambda x: h @ x, lambda r: h.T @ r, 4, 3)
    with pytest.raises(AssertionError, match="dot-product"):
        assert_adjoint(lambda x: h @ x, lambda r: 1.1 * h.T @ r, 4, 3)
    with pytest.raises(AssertionError, match="r has shape"):
        assert_adjoint(lambda x: h @ x, lambda r: r, 4, 3)
    with pytest.raises(AssertionError, match="H x has shape"):
        assert_adjoint(lambda x: x, lambda r: h.T @ r, 4, 3)


# --- the structure of a function ---

STATE = np.random.default_rng(1).standard_normal((8, 12))


def centred(x, xp=np):
    """A centred difference along the first axis of a periodic box."""
    return xp.roll(x, -1, axis=0) - xp.roll(x, 1, axis=0)


def second_difference(x, xp=np):
    """A periodic second difference along the last axis."""
    return xp.roll(x, 1, axis=-1) - 2.0 * x + xp.roll(x, -1, axis=-1)


def one_wrong_column(x, xp=np):
    """The periodic second difference, halved in column 3."""
    second = second_difference(x, xp)
    weight = np.ones(x.shape[-1])
    weight[3] = 0.5
    return second * table_like(weight, x, xp)


@needs_jax
def test_a_conserving_field_and_one_with_a_wrong_edge_row() -> None:
    import jax.numpy as jnp

    def wrong_edge(x):
        return centred(x, jnp).at[-1].multiply(0.5)

    assert_invariant(jnp.sum, lambda x: centred(x, jnp), STATE)
    # a nonlinear invariant: an antisymmetric field also conserves 1/2 sum x^2
    assert_invariant(lambda x: 0.5 * jnp.sum(x**2), lambda x: centred(x, jnp), STATE)
    with pytest.raises(AssertionError, match=r"rho = .* > rtol 1e-14"):
        assert_invariant(jnp.sum, wrong_edge, STATE)


@needs_jax
def test_an_invariant_of_a_pytree_and_of_a_resting_state() -> None:
    import jax.numpy as jnp

    state = {"h": STATE, "u": STATE[::-1]}

    def tendency(s):
        return {"h": centred(s["h"], jnp), "u": 3.0 * s["u"]}

    assert_invariant(lambda s: jnp.sum(s["h"]), tendency, state)
    with pytest.raises(AssertionError, match="rho"):
        assert_invariant(lambda s: jnp.sum(s["u"]), tendency, state)
    # every product is zero: nothing to conserve, so it passes
    assert_invariant(jnp.sum, lambda x: 0.0 * x, STATE)
    with pytest.raises(AssertionError, match="entries"):
        assert_invariant(jnp.sum, lambda x: x[0], STATE)


def test_a_periodic_stencil_and_one_with_a_wrong_column() -> None:
    def shift(x):
        return np.roll(x, 5, axis=-1)

    assert_equivariant(second_difference, shift, STATE)
    with pytest.raises(AssertionError, match="equivariance test failed"):
        assert_equivariant(one_wrong_column, shift, STATE)


def test_a_reflection_needs_its_own_output_transform() -> None:
    # f(flip x) = -flip f(x) for a centred difference
    assert_equivariant(centred, np.flipud, STATE, transform_out=lambda y: -np.flipud(y))
    with pytest.raises(AssertionError, match="equivariance"):
        assert_equivariant(centred, np.flipud, STATE)


def test_a_projection_and_a_contraction() -> None:
    assert_idempotent(lambda x: np.clip(x, -0.5, 0.5), STATE)
    with pytest.raises(AssertionError, match="idempotence test failed"):
        assert_idempotent(lambda x: 0.5 * x, STATE)


def test_structure_checks_of_pytrees() -> None:
    state = {"h": STATE, "uv": (STATE, 2.0 * STATE)}

    def roll_all(tree):
        return {
            "h": np.roll(tree["h"], 2, 0),
            "uv": tuple(np.roll(a, 2, 0) for a in tree["uv"]),
        }

    def tendency(tree):
        return {"h": centred(tree["h"]), "uv": tuple(centred(a) for a in tree["uv"])}

    assert_equivariant(tendency, roll_all, state)
    assert_idempotent(lambda tree: {"h": np.abs(tree["h"]), "uv": tree["uv"]}, state)
    with pytest.raises(AssertionError, match="idempotence"):
        assert_idempotent(
            lambda tree: {"h": tree["h"], "uv": (tree["uv"][1], tree["uv"][0])}, state
        )
    with pytest.raises(AssertionError, match="tree"):
        assert_equivariant(
            lambda tree: tree["h"],
            lambda tree: tree,
            state,
            transform_out=lambda y: [y],
        )


def test_structure_checks_refuse_nan_and_another_shape() -> None:
    with pytest.raises(AssertionError, match="idempotence"):
        assert_idempotent(lambda x: x * np.nan, STATE)
    with pytest.raises(AssertionError, match="shape"):
        assert_equivariant(
            lambda x: x, lambda x: x, STATE, transform_out=lambda y: y[:-1]
        )


@pytest.mark.parametrize(
    "kind",
    [kind for kind in array_kinds() if kind.name != "xarray"],
    ids=lambda kind: kind.name,
)
def test_structure_checks_on_every_library(kind) -> None:
    x = kind.make(STATE)

    def stencil(x):
        xp, (x,) = floating_inputs(x)
        return second_difference(x, xp)

    def wrong(x):
        xp, (x,) = floating_inputs(x)
        return one_wrong_column(x, xp)

    def clip(x):
        xp, (x,) = floating_inputs(x)
        return xp.clip(x, -0.5, 0.5)

    def shift(x):
        xp, (x,) = floating_inputs(x)
        return xp.roll(x, 5, axis=-1)

    assert_equivariant(stencil, shift, x)
    assert_idempotent(clip, x)
    with pytest.raises(AssertionError, match="equivariance"):
        assert_equivariant(wrong, shift, x)
    with pytest.raises(AssertionError, match="idempotence"):
        assert_idempotent(lambda x: 0.5 * x, x)


# --- the measurements ---


def test_the_oracle_error_of_an_exact_and_a_known_case() -> None:
    assert oracle_error(X, X) == 0.0
    assert oracle_error([1.0, 2.2], [1.0, 2.0]) == pytest.approx(0.1, rel=1e-12)
    # a reference of zeros leaves the absolute error
    assert oracle_error([0.5, 0.0], [0.0, 0.0]) == 0.5
    assert oracle_error([np.nan, np.inf], [np.nan, np.inf]) == 0.0
    assert oracle_error([np.nan], [1.0]) == np.inf
    with pytest.raises(AssertionError, match="shape mismatch"):
        oracle_error([1.0], [[1.0]])


def test_the_adjoint_error_of_an_exact_and_a_known_case() -> None:
    h = np.random.default_rng(0).normal(size=(3, 4))
    assert adjoint_error(lambda x: h @ x, lambda r: h.T @ r, 4, 3) < 1e-15
    # G = 1.1 Hᵀ: the error is 0.1 |⟨Hx, r⟩| / (1.1 ‖x‖ ‖Hᵀr‖), on the same draws
    rng = np.random.default_rng(0)
    x, r = rng.standard_normal(4), rng.standard_normal(3)
    lhs = (h @ x) @ r
    scale = max(
        np.linalg.norm(h @ x) * np.linalg.norm(r),
        np.linalg.norm(x) * np.linalg.norm(1.1 * h.T @ r),
    )
    got = adjoint_error(lambda x: h @ x, lambda r: 1.1 * h.T @ r, 4, 3)
    assert got == pytest.approx(0.1 * abs(lhs) / scale, rel=1e-10)
    with pytest.raises(AssertionError, match="H x has shape"):
        adjoint_error(lambda x: x, lambda r: h.T @ r, 4, 3)


def test_the_structure_errors_of_exact_and_known_cases() -> None:
    def shift(x):
        return np.roll(x, 5, axis=-1)

    assert equivariance_error(second_difference, shift, STATE) == 0.0
    assert idempotence_error(lambda x: np.clip(x, -0.5, 0.5), STATE) == 0.0
    # f(x) = w x with w = (1, 2): f(S 1) = (1, 2), S f(1) = (2, 1), max |f(1)| = 2
    weights = np.asarray([1.0, 2.0])
    error = equivariance_error(lambda x: weights * x, np.flip, np.ones(2))
    assert error == 0.5
    # B(x) = x / 2: max |x/4 - x/2| / max |x/2| = 1/2
    assert idempotence_error(lambda x: 0.5 * x, np.asarray([2.0, -4.0])) == 0.5
    # f(x) = 0 everywhere leaves the absolute error
    assert idempotence_error(lambda x: 0.0 * x, STATE) == 0.0


@needs_jax
def test_the_gradient_errors_of_exact_and_known_cases() -> None:
    import jax
    import jax.numpy as jnp

    assert grad_fd_error(lambda x: x**2, X) < 1e-9
    # a cut gradient: J = diag(x), J_fd = diag(2x), so the error is 1/2
    cut = grad_fd_error(lambda x: jax.lax.stop_gradient(x) * x, X)
    assert cut == pytest.approx(0.5, rel=1e-8)

    assert invariant_ratio(jnp.sum, lambda x: centred(x, jnp), STATE) < 1e-14
    # g = (1, 1), f = (1, -1/2): rho = (1/2) / (3/2)
    ratio = invariant_ratio(jnp.sum, lambda x: jnp.asarray([1.0, -0.5]), np.ones(2))
    assert ratio == pytest.approx(1.0 / 3.0, rel=1e-15)


@needs_jax
def test_a_gradient_checked_at_some_entries() -> None:
    import jax

    def wrong_at_zero(x):
        # the derivative by x[0] is cut; the others are right
        return x.at[0].set(jax.lax.stop_gradient(x[0]) * x[0]) ** 2

    point = np.linspace(0.5, 1.5, 4)
    assert grad_fd_error(wrong_at_zero, point, indices=[1, 2, 3]) < 1e-9
    assert grad_fd_error(wrong_at_zero, point, indices=[0]) > 0.1
    assert_grad_matches_fd(wrong_at_zero, point, indices=[1, 3])
    with pytest.raises(AssertionError, match="out of tolerance"):
        assert_grad_matches_fd(wrong_at_zero, point)
    with pytest.raises(AssertionError, match="out of tolerance"):
        assert_grad_matches_fd(wrong_at_zero, point, indices=[0, 2])


@needs_jax
def test_the_taylor_slopes_of_right_derivatives() -> None:
    import jax.numpy as jnp

    point = np.linspace(0.2, 1.4, 6)
    slopes = taylor_slopes(lambda x: jnp.sin(x).sum(), point)
    assert slopes.shape == (3,)
    np.testing.assert_allclose(slopes, 2.0, atol=0.05)
    # f(x) = x·Ax / 2 has r(ε) = ε² v·Av / 2 exactly
    root = np.random.default_rng(1).standard_normal((6, 6))
    hessian = root @ root.T
    slopes = taylor_slopes(lambda x: 0.5 * x @ hessian @ x, point, seed=3)
    np.testing.assert_allclose(slopes, 2.0, atol=0.05)
    assert_taylor(lambda x: jnp.sin(x).sum(), point)
    # a pytree in, a pytree out
    assert_taylor(lambda t: {"y": jnp.sin(t["u"]) * t["v"]}, {"u": X, "v": X})


@needs_jax
def test_a_wrong_derivative_has_a_taylor_slope_of_one() -> None:
    import jax
    import jax.numpy as jnp

    @jax.custom_jvp
    def wrong(x):
        return jnp.sin(x).sum()

    @wrong.defjvp
    def _(primals, tangents):
        (x,), (v,) = primals, tangents
        return wrong(x), jnp.sum(2.0 * jnp.cos(x) * v)

    point = np.linspace(0.2, 1.4, 6)
    np.testing.assert_allclose(taylor_slopes(wrong, point), 1.0, atol=0.05)
    with pytest.raises(AssertionError, match=r"slopes of log r\(eps\) are \[1\.0"):
        assert_taylor(wrong, point)


@needs_jax
def test_a_linear_function_passes_on_its_zero_remainder() -> None:
    matrix = np.random.default_rng(2).standard_normal((30, 40))
    point = np.linspace(-1.0, 1.0, 40)
    assert_taylor(lambda x: matrix @ x, point)
    assert_taylor(lambda x: 3.0 * x, point)
    assert_taylor(lambda x: matrix @ x, np.zeros(40))


@needs_jax
def test_the_taylor_test_runs_fn_once_per_step_and_once_for_the_jvp() -> None:
    import jax.numpy as jnp

    calls = itertools.count()

    def counted(x):
        next(calls)
        return jnp.sin(x).sum()

    steps = (1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4)
    taylor_slopes(counted, np.linspace(0.2, 1.4, 6), steps=steps)
    assert next(calls) == len(steps) + 1


# --- the order of convergence ---


@pytest.mark.parametrize("order", [1, 2, 4])
def test_the_observed_order_of_errors_c_delta_to_the_p(order) -> None:
    spacings = 0.1 / 2.0 ** np.arange(5)
    orders = observed_order(3.0 * spacings**order)
    np.testing.assert_allclose(orders, order, rtol=0.0, atol=1e-12)
    # a ratio of 3 between levels
    orders = observed_order(3.0 * (0.1 / 3.0 ** np.arange(4)) ** order, ratio=3.0)
    np.testing.assert_allclose(orders, order, rtol=0.0, atol=1e-12)


def _decay_error(step: str, dt: float) -> float:
    """|x(1) - e⁻¹| for x' = -x, x(0) = 1, by Euler or Heun with step dt."""
    x = 1.0
    for _ in range(round(1.0 / dt)):
        if step == "euler":
            x = x - dt * x
        else:
            guess = x - dt * x
            x = x - 0.5 * dt * (x + guess)
    return abs(x - np.exp(-1.0))


@pytest.mark.parametrize(("step", "order"), [("euler", 1), ("heun", 2)])
def test_euler_and_heun_converge_with_their_orders(step, order) -> None:
    errors = [_decay_error(step, 0.1 / 2**level) for level in range(4)]
    assert abs(observed_order(errors)[-1] - order) < 0.2
    assert_order(errors, expected=order, at_least=False)
    # Euler is not second order, and Heun not third
    with pytest.raises(AssertionError, match="last observed order is"):
        assert_order(errors, expected=order + 1)


def test_an_order_above_the_expected_one() -> None:
    errors = 1e-3 * (0.5 ** np.arange(4)) ** 3
    assert_order(errors, expected=2)
    with pytest.raises(AssertionError, match=r"not 2 \+- 0\.2; the orders are"):
        assert_order(errors, expected=2, at_least=False)


@pytest.mark.parametrize(
    ("errors", "message"),
    [
        ([1e-2, 0.0, 1e-4], "error at level 1 is 0.0"),
        ([1e-2, 1e-3, np.nan], "error at level 2 is nan"),
        ([np.inf, 1e-3], "error at level 0 is inf"),
        ([1e-2], "two errors or more"),
    ],
)
def test_an_order_needs_positive_finite_errors(errors, message) -> None:
    with pytest.raises(AssertionError, match=message):
        observed_order(errors)
    with pytest.raises(AssertionError, match=message):
        assert_order(errors, expected=1)


# --- the array libraries ---


def test_the_kinds_have_unique_names_and_numpy_comes_first() -> None:
    names = [kind.name for kind in array_kinds()]
    assert len(set(names)) == len(names)
    assert names[:3] == ["numpy", "strict", "second device"]


@pytest.mark.parametrize("kind", array_kinds(), ids=lambda kind: kind.name)
def test_a_kind_reads_what_it_makes(kind) -> None:
    np.testing.assert_array_equal(kind.read(kind.make(X)), X)
    with pytest.raises(AssertionError, match=f"{kind.name} in must give"):
        kind.read("text")


def test_a_function_that_drops_the_kind() -> None:
    with pytest.raises(AssertionError, match="strict float64: strict in must give"):
        assert_backends_agree(lambda x: np.sin(np.asarray(x)), X, kinds=["strict"])


def test_a_function_that_promotes_float32() -> None:
    def promotes(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return x * xp.asarray(SLOPE, dtype=xp.float64)

    with pytest.raises(AssertionError, match="numpy float32: float64 came back"):
        assert_backends_agree(promotes, X)


def test_a_function_that_leaves_the_device() -> None:
    def misplaces(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return xp.zeros(x.shape, dtype=x.dtype)

    with pytest.raises(AssertionError, match="second device float64: the result is on"):
        assert_backends_agree(misplaces, X)


def test_a_function_that_is_wrong_on_one_library_names_it_and_the_index() -> None:
    def wrong(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return x + (0.0 if xp.__name__.endswith("numpy") else 1.0)

    with pytest.raises(AssertionError, match=r"strict float64: .* index \(0, 0\)"):
        assert_backends_agree(wrong, X)
    assert_backends_agree(wrong, X, kinds=["numpy", "jax"])


@needs_jax
def test_a_function_that_cannot_be_compiled() -> None:
    import jax

    def branches(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return x if xp.any(x > 0.0) else -x

    with pytest.raises(jax.errors.TracerBoolConversionError):
        assert_backends_agree(branches, X, kinds=["jax"])


def test_a_result_that_crosses_zero_needs_an_absolute_tolerance() -> None:
    def rounds(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return xp.sin(x) + (0.0 if xp.__name__.endswith("numpy") else 1e-14)

    zero = np.zeros(2)
    with pytest.raises(AssertionError, match="strict float64"):
        assert_backends_agree(rounds, zero, kinds=["strict"])
    assert_backends_agree(rounds, zero, atol=1e-13, atol32=1e-13, kinds=["strict"])


def test_counts_must_match_exactly() -> None:
    def count(valid: Any) -> Any:
        xp, _ = floating_inputs(0.0, params=(valid,))
        return xp.sum(xp.astype(valid, xp.int32), axis=-1)

    assert_backends_agree(count, VALID)


def test_a_result_that_is_missing_on_one_library() -> None:
    def fewer(x: Any) -> Any:
        xp, (x,) = floating_inputs(x)
        return (x, x) if xp.__name__.endswith("numpy") else x

    with pytest.raises(AssertionError, match="strict float64: 1 results, 2 on NumPy"):
        assert_backends_agree(fewer, X, kinds=["strict"])


def test_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="no such kind of array: numpi"):
        assert_backends_agree(toy, X, kinds=["numpi"])


@needs_xarray
def test_dataarrays_are_checked_only_on_request() -> None:
    def refuses(x: Any) -> Any:
        return floating_inputs(x)[1][0]

    assert_backends_agree(refuses, X)
    for options in ({"labelled": True}, {"kinds": ["xarray"]}):
        with pytest.raises(Exception, match="DataArray"):
            assert_backends_agree(refuses, X, **options)


@needs_xarray
def test_dataarrays_broadcast_as_numpy_does() -> None:
    kind = next(kind for kind in array_kinds() if kind.name == "xarray")
    out = kind.make(np.ones((2, 3))) * kind.make(np.arange(3.0))
    assert out.shape == (2, 3)


# --- JAX's transforms ---


@needs_jax
def test_a_gradient_that_is_cut() -> None:
    import jax

    with pytest.raises(AssertionError, match="out of tolerance"):
        assert_grad_matches_fd(lambda x: jax.lax.stop_gradient(x) * x, X)


@needs_jax
def test_a_gradient_at_a_minimum_is_compared_above_the_rounding() -> None:
    import jax.numpy as jnp

    # both differences are rounding here, and only one is exactly 0
    assert_grad_matches_fd(
        lambda x: jnp.sum(jnp.abs(jnp.fft.rfft(x - jnp.mean(x))) ** 2 / 3.0),
        np.zeros(8),
    )


@needs_jax
def test_a_gradient_that_is_not_finite() -> None:
    import jax.numpy as jnp

    with pytest.raises(AssertionError, match="of output 0 by input 0"):
        assert_grad_matches_fd(lambda x: jnp.sqrt(jnp.abs(x)), np.zeros(2))
    # the derivative and the difference are NaN together
    with pytest.raises(AssertionError, match="not finite"):
        assert_grad_matches_fd(lambda x: x * jnp.nan, np.ones(2))


@needs_jax
def test_the_gradient_of_a_single_where() -> None:
    import jax.numpy as jnp

    values = np.asarray([0.0, 2.0])

    def single(x: Any) -> Any:
        return jnp.sum(jnp.where(x > 0.0, 1.0 / x, 0.0))

    def double(x: Any) -> Any:
        safe = jnp.where(x > 0.0, x, 1.0)
        return jnp.sum(jnp.where(x > 0.0, 1.0 / safe, 0.0))

    assert_finite_gradient(double, values)
    assert_finite_gradient(single, values, where=values > 0.0)
    with pytest.raises(AssertionError, match="of output 0 by input 0"):
        assert_finite_gradient(single, values)


@needs_jax
def test_an_impure_function_under_a_transform() -> None:
    calls = itertools.count()
    with pytest.raises(AssertionError, match=r"jit\(fn\), output 0"):
        assert_traces(lambda x: x + next(calls), X)


@needs_jax
@pytest.mark.parametrize("other", [np.ones(5), np.asarray(1.0)])
def test_a_transform_needs_one_batch_axis(other) -> None:
    with pytest.raises(AssertionError, match="same leading batch axis"):
        assert_traces(toy, X, other)


@needs_jax
def test_a_check_of_jax_needs_the_64_bit_mode() -> None:
    import jax

    jax.config.update("jax_enable_x64", False)
    for check in (
        lambda: assert_traces(toy, X),
        lambda: assert_grad_matches_fd(toy, X),
        lambda: assert_taylor(lambda x: toy(x)[0], X),
        lambda: assert_backends_agree(toy, X, kinds=["jax"]),
    ):
        with pytest.raises(AssertionError, match="needs float64"):
            check()


# --- samples ---


def test_samples_of_the_right_law() -> None:
    rng = np.random.default_rng(0)
    assert_mean(rng.normal(2.0, 1.0, size=1000), 2.0)
    assert_variance(rng.normal(0.0, 2.0, size=1000), 4.0)
    assert_uniform(rng.uniform(2.0, 5.0, size=1000), 2.0, 5.0)


def test_samples_of_another_law() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(AssertionError, match="standard errors"):
        assert_mean(rng.normal(2.0, 1.0, size=1000), 2.2)
    with pytest.raises(AssertionError, match="standard errors"):
        assert_variance(rng.normal(0.0, 2.0, size=1000), 8.0)
    with pytest.raises(AssertionError, match="KS statistic"):
        assert_uniform(rng.uniform(0.0, 1.0, size=1000) ** 2, 0.0, 1.0)
    with pytest.raises(AssertionError, match="outside"):
        assert_uniform(rng.uniform(0.0, 2.0, size=1000), 0.0, 1.0)


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        (np.zeros(5), "too few"),
        (np.zeros(50), "no spread"),
        (np.append(np.arange(50.0), np.nan), "not finite"),
    ],
)
def test_a_sample_that_cannot_be_bounded(sample, message) -> None:
    with pytest.raises(AssertionError, match=message):
        assert_mean(sample, 0.0)


def test_the_kolmogorov_smirnov_statistic() -> None:
    # the quantiles of the uniform law are half a step from its ends
    sample = (np.arange(50) + 0.5) / 50
    np.testing.assert_allclose(ks_statistic(sample, 0.0, 1.0), 0.01)
    np.testing.assert_allclose(ks_critical_value(100, 1e-3), 0.195, atol=5e-4)

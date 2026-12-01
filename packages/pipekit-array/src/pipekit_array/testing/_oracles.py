"""Comparisons with a reference: an oracle, the adjoint of a linear map, the
structure of a function (equivariance and idempotence), and the order of
convergence of a scheme.

From functax (``tests/_harness.py``), by way of radiomax and diagnostix, from
sesmax-ocean (``tests/swm/test_shift.py``), and from the design prototype of
sesmax-testing.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


__all__ = [
    "adjoint_error",
    "assert_adjoint",
    "assert_equivariant",
    "assert_idempotent",
    "assert_matches_oracle",
    "assert_order",
    "equivariance_error",
    "idempotence_error",
    "observed_order",
    "oracle_error",
]


def assert_matches_oracle(
    actual: Any,
    expected: Any,
    *,
    rtol: float,
    atol: float = 0.0,
    where: Any = None,
) -> None:
    """Assert ``|actual - expected| ≤ atol + rtol·|expected|`` wherever ``where`` holds.

    NaNs match only NaNs at the same index. Boolean and integer arrays must
    match exactly, whatever the tolerances.

    Args:
        actual: The values under test.
        expected: The reference values, the same shape.
        rtol: The relative tolerance.
        atol: The absolute tolerance, for references that cross zero.
        where: A boolean mask; only ``True`` entries are compared. ``None``
            compares every entry.

    Raises:
        AssertionError: If the shapes differ or any compared entry is out of
            tolerance. The message gives the number of failures, the worst
            index, both values there, the error and the tolerance.

    Example:
        >>> import numpy as np
        >>> assert_matches_oracle(
        ...     np.array([1.0, np.nan]), np.array([1.0, np.nan]), rtol=1e-12
        ... )
    """
    actual_values = np.asarray(actual)
    expected_values = np.asarray(expected)
    if actual_values.shape != expected_values.shape:
        raise AssertionError(
            f"shape mismatch: actual {actual_values.shape}, "
            f"expected {expected_values.shape}"
        )
    if where is None:
        mask = np.ones(actual_values.shape, dtype=bool)
    else:
        mask = np.broadcast_to(np.asarray(where, dtype=bool), actual_values.shape)
    floating = np.issubdtype(actual_values.dtype, np.inexact) or np.issubdtype(
        expected_values.dtype, np.inexact
    )
    if not floating:
        # Booleans and integers (masks, indices) must match exactly.
        actual_values = actual_values.astype(np.float64)
        expected_values = expected_values.astype(np.float64)
        rtol, atol = 0.0, 0.0

    error = _entry_errors(actual_values, expected_values)
    # τ = atol + rtol·|b|; a NaN or infinite reference contributes no tolerance
    reference_scale = np.where(np.isfinite(expected_values), expected_values, 0.0)
    tolerance = atol + rtol * np.abs(reference_scale)
    failing = mask & (error > tolerance)
    if not failing.any():
        return

    # The worst entry is the one furthest past its own tolerance.
    excess = np.where(failing, error - tolerance, -np.inf)
    worst = np.unravel_index(np.argmax(excess), excess.shape)
    raise AssertionError(
        f"{int(failing.sum())} of {int(mask.sum())} compared entries out of "
        f"tolerance; worst at index {tuple(int(i) for i in worst)}: "
        f"actual {actual_values[worst]!r}, expected {expected_values[worst]!r}, "
        f"error {error[worst]:.3e} > tolerance {tolerance[worst]:.3e} "
        f"(rtol={rtol}, atol={atol})"
    )


def oracle_error(actual: Any, expected: Any) -> float:
    """The relative error max |actual - expected| / max |expected|.

    The measurement behind `assert_matches_oracle`, which compares each entry
    with its own tolerance; this gives one number for a table or a run report.
    NaNs match only NaNs at the same index, and an infinity only itself; any
    other NaN or infinity makes the error infinite. If max |expected| is 0, or
    no entry of it is finite, the error is absolute.

    Args:
        actual: The values under test.
        expected: The reference values, the same shape.

    Returns:
        The relative error, 0 when the two agree exactly.

    Raises:
        AssertionError: If the shapes differ.

    Example:
        >>> import numpy as np
        >>> oracle_error(np.array([1.0, 2.2]), np.array([1.0, 2.0]))
        0.10000000000000009
    """
    actual_values = np.asarray(actual, dtype=np.float64)
    expected_values = np.asarray(expected, dtype=np.float64)
    if actual_values.shape != expected_values.shape:
        raise AssertionError(
            f"shape mismatch: actual {actual_values.shape}, "
            f"expected {expected_values.shape}"
        )
    error = float(np.max(_entry_errors(actual_values, expected_values), initial=0.0))
    finite = np.where(np.isfinite(expected_values), expected_values, 0.0)
    scale = float(np.max(np.abs(finite), initial=0.0))
    return error if scale == 0.0 else error / scale


def adjoint_error(
    apply: Callable[[Any], Any],
    apply_adjoint: Callable[[Any], Any],
    n_source: int,
    n_target: int,
    *,
    seed: int = 0,
) -> float:
    """The relative error of the dot-product test, on random NumPy x and r.

        |⟨Hx, r⟩ - ⟨x, Gr⟩| / max(‖Hx‖ ‖r‖, ‖x‖ ‖Gr‖)

    The measurement behind `assert_adjoint`. The larger product of norms is the
    scale, so that a G which is too large also shows. If both products are 0,
    the error is absolute.

    Args:
        apply: H, a linear map from ℝᴺ to ℝᴹ.
        apply_adjoint: G, the claimed adjoint Hᵀ, from ℝᴹ to ℝᴺ.
        n_source: N, the length of x.
        n_target: M, the length of Hx.
        seed: The seed of x and r.

    Returns:
        The relative error, near the unit round-off for a true adjoint.

    Raises:
        AssertionError: If an output has the wrong shape.

    Example:
        >>> import numpy as np
        >>> H = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]])
        >>> adjoint_error(lambda x: H @ x, lambda r: H.T @ r, 3, 2) < 1e-15
        True
    """
    lhs, rhs, scale = _dot_products(apply, apply_adjoint, n_source, n_target, seed)
    return abs(lhs - rhs) if scale == 0.0 else abs(lhs - rhs) / scale


def assert_adjoint(
    apply: Callable[[Any], Any],
    apply_adjoint: Callable[[Any], Any],
    n_source: int,
    n_target: int,
    *,
    seed: int = 0,
    rtol: float = 1e-12,
) -> None:
    """Assert the dot-product test ⟨Hx, r⟩ = ⟨x, Gr⟩ on random NumPy x and r.

    Args:
        apply: H, a linear map from ℝᴺ to ℝᴹ.
        apply_adjoint: G, the claimed adjoint Hᵀ, from ℝᴹ to ℝᴺ.
        n_source: N, the length of x.
        n_target: M, the length of Hx.
        seed: The seed of x and r.
        rtol: The tolerance, relative to max(‖Hx‖ ‖r‖, ‖x‖ ‖Gr‖).

    Raises:
        AssertionError: If an output has the wrong shape, or the relative error
            exceeds ``rtol``.

    Example:
        >>> import numpy as np
        >>> H = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]])
        >>> assert_adjoint(lambda x: H @ x, lambda r: H.T @ r, 3, 2)
    """
    lhs, rhs, scale = _dot_products(apply, apply_adjoint, n_source, n_target, seed)
    if abs(lhs - rhs) > rtol * scale:
        raise AssertionError(
            f"dot-product test failed: <Hx, r> = {lhs!r}, <x, H^T r> = {rhs!r}, "
            f"relative error {abs(lhs - rhs) / scale:.3e} > rtol {rtol}"
        )


def assert_equivariant(
    fn: Callable[[Any], Any],
    transform: Callable[[Any], Any],
    x: Any,
    *,
    transform_out: Callable[[Any], Any] | None = None,
    rtol: float = 1e-13,
) -> None:
    """Assert f(S x) = S' f(x): the function commutes with a transform.

    The error max |f(S x) - S' f(x)| must not exceed ``rtol`` · max |f(x)|, the
    maxima taken over every entry of every leaf. Translation in a periodic box is
    S = S', a roll; a reflection of a vector field needs another S'. It runs on any
    array library, and on pytrees (dicts, lists and tuples, and any pytree of JAX
    once JAX is imported).

    Pass a state that is random in every entry: a smooth or resting state hides a
    wrong stencil behind a small output.

    Args:
        fn: f, the function under test.
        transform: S, the transform of the input.
        x: The point, an array or a pytree of them.
        transform_out: S', the transform of the output; ``None`` uses S.
        rtol: The tolerance, relative to max |f(x)|.

    Raises:
        AssertionError: If the outputs have different structures or shapes, or
            the relative error exceeds ``rtol`` or is not finite.

    Example:
        >>> import numpy as np
        >>> def laplacian(x):
        ...     return np.roll(x, 1) - 2.0 * x + np.roll(x, -1)
        >>> x = np.random.default_rng(0).standard_normal(8)
        >>> assert_equivariant(laplacian, lambda x: np.roll(x, 3), x)
    """
    error, scale = _equivariance(fn, transform, x, transform_out)
    if not error <= rtol * scale:
        raise AssertionError(
            f"equivariance test failed: max |f(S x) - S' f(x)| = {error:.3e} > "
            f"rtol {rtol} * max |f(x)| = {rtol * scale:.3e}"
        )


def assert_idempotent(fn: Callable[[Any], Any], x: Any, *, rtol: float = 1e-14) -> None:
    """Assert B(B(x)) = B(x): the function is a projection.

    The error max |B(B(x)) - B(x)| must not exceed ``rtol`` · max |B(x)|. A fill of
    ghost cells, or a projection onto a constraint, must pass. It runs on any array
    library, and on pytrees as `assert_equivariant` does.

    Pass a state that is random in every entry, so that B has something to change.

    Args:
        fn: B, the function under test.
        x: The point, an array or a pytree of them.
        rtol: The tolerance, relative to max |B(x)|.

    Raises:
        AssertionError: If the outputs have different structures or shapes, or
            the relative error exceeds ``rtol`` or is not finite.

    Example:
        >>> import numpy as np
        >>> x = np.random.default_rng(0).standard_normal(8)
        >>> assert_idempotent(lambda x: np.clip(x, -0.5, 0.5), x)
    """
    error, scale = _idempotence(fn, x)
    if not error <= rtol * scale:
        raise AssertionError(
            f"idempotence test failed: max |B(B(x)) - B(x)| = {error:.3e} > "
            f"rtol {rtol} * max |B(x)| = {rtol * scale:.3e}"
        )


def equivariance_error(
    fn: Callable[[Any], Any],
    transform: Callable[[Any], Any],
    x: Any,
    *,
    transform_out: Callable[[Any], Any] | None = None,
) -> float:
    """The relative error max |f(S x) - S' f(x)| / max |f(x)|.

    The measurement behind `assert_equivariant`, over every entry of every leaf.
    If f(x) is 0 everywhere, the error is absolute.

    Args:
        fn: f, the function under test.
        transform: S, the transform of the input.
        x: The point, an array or a pytree of them.
        transform_out: S', the transform of the output; ``None`` uses S.

    Returns:
        The relative error, 0 for an equivariant f; NaN if a value is NaN.

    Raises:
        AssertionError: If the outputs have different structures or shapes.

    Example:
        >>> import numpy as np
        >>> x = np.array([1.0, 2.0, 4.0])
        >>> equivariance_error(lambda x: x**2, lambda x: np.roll(x, 1), x)
        0.0
    """
    return _relative(*_equivariance(fn, transform, x, transform_out))


def idempotence_error(fn: Callable[[Any], Any], x: Any) -> float:
    """The relative error max |B(B(x)) - B(x)| / max |B(x)|.

    The measurement behind `assert_idempotent`, over every entry of every leaf.
    If B(x) is 0 everywhere, the error is absolute.

    Args:
        fn: B, the function under test.
        x: The point, an array or a pytree of them.

    Returns:
        The relative error, 0 for a projection; NaN if a value is NaN.

    Raises:
        AssertionError: If the outputs have different structures or shapes.

    Example:
        >>> import numpy as np
        >>> idempotence_error(lambda x: 0.5 * x, np.array([2.0, -4.0]))
        0.5
    """
    return _relative(*_idempotence(fn, x))


def assert_order(
    errors: Sequence[float],
    expected: float,
    *,
    ratio: float = 2.0,
    atol: float = 0.2,
    at_least: bool = True,
) -> None:
    """Assert a scheme converges with order ``expected`` under refinement.

    For a scheme of order p the error at spacing Δ is e(Δ) = C Δᵖ + O(Δᵖ⁺¹), so
    the observed order between levels l and l + 1, refined by ``ratio``, is

        pₗ = log(eₗ / eₗ₊₁) / log(ratio).

    It approaches p from the coarse end and is spoiled by round-off at the fine
    end, so the check reads the last order and the caller chooses the levels.
    With ``at_least`` an order above ``expected`` passes, as it does for a
    scheme that is better than its nominal order on a smooth problem.

    Args:
        errors: The L errors, from the coarsest level to the finest.
        expected: The order p of the scheme.
        ratio: The refinement ratio r between neighbouring levels, above 1.
        atol: The tolerance of the last order.
        at_least: Whether an order above ``expected + atol`` passes.

    Raises:
        AssertionError: If there are fewer than two errors, an error is 0 or
            not finite (the message names its level), or the last order is out
            of tolerance; the message gives every order.

    Example:
        >>> assert_order([1e-2, 2.5e-3, 6.25e-4], expected=2)
    """
    orders = _orders(errors, ratio)
    last = float(orders[-1])
    low = expected - atol
    if not (last >= low if at_least else abs(last - expected) <= atol):
        bound = f">= {low:g}" if at_least else f"{expected:g} +- {atol:g}"
        raise AssertionError(
            f"order test failed: the last observed order is {last:.3f}, not "
            f"{bound}; the orders are {np.array2string(orders, precision=3)}"
        )


def observed_order(errors: Sequence[float], *, ratio: float = 2.0) -> np.ndarray:
    """The observed orders pₗ = log(eₗ / eₗ₊₁) / log(ratio) of a refinement.

    The measurement behind `assert_order`: for L errors at spacings Δ, Δ/r, …,
    the L - 1 orders between neighbouring levels.

    Args:
        errors: The L errors, from the coarsest level to the finest.
        ratio: The refinement ratio r between neighbouring levels, above 1.

    Returns:
        The L - 1 observed orders.

    Raises:
        AssertionError: If there are fewer than two errors, or an error is 0 or
            not finite; the message names its level.

    Example:
        >>> observed_order([1e-2, 2.5e-3, 6.25e-4])
        array([2., 2.])
    """
    return _orders(errors, ratio)


def _entry_errors(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """|actual - expected| per entry, 0 where both are NaN or equal, else ∞ for NaN."""
    # e = |a - b|; a NaN on one side only counts as an infinite error
    with np.errstate(invalid="ignore"):
        error = np.abs(actual - expected)
    both_nan = np.isnan(actual) & np.isnan(expected)
    # equal values (infinities included) have no error, and no inf - inf
    error = np.where(both_nan | (actual == expected), 0.0, error)
    return np.where(np.isnan(error), np.inf, error)


def _dot_products(
    apply: Callable[[Any], Any],
    apply_adjoint: Callable[[Any], Any],
    n_source: int,
    n_target: int,
    seed: int,
) -> tuple[float, float, float]:
    """⟨Hx, r⟩, ⟨x, Gr⟩ and the larger product of norms, on random x and r."""
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(n_source)
    residual = rng.standard_normal(n_target)
    forward = np.asarray(apply(source))
    backward = np.asarray(apply_adjoint(residual))
    if forward.shape != (n_target,):
        raise AssertionError(f"H x has shape {forward.shape}, expected ({n_target},)")
    if backward.shape != (n_source,):
        raise AssertionError(f"Hᵀ r has shape {backward.shape}, expected ({n_source},)")
    # ⟨Hx, r⟩ and ⟨x, Gr⟩
    lhs = float(forward @ residual)
    rhs = float(source @ backward)
    # the larger product, so a G that is too large also fails
    scale = max(
        float(np.linalg.norm(forward) * np.linalg.norm(residual)),
        float(np.linalg.norm(source) * np.linalg.norm(backward)),
    )
    return lhs, rhs, scale


def _equivariance(
    fn: Callable[[Any], Any],
    transform: Callable[[Any], Any],
    x: Any,
    transform_out: Callable[[Any], Any] | None,
) -> tuple[float, float]:
    """max |f(S x) - S' f(x)| and max |f(x)|."""
    transform_out = transform if transform_out is None else transform_out
    output = fn(x)
    return _relative_difference(fn(transform(x)), transform_out(output), output)


def _idempotence(fn: Callable[[Any], Any], x: Any) -> tuple[float, float]:
    """max |B(B(x)) - B(x)| and max |B(x)|."""
    once = fn(x)
    return _relative_difference(fn(once), once, once)


def _orders(errors: Sequence[float], ratio: float) -> np.ndarray:
    """log(eₗ / eₗ₊₁) / log(ratio), after checking every error is usable."""
    values = np.asarray(errors, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise AssertionError(f"the order needs two errors or more, not {errors!r}")
    if not ratio > 1.0:
        raise AssertionError(f"the refinement ratio must exceed 1, not {ratio}")
    for level, error in enumerate(values):
        if not (np.isfinite(error) and error > 0.0):
            raise AssertionError(
                f"the error at level {level} is {float(error)!r}; an order needs "
                f"positive, finite errors"
            )
    return -np.diff(np.log(values)) / np.log(ratio)


def _relative(error: float, scale: float) -> float:
    """error / scale, or the error itself when the scale is 0."""
    return error if scale == 0.0 else error / scale


def _relative_difference(
    actual: Any, expected: Any, reference: Any
) -> tuple[float, float]:
    """max |actual - expected| and max |reference|, over every leaf of the trees."""
    actual_leaves, actual_structure = _flatten(actual)
    expected_leaves, expected_structure = _flatten(expected)
    if actual_structure != expected_structure:
        raise AssertionError(f"tree {actual_structure} != {expected_structure}")
    for index, (got, want) in enumerate(
        zip(actual_leaves, expected_leaves, strict=True)
    ):
        if _shape(got) != _shape(want):
            raise AssertionError(f"leaf {index}: shape {_shape(got)} != {_shape(want)}")
    error = max(
        (
            _largest(got - want)
            for got, want in zip(actual_leaves, expected_leaves, strict=True)
        ),
        default=0.0,
    )
    scale = max((_largest(leaf) for leaf in _flatten(reference)[0]), default=0.0)
    return error, scale


def _flatten(tree: Any) -> tuple[list[Any], Any]:
    """The leaves of a tree, and its structure to compare with another's."""
    jax = sys.modules.get("jax")
    if jax is not None:
        leaves, structure = jax.tree_util.tree_flatten(tree)
        return leaves, structure
    if isinstance(tree, dict):
        keys = sorted(tree)
        parts = [_flatten(tree[key]) for key in keys]
        return [leaf for part in parts for leaf in part[0]], (
            "dict",
            tuple(keys),
            tuple(part[1] for part in parts),
        )
    if isinstance(tree, (tuple, list)):
        parts = [_flatten(value) for value in tree]
        return [leaf for part in parts for leaf in part[0]], (
            type(tree).__name__,
            tuple(part[1] for part in parts),
        )
    return [tree], "*"


def _largest(array: Any) -> float:
    """max |a| in the array's own library, so that no device is left; NaN if any is."""
    if 0 in _shape(array):
        return 0.0
    namespace = getattr(array, "__array_namespace__", None)
    xp = np if namespace is None else namespace()
    return float(xp.max(xp.abs(array)))


def _shape(array: Any) -> tuple[int, ...]:
    """The shape of an array of any library, or of a Python number."""
    return tuple(array.shape) if hasattr(array, "shape") else np.shape(array)

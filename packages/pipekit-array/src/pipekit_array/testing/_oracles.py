"""Comparisons with a reference: an oracle, the adjoint of a linear map, and
the structure of a function (equivariance and idempotence).

From functax (``tests/_harness.py``), by way of radiomax and diagnostix, and
from sesmax-ocean (``tests/swm/test_shift.py``).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np


__all__ = [
    "assert_adjoint",
    "assert_equivariant",
    "assert_idempotent",
    "assert_matches_oracle",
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

    # e = |a - b|; a NaN on one side only counts as an infinite error
    with np.errstate(invalid="ignore"):
        error = np.abs(actual_values - expected_values)
    both_nan = np.isnan(actual_values) & np.isnan(expected_values)
    # equal values (infinities included) have no error, and no inf - inf
    error = np.where(both_nan | (actual_values == expected_values), 0.0, error)
    error = np.where(np.isnan(error), np.inf, error)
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
    transform_out = transform if transform_out is None else transform_out
    output = fn(x)
    error, scale = _relative_difference(fn(transform(x)), transform_out(output), output)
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
    once = fn(x)
    error, scale = _relative_difference(fn(once), once, once)
    if not error <= rtol * scale:
        raise AssertionError(
            f"idempotence test failed: max |B(B(x)) - B(x)| = {error:.3e} > "
            f"rtol {rtol} * max |B(x)| = {rtol * scale:.3e}"
        )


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

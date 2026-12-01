"""JAX's transforms and gradients of a function, and the invariant of a flow.

From functax (``tests/_harness.py``), diagnostix and sesmax-ocean
(``tests/swm/test_conservation.py``); the Taylor test from the design
prototype of sesmax-testing.
"""

from __future__ import annotations

import unittest
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pipekit_array.testing._oracles import assert_matches_oracle


__all__ = [
    "assert_finite_gradient",
    "assert_grad_matches_fd",
    "assert_invariant",
    "assert_taylor",
    "assert_traces",
    "grad_fd_error",
    "invariant_ratio",
    "taylor_slopes",
]

_STEPS = (1e-2, 5e-3, 2.5e-3, 1.25e-3)


def require_jax() -> Any:
    """JAX in its 64-bit mode, which every tolerance assumes.

    Raises:
        unittest.SkipTest: Without JAX; pytest skips the test.
        AssertionError: If the 64-bit mode is off.
    """
    try:
        import jax
        import jax.flatten_util
    except ImportError as err:
        raise unittest.SkipTest("JAX is not installed") from err
    if not jax.config.read("jax_enable_x64"):
        raise AssertionError(
            "this check needs float64: turn jax_enable_x64 on, in conftest.py for "
            "a whole suite"
        )
    return jax


def assert_traces(fn: Callable[..., Any], *args: Any, rtol: float = 1e-12) -> None:
    """Assert ``jit(fn)``, ``vmap(fn)`` and an eager loop agree over a batch.

    Every array of ``args`` has a leading batch axis of the same length B. The
    reference is the eager loop over it, stacked; ``jit(fn)`` on each slice,
    ``vmap(fn)`` and ``jit(vmap(fn))`` on the batch must match it. Skips without
    JAX.

    Args:
        fn: The function under test; it may take and return pytrees.
        *args: The batched arguments; a NumPy array goes to JAX.
        rtol: The relative tolerance.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, the batch axes differ, or a
            variant disagrees; the message names the variant.

    Example:
        >>> assert_traces(lambda x: 2.0 * x, np.arange(4.0))  # doctest: +SKIP
    """
    jax = require_jax()
    args = _on_jax(jax, args)
    shapes = [np.shape(leaf) for leaf in jax.tree.leaves(args)]
    if len({shape[:1] for shape in shapes}) != 1 or () in shapes:
        raise AssertionError(f"every array needs the same leading batch axis: {shapes}")

    def stack(outputs: list[Any]) -> Any:
        return jax.tree.map(lambda *leaves: jax.numpy.stack(leaves), *outputs)

    slices = [
        jax.tree.map(lambda leaf, index=index: leaf[index], args)
        for index in range(shapes[0][0])
    ]
    reference = stack([fn(*one) for one in slices])
    jitted = jax.jit(fn)
    variants = {
        "jit(fn)": lambda: stack([jitted(*one) for one in slices]),
        "vmap(fn)": lambda: jax.vmap(fn)(*args),
        "jit(vmap(fn))": lambda: jax.jit(jax.vmap(fn))(*args),
    }
    for name, variant in variants.items():
        got = variant()
        structures = jax.tree.structure(got), jax.tree.structure(reference)
        if structures[0] != structures[1]:
            raise AssertionError(f"{name}: tree {structures[0]} != {structures[1]}")
        pairs = zip(jax.tree.leaves(got), jax.tree.leaves(reference), strict=True)
        for index, (actual, expected) in enumerate(pairs):
            try:
                assert_matches_oracle(actual, expected, rtol=rtol)
            except AssertionError as err:
                raise AssertionError(f"{name}, output {index}: {err}") from err


def assert_grad_matches_fd(
    fn: Callable[[Any], Any],
    x: Any,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-6,
    indices: Sequence[int] | None = None,
) -> None:
    """Assert ``jax.jacrev(fn)`` agrees with central finite differences at x.

    For each entry k of the input, (f(x + ε eₖ) - f(x - ε eₖ)) / 2ε approximates
    column k of the Jacobian. The tolerance is relative to its largest entry,
    since an entry near zero carries the O(ε²) truncation error at full size, and
    never below the rounding of f divided by ε. Skips without JAX.

    Args:
        fn: The function under test, which JAX can trace.
        x: The point: a float64 array, or a pytree of them.
        eps: The step ε.
        rtol: The relative tolerance.
        indices: The entries of the flattened input to check, which keeps the
            check affordable on a long state; ``None`` checks every entry.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, if the Jacobians differ, or
            if an entry of one is not finite; the message gives the (output,
            input) index, the input counted within ``indices`` when given.

    Example:
        >>> assert_grad_matches_fd(lambda x: x**2, np.ones(2))  # doctest: +SKIP
    """
    jacobian, expected, largest = _jacobians(fn, x, eps, indices)
    _require_finite("derivatives", jacobian)
    # a NaN scale would let every entry pass
    _require_finite("finite differences", expected)
    scale = float(np.max(np.abs(expected), initial=0.0))
    # the rounding of f, divided by the step: it is what is left at a minimum
    noise = float(np.finfo(expected.dtype).eps) * largest / eps
    assert_matches_oracle(jacobian, expected, rtol=0.0, atol=rtol * scale + noise)


def grad_fd_error(
    fn: Callable[[Any], Any],
    x: Any,
    *,
    eps: float = 1e-6,
    indices: Sequence[int] | None = None,
) -> float:
    """The relative error max |J - J_fd| / max |J_fd| of JAX's Jacobian at x.

    The measurement behind `assert_grad_matches_fd`: J from ``jax.jacrev`` (or
    ``jax.jvp`` for the columns in ``indices``) and J_fd from central finite
    differences with step ε. It is about ε² for a smooth function, and near 1 for
    a gradient that is cut. If J_fd is 0 everywhere, the error is absolute.
    Skips without JAX.

    Args:
        fn: The function under test, which JAX can trace.
        x: The point: a float64 array, or a pytree of them.
        eps: The step ε.
        indices: The entries of the flattened input to check; ``None`` checks
            every entry.

    Returns:
        The relative error; NaN or infinite if a derivative is not finite.

    Raises:
        AssertionError: If JAX's 64-bit mode is off.

    Example:
        >>> grad_fd_error(lambda x: x**2, np.ones(2)) < 1e-8  # doctest: +SKIP
        True
    """
    jacobian, expected, _ = _jacobians(fn, x, eps, indices)
    error = float(np.max(np.abs(jacobian - expected), initial=0.0))
    scale = float(np.max(np.abs(expected), initial=0.0))
    return error if scale == 0.0 else error / scale


def assert_finite_gradient(
    fn: Callable[[Any], Any], x: Any, *, where: Any = None
) -> None:
    """Assert the derivative of every output by each chosen input is finite.

    It checks that an undefined or invalid cell does not spoil the others: a
    single ``where`` passes a test of the values and fails this one, because 0
    times NaN is NaN in the backward pass. Skips without JAX.

    Args:
        fn: The function under test, which JAX can trace.
        x: The point, a float64 array; its invalid cells may be NaN.
        where: A boolean mask of the inputs to check, ``None`` for all.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, or a derivative is not
            finite; the message gives the first (output, input) index.

    Example:
        >>> assert_finite_gradient(lambda x: x**2, np.zeros(2))  # doctest: +SKIP
    """
    jax = require_jax()
    flat_fn, point = _flat(jax, fn, x)
    jacobian = np.asarray(jax.jit(jax.jacrev(flat_fn))(point))
    chosen = True if where is None else np.ravel(np.broadcast_to(where, np.shape(x)))
    _require_finite("derivatives", jacobian, where=chosen)


def assert_invariant(
    functional: Callable[[Any], Any],
    field: Callable[[Any], Any],
    x: Any,
    *,
    rtol: float = 1e-14,
) -> None:
    """Assert a field conserves a functional: dC/dt = ⟨∇C(x), f(x)⟩ = 0.

    With g = ∇C(x) from ``jax.grad`` and f = field(x), the conservation ratio

        rho = |∑ᵢ gᵢ fᵢ| / ∑ᵢ |gᵢ fᵢ|

    lies in [0, 1], has no units, and is 0 in exact arithmetic for an invariant.
    It must not exceed ``rtol``; if every product is 0, the check passes. A sum
    of n terms of mixed sign leaves an error near √n times the unit round-off, so
    the default suits float64. A nonlinear invariant, such as an energy, needs
    nothing more, since ``jax.grad`` gives g. Skips without JAX.

    Pass a state that is random in every entry: a smooth or resting state hides a
    wrong stencil behind a small tendency.

    Args:
        functional: C, a scalar function of the state, which JAX can trace.
        field: f, the tendency; it returns a tree of the state's shape.
        x: The state: a float64 array, or a pytree of them.
        rtol: The tolerance of rho.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, the field's size differs
            from the state's, or rho exceeds ``rtol`` or is not finite; the message
            gives rho.

    Example:
        >>> import jax.numpy as jnp
        >>> def centred(x):  # a centred difference in a periodic box
        ...     return jnp.roll(x, -1) - jnp.roll(x, 1)
        >>> x = np.random.default_rng(0).standard_normal(8)
        >>> assert_invariant(jnp.sum, centred, x)  # doctest: +SKIP
    """
    ratio = invariant_ratio(functional, field, x)
    if not ratio <= rtol:
        raise AssertionError(
            f"invariant test failed: conservation ratio "
            f"rho = |sum g f| / sum |g f| = {ratio:.3e} > rtol {rtol}"
        )


def invariant_ratio(
    functional: Callable[[Any], Any], field: Callable[[Any], Any], x: Any
) -> float:
    """The conservation ratio rho = |∑ᵢ gᵢ fᵢ| / ∑ᵢ |gᵢ fᵢ|, g = ∇C(x), f = field(x).

    The measurement behind `assert_invariant`. It lies in [0, 1], has no units,
    and is 0 in exact arithmetic when the field conserves the functional; it is
    0 when every product is 0. Skips without JAX.

    Args:
        functional: C, a scalar function of the state, which JAX can trace.
        field: f, the tendency; it returns a tree of the state's shape.
        x: The state: a float64 array, or a pytree of them.

    Returns:
        rho; NaN if a product is not finite.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, or the field's size
            differs from the state's.

    Example:
        >>> import jax.numpy as jnp
        >>> x = np.array([1.0, 2.0])
        >>> invariant_ratio(jnp.sum, jnp.ones_like, x)  # doctest: +SKIP
        1.0
    """
    jax = require_jax()
    point, unravel = jax.flatten_util.ravel_pytree(_on_jax(jax, x))
    gradient = np.asarray(jax.grad(lambda flat: functional(unravel(flat)))(point))
    tendency = np.asarray(jax.flatten_util.ravel_pytree(field(unravel(point)))[0])
    if tendency.shape != gradient.shape:
        raise AssertionError(
            f"the field has {tendency.size} entries, the state {gradient.size}"
        )
    products = gradient * tendency
    total = float(np.sum(np.abs(products)))
    return 0.0 if total == 0.0 else abs(float(np.sum(products))) / total


def assert_taylor(
    fn: Callable[[Any], Any],
    x: Any,
    *,
    min_slope: float = 1.9,
    steps: Sequence[float] = _STEPS,
    seed: int = 0,
) -> None:
    """Assert the Taylor remainder of fn at x falls as ε², along one direction.

    With v a random direction of unit norm and J(x) v from one ``jax.jvp``, the
    remainder

        r(ε) = ‖f(x + ε v) - f(x) - ε J(x) v‖

    is O(ε²) when the derivative is right, and O(ε) when it is wrong, so the
    slope of log r against log ε between neighbouring steps is 2 or 1. Every
    slope must be at least ``min_slope``; a scheme that switches on a sign, such
    as an upwind flux, needs about 1.7. If r is below the rounding of f at every
    step, √D·u·(‖f(x)‖ + ε‖J(x) v‖) with u the unit round-off and D the size of
    x, f is linear and the check passes.
    Unlike `assert_grad_matches_fd`, it never forms the Jacobian: it costs one
    evaluation of fn per step and one ``jax.jvp``, whatever the size of x. Skips
    without JAX.

    Args:
        fn: The function under test, which JAX can trace; it returns a scalar
            or a pytree, whose flattened norm is taken.
        x: The point: a float64 array, or a pytree of them.
        min_slope: The smallest slope that passes.
        steps: The steps ε, relative to the norm of x (or absolute at x = 0),
            from the largest down.
        seed: The seed of the direction v.

    Raises:
        AssertionError: If JAX's 64-bit mode is off, or a slope is below
            ``min_slope`` or not finite; the message gives every slope and
            remainder.

    Example:
        >>> import jax.numpy as jnp
        >>> assert_taylor(lambda x: jnp.sin(x).sum(), np.ones(3))  # doctest: +SKIP
    """
    remainders, floor = _taylor(fn, x, steps, seed)
    if np.all(remainders <= floor):
        return
    slopes = _slopes(steps, remainders)
    if not np.all(slopes >= min_slope):
        raise AssertionError(
            f"Taylor test failed: the slopes of log r(eps) are "
            f"{np.array2string(slopes, precision=3)}, below min_slope {min_slope}, "
            f"for r = {np.array2string(remainders, precision=3)} at the steps "
            f"{list(steps)}"
        )


def taylor_slopes(
    fn: Callable[[Any], Any],
    x: Any,
    *,
    steps: Sequence[float] = _STEPS,
    seed: int = 0,
) -> np.ndarray:
    """The slopes of log r(ε) against log ε between neighbouring steps.

    The measurement behind `assert_taylor`, with the remainder

        r(ε) = ‖f(x + ε v) - f(x) - ε J(x) v‖

    along a random direction v of unit norm. The slope between steps i and i + 1
    is log(rᵢ / rᵢ₊₁) / log(εᵢ / εᵢ₊₁): 2 for a right derivative, 1 for a wrong
    one, and a fall at the small end shows round-off. Skips without JAX.

    Args:
        fn: The function under test, which JAX can trace; it returns a scalar
            or a pytree, whose flattened norm is taken.
        x: The point: a float64 array, or a pytree of them.
        steps: The E steps ε, relative to the norm of x (or absolute at x = 0).
        seed: The seed of the direction v.

    Returns:
        The E - 1 slopes; NaN where a remainder is 0, as for a linear fn.

    Raises:
        AssertionError: If JAX's 64-bit mode is off.

    Example:
        >>> import jax.numpy as jnp
        >>> taylor_slopes(lambda x: jnp.sum(x**2), np.ones(3))  # doctest: +SKIP
        array([2., 2., 2.])
    """
    remainders, _ = _taylor(fn, x, steps, seed)
    return _slopes(steps, remainders)


def _jacobians(
    fn: Callable[[Any], Any], x: Any, eps: float, indices: Sequence[int] | None
) -> tuple[np.ndarray, np.ndarray, float]:
    """JAX's Jacobian, its central differences, and max |f| beside x.

    The columns are the entries of the flattened input in ``indices``, or all.
    """
    jax = require_jax()
    flat_fn, point = _flat(jax, fn, x)
    basis = jax.numpy.eye(point.shape[0], dtype=point.dtype)
    if indices is None:
        jacobian = np.asarray(jax.jit(jax.jacrev(flat_fn))(point))
    else:
        basis = basis[np.asarray(indices, dtype=int)]

        def column(tangent: Any) -> Any:
            return jax.jvp(flat_fn, (point,), (tangent,))[1]

        jacobian = np.asarray(jax.jit(jax.vmap(column, out_axes=1))(basis))

    def beside(step: Any) -> Any:
        return flat_fn(point + step), flat_fn(point - step)

    # compiled once, with one column per input entry
    above, below = jax.jit(jax.vmap(beside, out_axes=1))(eps * basis)
    above, below = np.asarray(above), np.asarray(below)
    expected = (above - below) / (2.0 * eps)
    largest = float(np.max(np.abs([above, below]), initial=0.0))
    return jacobian, expected, largest


def _taylor(
    fn: Callable[[Any], Any], x: Any, steps: Sequence[float], seed: int
) -> tuple[np.ndarray, float]:
    """The Taylor remainders r(ε) at each step, and the rounding of f."""
    jax = require_jax()
    flat_fn, point = _flat(jax, fn, x)
    direction = np.random.default_rng(seed).standard_normal(point.shape[0])
    direction = jax.numpy.asarray(
        direction / np.linalg.norm(direction), dtype=point.dtype
    )
    value, tangent = jax.jvp(flat_fn, (point,), (direction,))
    value, tangent = np.asarray(value), np.asarray(tangent)
    scale = float(np.linalg.norm(np.asarray(point))) or 1.0
    remainders = np.asarray(
        [
            np.linalg.norm(
                np.asarray(flat_fn(point + scale * step * direction))
                - value
                - scale * step * tangent
            )
            for step in steps
        ]
    )
    # the rounding of f: of a sum of D terms, at f(x) and at the largest step
    size = float(np.linalg.norm(value)) + scale * max(steps) * float(
        np.linalg.norm(tangent)
    )
    floor = float(np.finfo(value.dtype).eps) * np.sqrt(point.shape[0]) * size
    return remainders, floor


def _slopes(steps: Sequence[float], remainders: np.ndarray) -> np.ndarray:
    """log(rᵢ / rᵢ₊₁) / log(εᵢ / εᵢ₊₁) between neighbouring steps."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(remainders)
    return np.diff(logs) / np.diff(np.log(np.asarray(steps, dtype=float)))


def _on_jax(jax: Any, tree: Any) -> Any:
    """A pytree with its NumPy leaves on JAX."""
    return jax.tree.map(
        lambda leaf: (
            jax.numpy.asarray(leaf)
            if isinstance(leaf, (np.ndarray, np.generic))
            else leaf
        ),
        tree,
    )


def _flat(jax: Any, fn: Callable[[Any], Any], x: Any) -> tuple[Callable, Any]:
    """A function of one flat array, and the point as one."""
    ravel = jax.flatten_util.ravel_pytree
    point, unravel = ravel(_on_jax(jax, x))
    return lambda flat: ravel(fn(unravel(flat)))[0], point


def _require_finite(what: str, jacobian: np.ndarray, *, where: Any = True) -> None:
    """Raise if an entry of a Jacobian, (output, input), is not finite."""
    bad = ~np.isfinite(jacobian) & where
    if bad.any():
        output, entry = (int(index) for index in np.argwhere(bad)[0])
        raise AssertionError(
            f"{int(bad.sum())} {what} are not finite; the first is of output "
            f"{output} by input {entry}: {jacobian[output, entry]!r}"
        )

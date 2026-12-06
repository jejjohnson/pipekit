"""Cumulative reductions along an axis, which the array API standard leaves out."""

from __future__ import annotations

from typing import Any

import array_api_compat

from pipekit_array.arrays._backend import namespace_of
from pipekit_array.arrays._transforms import _on_jax


__all__ = ["cumulative_max"]


def cumulative_max(x: Any, *, axis: int = -1, reverse: bool = False) -> Any:
    """The running maximum along an axis: y_k = max(x_0, …, x_k).

    On JAX data it is ``jax.lax.cummax`` and on NumPy it is
    ``np.maximum.accumulate``. Every other library gets a loop over the axis of
    ``xp.maximum``, which is slower than compiled code. A NaN propagates: once
    one appears, every later value is NaN. Under JAX the gradient is that of
    ``lax.cummax``.

    Args:
        x: An array of shape (..., n, ...), of any dtype that has a maximum.
        axis: The axis to accumulate along.
        reverse: Accumulate from the last entry to the first, so that
            y_k = max(x_k, …, x_{n-1}).

    Returns:
        An array of the shape, dtype and library of ``x``.

    Raises:
        BackendError: If ``x`` is not an array of a known library.

    Example:
        >>> import numpy as np
        >>> cumulative_max(np.asarray([1, 3, 2, 5, 4])).tolist()
        [1, 3, 3, 5, 5]
        >>> cumulative_max(np.asarray([1, 3, 2, 5, 4]), reverse=True).tolist()
        [5, 5, 5, 5, 4]
    """
    if _on_jax(x):
        import jax

        return jax.lax.cummax(
            x, axis=axis % x.ndim, reverse=reverse
        )  # no negative axes
    xp = namespace_of(x)
    if not array_api_compat.is_array_api_obj(x):
        x = xp.asarray(x)  # a list or a scalar; an array stays the caller's own
    if array_api_compat.is_numpy_namespace(xp):
        if reverse:
            return xp.flip(
                xp.maximum.accumulate(xp.flip(x, axis=axis), axis=axis), axis=axis
            )
        return xp.maximum.accumulate(x, axis=axis)
    entries = xp.unstack(xp.moveaxis(x, axis, 0))
    if reverse:
        entries = entries[::-1]
    running = [entries[0]]
    for entry in entries[1:]:
        running.append(xp.maximum(running[-1], entry))
    if reverse:
        running = running[::-1]
    return xp.moveaxis(xp.stack(running), 0, axis)

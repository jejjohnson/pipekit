"""Checks of an argument that also work under ``jax.jit``.

A check needs values, and a traced array has none. `check_values` raises at once
on a concrete array of any library, and when the compiled code runs on a traced
one, through ``equinox.error_if``. equinox is imported under a trace only
(ADR A28).
"""

from __future__ import annotations

import operator
from typing import Any

import array_api_compat
import numpy as np
from pipekit_ops import import_optional, is_concrete

from pipekit_array.arrays._backend import concrete, namespace_of
from pipekit_array.arrays._host import is_host


__all__ = ["check_count", "check_positive", "check_values", "require_floating"]


def check_count(
    value: Any, name: str, *, minimum: int = 1, error: type[Exception] = ValueError
) -> int:
    """A count as a Python int, or an error if it is not an integer ≥ ``minimum``.

    Python and NumPy integers pass, through ``operator.index``. Booleans, floats
    (2.0 too) and traced values fail, since a count sets a shape or a number of
    steps and has to be known when the code is traced.

    Args:
        value: The count.
        name: What the argument is called, for the error.
        minimum: The smallest count that passes.
        error: The exception to raise.

    Returns:
        ``value`` as an ``int``.

    Raises:
        ValueError: ``error``, if ``value`` is no integer or below ``minimum``.

    Example:
        >>> import numpy as np
        >>> check_count(np.int64(3), "n_particles")
        3
        >>> check_count(0, "n_particles")
        Traceback (most recent call last):
            ...
        ValueError: 'n_particles' must be an integer ≥ 1, got 0
    """
    message = f"'{name}' must be an integer ≥ {minimum}, got {value!r}"
    if isinstance(value, bool | np.bool_):
        raise error(message)
    try:
        count = operator.index(value)
    except TypeError as err:
        raise error(message) from err
    if count < minimum:
        raise error(message)
    return count


def check_positive(
    array: Any,
    name: str,
    *,
    allow_zero: bool = False,
    error: type[Exception] = ValueError,
) -> Any:
    """An array, or an error unless every element is > 0. NaN fails.

    Under a trace it is `check_values`: use the array that is returned, because
    JAX drops a check whose result nothing uses.

    Args:
        array: An array of any library, concrete or traced, a number, or a
            nested sequence of them.
        name: What the argument is called, for the error.
        allow_zero: Whether 0 passes too, so that the bound is ≥ 0.
        error: The exception to raise on concrete arrays. Under a trace it is
            equinox's, with the same message.

    Returns:
        ``array``.

    Raises:
        ValueError: ``error``, if an element of a concrete array is out of range.
        BackendError: If ``array`` is not an array of a known library.
        ImportError: Under a trace, if equinox is not installed.

    Example:
        >>> check_positive(0.1, "roughness_length")
        0.1
        >>> check_positive(0.0, "roughness_length")
        Traceback (most recent call last):
            ...
        ValueError: 'roughness_length' must be > 0, got array(0.)
        >>> check_positive(0.0, "jitter", allow_zero=True)
        0.0
    """
    xp = namespace_of(array)
    if not is_host(array):
        values = array
    elif is_concrete(array):
        values = np.asarray(array)
    else:
        # a sequence that holds a tracer, so JAX is loaded
        import jax.numpy as xp

        values = xp.asarray(array)
    # NaN compares false, so it is not within the bound
    within = values >= 0 if allow_zero else values > 0
    bound = "≥ 0" if allow_zero else "> 0"
    return check_values(
        array, ~xp.all(within), f"'{name}' must be {bound}", error=error
    )


def check_values(
    array: Any, bad: Any, message: str, *, error: type[Exception] = ValueError
) -> Any:
    """An array, or an error if its values are wrong.

    The check belongs to the array that is returned: under a trace, use that one,
    because JAX drops a check whose result nothing uses.

    Args:
        array: The array that the check is about.
        bad: Whether the check fails, a boolean scalar.
        message: What must hold, naming the argument (``"'x' must be > 0"``).
        error: The exception to raise on concrete arrays, such as a library's
            own. Under a trace it is equinox's, with the same message.

    Returns:
        ``array``.

    Raises:
        ValueError: ``error``, if ``bad`` holds on concrete arrays; its message
            ends with the array.
        ImportError: Under a trace, if equinox is not installed.

    Example:
        >>> import numpy as np
        >>> x = np.asarray([1.0, 2.0])
        >>> check_values(x, np.any(x <= 0), "'x' must be positive")
        array([1., 2.])
        >>> check_values(x, np.any(x > 1), "'x' must be ≤ 1")
        Traceback (most recent call last):
            ...
        ValueError: 'x' must be ≤ 1, got array([1., 2.])
    """
    if not is_concrete(array, bad):
        equinox = import_optional(
            "equinox", install="equinox", needed_by="check_values under a JAX trace"
        )
        return equinox.error_if(array, bad, message)
    if bool(bad):
        raise error(f"{message}, got {_shown(array)!r}")
    return array


def require_floating(
    array: Any, name: str, *, error: type[Exception] = ValueError
) -> None:
    """Raise unless an array has a real floating dtype; nothing is cast.

    Args:
        array: An array of any library, concrete or traced, a sequence or a
            number.
        name: What the argument is called, for the error.
        error: The exception to raise.

    Raises:
        ValueError: ``error``, if the dtype is not real floating.
        BackendError: If ``array`` is not an array of a known library.

    Example:
        >>> import numpy as np
        >>> require_floating(np.zeros(3), "x")
        >>> require_floating(np.arange(3), "x")
        Traceback (most recent call last):
            ...
        ValueError: 'x' must have a floating dtype, got int64
    """
    xp = namespace_of(array)
    dtype = np.asarray(array).dtype if is_host(array) else array.dtype
    if not xp.isdtype(dtype, "real floating"):
        msg = f"'{name}' must have a floating dtype, got {dtype}"
        raise error(msg)


def _shown(array: Any) -> Any:
    """What an error shows of an array: its values, without where they are."""
    known = array_api_compat.is_jax_array(array) or array_api_compat.is_torch_array(
        array
    )
    return concrete(array) if known or is_host(array) else array

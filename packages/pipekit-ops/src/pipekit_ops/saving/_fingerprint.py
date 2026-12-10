"""Digests of what an operator's config leaves out, for `pipeline_hash`.

`Operator.fingerprint` returns them; this module digests the values an
operator holds outside `Operator.get_config` and gathers the fingerprints
of a whole pipeline.

- `array_digest` — ``sha256(dtype ‖ shape ‖ C-order bytes)`` of an array.
- `model_digest` — the digest of a model: its `pipeline_hash` for an
  `Operator`, ``sha256(class path ‖ str(treedef) ‖ leaf bytes)`` for an
  Equinox module, and ``"unhashable:<name>"`` for anything else.
- `fingerprints` — the non-empty fingerprints of a pipeline by operator
  path: what `pipeline_hash` folds in, and what a registry stores beside
  an entry to check it.
- `UnhashableStateWarning` — what `pipeline_hash` warns when a fingerprint
  says ``"unhashable:<name>"``.

NumPy, JAX and Equinox are imported only when a value needs them, so
pipekit-ops keeps no dependency.
"""

from __future__ import annotations

import os
import re
import sys
import types
import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from pipekit_ops.core._operator import STATE_RECORDS, callable_name
from pipekit_ops.saving._hashing import sha256_hex, stable_json


if TYPE_CHECKING:
    from pipekit_ops.core._operator import Operator


__all__ = ["UnhashableStateWarning", "array_digest", "fingerprints", "model_digest"]

#: The prefix of a fingerprint value that names something it cannot digest.
UNHASHABLE = "unhashable:"

#: Memory addresses in a repr (``<function f at 0x7f…>``) differ per process.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")

#: The operator classes `pipeline_hash` has already warned about.
_WARNED: set[type] = set()


class UnhashableStateWarning(UserWarning):
    """An operator holds state that `pipeline_hash` cannot see.

    `pipeline_hash` warns it once per operator class, when the class's
    `Operator.fingerprint` has a value ``"unhashable:<name>"`` (a bare
    Python callable, whose closure has no bytes to digest). Two such
    operators that differ only in that state hash alike. Turn it into an
    error where a pipeline must be identifiable::

        warnings.simplefilter("error", UnhashableStateWarning)
    """


def array_digest(x: Any) -> str:
    """The digest of an array: ``sha256(dtype ‖ shape ‖ C-order bytes)``.

    The bytes are written little-endian and in C order, so the digest
    does not depend on the array's memory layout or on the machine. A JAX
    PRNG key array is digested by its key data, with the key's
    implementation in the dtype part. Needs NumPy, imported on the first
    call.

    Args:
        x: An array, or anything `numpy.asarray` accepts (a JAX array, a
            list, a number).

    Returns:
        The 64-character lowercase hex digest.

    Raises:
        TypeError: ``x`` is an array of Python objects, whose bytes are
            pointers.

    Example:
        >>> import numpy as np
        >>> array_digest(np.ones(3)) == array_digest([1.0, 1.0, 1.0])
        True
        >>> array_digest(np.ones(3)) == array_digest(np.ones(3, np.float32))
        False
    """
    import numpy as np

    kind = ""
    if _is_prng_key(x):
        import jax

        kind = str(x.dtype)
        x = jax.random.key_data(x)
    array = np.asarray(x)
    if array.dtype.hasobject:
        raise TypeError(
            "array_digest cannot digest an array of Python objects: its bytes "
            "are pointers. Digest the objects themselves."
        )
    shape = list(array.shape)  # ascontiguousarray makes a 0-d array 1-d
    data = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<"), copy=False)
    # a structured dtype's ``str`` is only its size (``|V8``), and so is an
    # extended one's (bfloat16 is ``<V2``): ``descr`` has a structured
    # dtype's fields, and the name tells the extended ones apart
    if data.dtype.names:
        dtype = str(data.dtype.descr)
    else:
        dtype = f"{data.dtype.str}:{data.dtype.name}"
    return sha256_hex(
        kind,
        dtype,
        b"\x00",
        stable_json(shape),
        b"\x00",
        data.tobytes(order="C"),
    )


def model_digest(model: Any) -> str:
    """The digest of a model an operator holds outside its config.

    - An `Operator`: its `pipeline_hash`.
    - An Equinox module: ``sha256(class path ‖ str(treedef) ‖ leaf bytes)``.
      The tree structure carries the static fields (sizes, flags), which
      ``eqx.tree_serialise_leaves`` does not write; each leaf is digested
      (an array by `array_digest`, a number or string by its repr), and
      each callable, a leaf or a static field, by its module and qualified
      name. Memory addresses in the tree structure are removed so the
      digest is the same in every process. A module holding a callable
      that its name does not identify (a closure, a function defined
      inside another function, a method bound to an object, an object with
      a ``__call__`` method), or any other object with no value of its
      own, gives ``"unhashable:<class>.<name>"`` instead.
    - Anything else (a bare Python callable): ``"unhashable:<name>"``,
      which makes `pipeline_hash` warn `UnhashableStateWarning`.

    Args:
        model: The model.

    Returns:
        A 64-character hex digest, or ``"unhashable:<name>"``.

    Example:
        >>> from pipekit_ops import Const, pipeline_hash
        >>> model_digest(Const(1)) == pipeline_hash(Const(1))
        True
        >>> def obs_model(x):
        ...     return x
        >>> model_digest(obs_model)
        'unhashable:obs_model'
    """
    from pipekit_ops.core._operator import Operator
    from pipekit_ops.saving._hashing import pipeline_hash

    if isinstance(model, Operator):
        return pipeline_hash(model)
    if _is_equinox_module(model):
        return _equinox_digest(model)
    return UNHASHABLE + callable_name(model)


def fingerprints(op: Operator) -> dict[str, dict[str, str]]:
    """The non-empty fingerprints of ``op`` and every operator nested in it.

    Each fingerprint is keyed by where its operator's record sits in
    ``op.state``, as the JSON list of keys and indices that leads to it:
    ``"[]"`` for ``op``, ``'["config", "branches", "a"]'`` for the branch
    ``"a"`` of a `Fanout`. The key therefore follows the saved state, not
    the order the operators were built in, and an operator placed twice
    has its fingerprint under both places. An operator reached through
    `Operator.children` whose record is not in the state (a config that
    writes it some other way) is keyed by its parent's path and its
    position among the children. A fingerprint value
    ``"unhashable:<name>"`` warns `UnhashableStateWarning`, once per
    operator class.

    Args:
        op: The operator (or pipeline).

    Returns:
        A mapping from path to fingerprint, without the empty ones.

    Raises:
        TypeError: A fingerprint is not a mapping of strings to strings.

    Example:
        >>> from pipekit_ops import Identity, Sequential
        >>> fingerprints(Sequential([Identity()]))
        {}
    """
    return state_and_fingerprints(op)[1]


def state_and_fingerprints(
    op: Operator,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """``op.state`` and `fingerprints` of ``op``, from one pass over the state."""
    records: list[tuple[dict[str, Any], Operator]] = []
    token = STATE_RECORDS.set(records)
    try:
        state = op.state
    finally:
        STATE_RECORDS.reset(token)
    # `records` keeps every dict alive, so no id is reused while it is read
    behind = {id(record): node for record, node in records}
    # every place each operator's record sits in the state (an operator
    # shared by two branches has two), found whether or not `children`
    # lists the operator
    located: dict[int, list[list[Any]]] = {}

    def locate(value: Any, path: list[Any]) -> None:
        if isinstance(value, dict):
            node = behind.get(id(value))
            if node is not None:
                located.setdefault(id(node), []).append(path)
            for key in sorted(value, key=str):
                locate(value[key], [*path, key])
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                locate(item, [*path, i])

    locate(state, [])
    found: dict[str, dict[str, str]] = {}

    def record(node: Operator, paths: list[list[Any]]) -> None:
        printed = node.fingerprint()
        _check(node, printed)
        if printed:
            for path in paths:
                found[stable_json(path)] = dict(printed)
            _warn_unhashable(node, printed)

    # every operator whose record is in the state, wherever it is held ...
    nodes = {id(node): node for _, node in records}
    for key, paths in located.items():
        record(nodes[key], paths)

    # ... and, through `children` of each of them, those whose record is not
    # under their parent's: kept outside the state, or written elsewhere in it
    def walk(node: Operator, paths: list[list[Any]], above: tuple[int, ...]) -> None:
        for i, child in enumerate(node.children()):
            if id(child) in above or any(
                _under(inner, outer)
                for inner in located.get(id(child), ())
                for outer in paths
            ):
                continue
            where = [[*path, "children", i] for path in paths]
            record(child, where)
            walk(child, where, (*above, id(child)))

    if id(op) not in located:
        record(op, [[]])
    walk(op, located.get(id(op)) or [[]], (id(op),))
    for key, paths in located.items():
        walk(nodes[key], paths, (key,))
    return state, found


def _under(inner: list[Any], outer: list[Any]) -> bool:
    """True if the state path ``inner`` lies below ``outer``."""
    return len(inner) > len(outer) and inner[: len(outer)] == outer


def _warn_unhashable(node: Operator, printed: dict[str, str]) -> None:
    """Warn `UnhashableStateWarning` the first time ``node``'s class hides state."""
    cls = type(node)
    if cls in _WARNED:
        return
    hidden = sorted(k for k, v in printed.items() if v.startswith(UNHASHABLE))
    if not hidden:
        return
    warnings.warn(
        f"{cls.__name__} holds {', '.join(hidden)} with no content to digest, so "
        "pipeline_hash does not change when it changes. Make it an Operator or an "
        "Equinox module to fingerprint it.",
        UnhashableStateWarning,
        # point at the caller of pipeline_hash, however deep the walk went
        skip_file_prefixes=(os.path.dirname(os.path.dirname(__file__)),),
    )
    # after the warning: one turned into an error must raise on every call
    _WARNED.add(cls)


def _check(node: Operator, printed: Any) -> None:
    """Raise unless ``printed`` maps strings to strings."""
    if not isinstance(printed, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in printed.items()
    ):
        raise TypeError(
            f"{type(node).__name__}.fingerprint() must return a dict of str to "
            f"str digests, got {printed!r}. Digest arrays with array_digest and "
            "models with model_digest."
        )


def _is_prng_key(x: Any) -> bool:
    """True for a JAX typed PRNG key array (only if JAX is already imported)."""
    if "jax" not in sys.modules or not hasattr(x, "dtype"):
        return False
    import jax

    try:
        return bool(jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key))
    except TypeError:
        return False


def _is_equinox_module(model: Any) -> bool:
    """True for an Equinox module (only if Equinox is already imported)."""
    if "equinox" not in sys.modules:
        return False
    import equinox as eqx

    return isinstance(model, eqx.Module)


def _equinox_digest(model: Any) -> str:
    """``sha256(class path ‖ str(treedef) ‖ leaf bytes)``, or ``"unhashable:…"``."""
    import jax

    leaves, treedef = jax.tree_util.tree_flatten(model)
    cls = type(model)
    chunks: list[str | bytes] = [
        f"{cls.__module__}.{cls.__qualname__}",
        b"\x00",
        _ADDRESS.sub("", str(treedef)),
    ]
    for leaf in leaves:
        digest = _value_identity(leaf)
        if digest is None:
            return f"{UNHASHABLE}{cls.__name__}.{_name(leaf)}"
        chunks += [b"\x00", digest]
    # a static value is in the tree structure only as its repr, which says
    # nothing of a callable or an object once the address is removed
    for value in _static_values(model):
        digest = _value_identity(value)
        if digest is None:
            return f"{UNHASHABLE}{cls.__name__}.{_name(value)}"
        chunks += [b"\x00", digest]
    return sha256_hex(*chunks)


def _value_identity(value: Any) -> str | None:
    """A string that identifies a value of an Equinox module, or None.

    An array is identified by `array_digest`, a callable by
    `_callable_identity`, and ``None``, a bool, a number or a string by its
    type and repr. Anything else (an object whose repr is only its class
    and address) has no identity.
    """
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return array_digest(value)
    if callable(value) and not isinstance(value, type):
        return _callable_identity(value)
    if value is None or isinstance(value, (bool, int, float, complex, str)):
        return f"{type(value).__name__}:{value!r}"
    if isinstance(value, type):
        return f"type:{value.__module__}.{value.__qualname__}"
    return None


def _name(value: Any) -> str:
    """A callable's name, or a value's type name, for an unhashable digest."""
    return callable_name(value) if callable(value) else type(value).__name__


def _callable_identity(fn: Any) -> str | None:
    """``"callable:<module>.<qualname>"``, or None if that does not identify ``fn``.

    A closure, a function defined inside another function, a method bound
    to an object, or an object with ``__call__`` (which has no qualified
    name of its own) can share a name with another that computes something
    else. A module-level function is identified by its module and name; a
    module-level lambda (Equinox's MLP holds one) also by the line it
    starts on, since every lambda is named ``<lambda>``.
    """
    name = getattr(fn, "__qualname__", None)
    bound = getattr(fn, "__self__", None)
    if (
        not isinstance(name, str)
        or "<locals>" in name
        or getattr(fn, "__closure__", None)
        or not isinstance(bound, (types.ModuleType, type, type(None)))
    ):
        return None
    identity = f"callable:{getattr(fn, '__module__', None) or ''}.{name}"
    if "<lambda>" in name:
        code = getattr(fn, "__code__", None)
        if code is None:
            return None
        identity += f":{code.co_firstlineno}"
    return identity


def _static_values(obj: Any, static: bool = False) -> Iterator[Any]:
    """The values held in static fields of the Equinox modules in ``obj``.

    Inside a static field the containers (lists, tuples, dicts) are
    searched too; ``static`` says whether ``obj`` is inside one.
    """
    import dataclasses

    import equinox as eqx

    if isinstance(obj, eqx.Module):
        for field in dataclasses.fields(obj):
            value = getattr(obj, field.name, None)
            yield from _static_values(
                value, static or bool(field.metadata.get("static", False))
            )
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _static_values(item, static)
    elif isinstance(obj, dict):
        for key in sorted(obj, key=str):
            yield from _static_values(obj[key], static)
    elif static:
        yield obj

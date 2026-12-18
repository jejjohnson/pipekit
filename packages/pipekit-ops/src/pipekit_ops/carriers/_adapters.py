"""Named-array adapters — how carrier-agnostic code reaches a carrier.

A carrier is anything with named dims and a raw array inside: a
`pipekit_array.DimArray`, an ``xr.DataArray``, a geoarray ``GeoArray``.
Code that works on any of them (``KernelOp``, the dim-level functions,
``Sequential.summary``) reaches it through an *adapter* registered per
carrier type, not through methods on the carrier, so no carrier library
imports pipekit in its core and ``xr.DataArray`` needs no accessor.

- `NamedArrayAdapter` — the protocol every adapter satisfies.
- `LabelledAdapter` — one optional method, ``relabel``, for adapters
  whose carriers hold labels the dim-level functions must set on a new
  or renamed dim (pipekit-array ADR A22).
- `register_adapter` / `unregister_adapter` / `get_adapter` — the one
  registry, looked up along the carrier type's MRO. Carrier libraries
  register on import: pipekit-array registers `DimArray`; geoarray
  registers its carriers.
- `register_lazy_adapter` — a loader for a carrier family whose library
  may not be imported yet: pipekit-array registers one for
  ``xr.DataArray``, so importing it never imports xarray, and the adapter
  loads the first time a DataArray arrives.
- `signature_of` — a carrier's `Signature`, through its adapter.
- `MissingAdapterError` — a known carrier family with nothing registered.
- `backend_name`, `backend_of`, `BackendError` — which array backend a
  raw array or a carrier sits on (``"numpy"``, ``"jax"``, ``"dask"``),
  for ``Operator.backends`` and pipekit-array's kernels.
- `to_backend` — a value moved between NumPy and JAX, carriers through
  their adapter; `ConvertingAdapter` is the optional method for carriers
  with more arrays than their data.
- `MissingValueAdapter` — the optional method for carriers that mark
  missing elements in their data (a fill value).

The registry lives here, in pipekit core, because pipekit-array already
depends on pipekit: a lookup from core into pipekit-array would be a
cycle (PK-P1). pipekit core ships no adapter itself.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Literal, Protocol, runtime_checkable

from pipekit_ops.carriers._signature import Signature


__all__ = [
    "BackendError",
    "ConvertingAdapter",
    "LabelledAdapter",
    "MissingAdapterError",
    "MissingValueAdapter",
    "NamedArrayAdapter",
    "backend_name",
    "backend_of",
    "get_adapter",
    "register_adapter",
    "register_lazy_adapter",
    "register_signature_reader",
    "signature_of",
    "to_backend",
    "unregister_adapter",
]


@runtime_checkable
class NamedArrayAdapter(Protocol):
    """What carrier-agnostic code needs from one carrier family.

    Every method takes the carrier as its first argument, so one adapter
    instance serves every carrier of its type.
    """

    def dims(self, x: Any) -> tuple[str, ...]:
        """The dim names, one per axis, in axis order: ``("band", "y", "x")``."""
        ...

    def data(self, x: Any) -> Any:
        """The raw array: NumPy, JAX or dask."""
        ...

    def labels(self, x: Any, dim: str) -> tuple[Any, ...] | None:
        """The static labels of one dim (band names, level values), or None."""
        ...

    def isel(self, x: Any, indexers: dict[str, Any]) -> Any:
        """Select by position on named dims.

        Slices the data and every coordinate, label and geometry leaf on
        those dims together; an integer index drops its dim.
        """
        ...

    def rewrap(self, x: Any, data: Any, dims: tuple[str, ...]) -> Any:
        """A carrier around new data, built on ``x``.

        Dims kept from ``x`` keep their metadata, dropped dims lose it,
        new dims get none. Never used for selection. A geo carrier whose
        spatial dim was consumed may return a different carrier (a
        ``DimArray``).
        """
        ...

    def check_compatible(self, *xs: Any) -> tuple[Any, ...]:
        """Every carrier back, checked to combine element by element.

        Raises when they cannot (a different grid, different coordinates).
        A check that can only run when a compiled program runs (a traced
        transform under ``jit``) is attached to the carriers handed back,
        so callers must use what this returns.
        """
        ...

    def signature(self, x: Any) -> Signature:
        """The carrier's named dims, sizes and dtype."""
        ...


@runtime_checkable
class LabelledAdapter(Protocol):
    """An adapter that can set the labels of named dims (optional).

    ``rewrap`` keeps labels by dim name, so it cannot label a dim whose
    name or labels are new (``rename``, ``merge_dims``, ``split_dims``,
    ``broadcast_like``). Code that must set them calls ``relabel`` after
    ``rewrap``; an adapter without it still serves every other function.
    """

    def relabel(self, x: Any, labels: Mapping[str, tuple[Any, ...] | None]) -> Any:
        """``x`` with the labels of the named dims set; None removes a dim's labels.

        Each tuple has one entry per index of its dim; dims left out keep
        theirs.
        """
        ...


@runtime_checkable
class ConvertingAdapter(Protocol):
    """An adapter that moves a whole carrier between NumPy and JAX (optional).

    Without it `to_backend` converts the data and calls ``rewrap``, which is
    all a carrier with one array needs. A carrier with more arrays (a swath's
    latitudes and longitudes, a point set's times) moves each of them here.
    """

    def to_backend(self, x: Any, backend: Literal["numpy", "jax"]) -> Any:
        """``x`` with every array on ``backend``."""
        ...


@runtime_checkable
class MissingValueAdapter(Protocol):
    """An adapter whose carriers mark missing elements in their data (optional).

    A formula behind ``pipekit_array.kernels.elementwise`` sees raw arrays,
    so it computes on a fill value as if it were data. ``elementwise`` hands
    its result to ``keep_missing``, which marks the elements that were missing
    in an input. The dim-level functions and ``KernelOp`` do not call it.
    """

    def keep_missing(self, out: Any, *inputs: Any) -> Any:
        """``out`` with its elements missing wherever an input's element was.

        ``out`` has the dims of all the inputs; an input may lack some.
        """
        ...


_REGISTRY: dict[type, NamedArrayAdapter] = {}

#: module prefix of a carrier type -> a loader that registers its adapter
_LAZY: dict[str, Callable[[], None]] = {}

#: carriers whose adapter ships behind an extra, by exact type
#: (``module.qualname``) -> how to get it. Only carriers: an ``xr.Dataset``
#: or ``xr.Variable`` is not one, so it passes through as a plain value.
_EXTRA_HINTS: dict[str, str] = {
    "xarray.core.dataarray.DataArray": (
        "pip install 'pipekit-array[xarray]', then import pipekit_array"
    ),
}


class MissingAdapterError(TypeError):
    """A carrier from a known family arrived with no adapter registered."""


def register_adapter(carrier_type: type, adapter: NamedArrayAdapter) -> None:
    """Register ``adapter`` for ``carrier_type`` and its subclasses.

    Re-registering a type replaces its adapter.

    Raises:
        TypeError: if ``carrier_type`` is not a class, or ``adapter`` does
            not satisfy `NamedArrayAdapter`.
    """
    if not isinstance(carrier_type, type):
        raise TypeError(
            f"register_adapter needs a class, got {type(carrier_type).__name__}."
        )
    if not isinstance(adapter, NamedArrayAdapter):
        raise TypeError(
            f"{type(adapter).__name__} does not satisfy NamedArrayAdapter "
            "(dims, data, labels, isel, rewrap, check_compatible, signature)."
        )
    _REGISTRY[carrier_type] = adapter


def register_lazy_adapter(module_prefix: str, loader: Callable[[], None]) -> None:
    """Register ``loader`` for carrier types defined under ``module_prefix``.

    The first time `get_adapter` meets an unregistered type whose module
    starts with ``module_prefix`` (``"xarray."``), it calls ``loader``
    once, which registers the real adapter, and looks again. The carrier's
    library is already imported by then, so nothing is imported early.
    """
    _LAZY[module_prefix] = loader


def unregister_adapter(carrier_type: type) -> None:
    """Remove the adapter registered for exactly ``carrier_type``, if any."""
    _REGISTRY.pop(carrier_type, None)


def get_adapter(x: Any) -> NamedArrayAdapter | None:
    """The adapter for ``x``'s type, or ``None`` for an unnamed value.

    Looks the type up along its MRO, so a subclass gets its base's
    adapter unless it has its own (the closest registration wins).

    Raises:
        MissingAdapterError: if ``x`` is a carrier whose adapter ships
            behind an extra and is not registered (an ``xr.DataArray``
            without ``pipekit-array[xarray]``, or before ``pipekit_array``
            is imported), so it is never silently treated as a raw array.
            Other values of that library (an ``xr.Dataset``) return ``None``.

    Example:
        >>> get_adapter([1.0, 2.0]) is None
        True
    """
    cls = type(x)
    adapter = _lookup(cls)
    if adapter is not None:
        return adapter
    # a carrier's library (or a subclass's base library) may load its adapter
    modules = [base.__module__ for base in cls.__mro__]
    for prefix in list(_LAZY):
        if any(module.startswith(prefix) for module in modules):
            # load once: a loader that registers nothing is not retried
            _LAZY.pop(prefix)()
            adapter = _lookup(cls)
            if adapter is not None:
                return adapter
    # a subclass of a known carrier gets its base's hint
    for base in cls.__mro__:
        name = f"{base.__module__}.{base.__qualname__}"
        hint = _EXTRA_HINTS.get(name)
        if hint is not None:
            raise MissingAdapterError(
                f"{cls.__module__}.{cls.__qualname__} needs its named-array "
                f"adapter: {hint}."
            )
    return None


def _lookup(cls: type) -> NamedArrayAdapter | None:
    for base in cls.__mro__:
        adapter = _REGISTRY.get(base)
        if adapter is not None:
            return adapter
    return None


def signature_of(x: Any) -> Any:
    """``x``'s `Signature` if it is a registered carrier; ``x`` itself otherwise.

    A `Signature` and ``None`` pass through unchanged, and so does any
    other value, so domain libraries that thread their own signature
    types keep working.
    """
    if x is None or isinstance(x, Signature):
        return x
    reader = _signature_reader(type(x))
    if reader is not None:
        found = reader(x)
    else:
        adapter = get_adapter(x)
        if adapter is None:
            return x
        found = adapter.signature(x)
    if isinstance(found, Signature) and found.carrier is None:
        found = replace(found, carrier=type(x).__name__)
    return found


#: carrier type -> the function that reads its `Signature`
_SIGNATURE_READERS: dict[type, Callable[[Any], Signature]] = {}


def register_signature_reader(cls: type, read: Callable[[Any], Signature]) -> None:
    """Read the `Signature` of a ``cls`` value with ``read`` in `signature_of`.

    A reader wins over the carrier's `NamedArrayAdapter`, so a domain library
    can fill in ``carrier``, ``extras`` and ``labels`` for a type whose adapter
    knows only dims and dtype, or describe a type that has no adapter at all.
    Subclasses of ``cls`` are read with it too, unless they have their own.

    Args:
        cls: The carrier type.
        read: ``value -> Signature``; it should read metadata only, never
            the values.

    Example:
        >>> class Scene:
        ...     shape = (3, 4)
        >>> def read(scene):
        ...     dims = (("y", 3), ("x", 4))
        ...     return Signature(dims=dims, extras={"crs": "EPSG:4326"})
        >>> register_signature_reader(Scene, read)
        >>> signature_of(Scene()).carrier
        'Scene'
    """
    _SIGNATURE_READERS[cls] = read


def _signature_reader(cls: type) -> Callable[[Any], Signature] | None:
    """The reader registered for ``cls`` or its nearest base, if any."""
    for base in cls.__mro__:
        reader = _SIGNATURE_READERS.get(base)
        if reader is not None:
            return reader
    return None


class BackendError(TypeError, ValueError):
    """Inputs on more than one backend, or a backend the code does not run on.

    A `TypeError`, because the type of an input decides its backend, and a
    `ValueError`, which the plain functions of `pipekit_array.arrays` raise
    for every other input they cannot take.
    """


def backend_name(data: Any) -> str:
    """``"jax"``, ``"dask"`` or ``"numpy"`` for raw data (tracers count as JAX).

    Example:
        >>> backend_name([1.0, 2.0])
        'numpy'
    """
    module = type(data).__module__
    if module.startswith(("jax", "jaxlib")) or "Tracer" in type(data).__name__:
        return "jax"
    if module.startswith("dask."):
        return "dask"
    return "numpy"


def _array_types() -> tuple[type, ...]:
    """The array types of the backends already imported (nothing is imported).

    NumPy's ``ndarray``, ``jax.Array`` (tracers included) and dask's
    ``Array``; a NumPy scalar, a dtype or any other object of those
    libraries is not an array.
    """
    found: list[type] = []
    for module, name in (
        ("numpy", "ndarray"),
        ("jax", "Array"),
        ("dask.array", "Array"),
    ):
        mod = sys.modules.get(module)
        cls = getattr(mod, name, None) if mod is not None else None
        if isinstance(cls, type):
            found.append(cls)
    return tuple(found)


def backend_of(x: Any) -> str | None:
    """The backend of a carrier or a raw array; ``None`` for any other value.

    A registered carrier answers through its adapter's raw data; a NumPy,
    JAX (tracers included) or dask array answers for itself. Anything else
    (a number, a NumPy scalar or dtype, a string, a table) has no backend.

    Example:
        >>> import numpy as np
        >>> backend_of(np.zeros(3)), backend_of(np.int64(0)), backend_of("a.tif")
        ('numpy', None, None)
    """
    adapter = get_adapter(x)
    if adapter is not None:
        return backend_name(adapter.data(x))
    if isinstance(x, _array_types()):
        return backend_name(x)
    return None


def to_backend(x: Any, backend: Literal["numpy", "jax"]) -> Any:
    """``x`` with its NumPy and JAX arrays on one of the two backends.

    Carriers convert through their adapter (`ConvertingAdapter`, or ``rewrap``
    of the converted data), raw arrays directly, and the items of a list,
    tuple or dict each on their own. Any other value comes back as it is: a
    number, a dask array, a table, and an array whose dtype JAX has not
    (dates, strings, objects). A NumPy copy of JAX data is writable.

    Args:
        x: A carrier, an array, a container of them, or any other value.
        backend: ``"numpy"`` or ``"jax"``.

    Example:
        >>> import numpy as np
        >>> data, path = to_backend([np.zeros(2), "a.tif"], "numpy")
        >>> data.shape, path
        ((2,), 'a.tif')
    """
    adapter = get_adapter(x)
    if adapter is not None:
        own = getattr(adapter, "to_backend", None)
        if own is not None:
            return own(x, backend)
        data = adapter.data(x)
        moved = _to_backend(data, backend)
        return x if moved is data else adapter.rewrap(x, moved, adapter.dims(x))
    if isinstance(x, dict):
        return {key: to_backend(value, backend) for key, value in x.items()}
    if isinstance(x, (list, tuple)):
        items = [to_backend(item, backend) for item in x]
        if hasattr(x, "_fields"):  # a namedtuple takes its fields one by one
            return type(x)(*items)
        return type(x)(items)
    if isinstance(x, _array_types()):
        return _to_backend(x, backend)
    return x


def _to_backend(data: Any, backend: str) -> Any:
    """A raw array on ``backend``; itself if it is there or cannot go."""
    current = backend_name(data)
    if current == backend or current == "dask":
        return data
    dtype = getattr(data, "dtype", None)
    # isbuiltin 2: a dtype a library added to NumPy, such as bfloat16
    numeric = (
        getattr(dtype, "kind", "O") in "biufc" or getattr(dtype, "isbuiltin", 0) == 2
    )
    if not isinstance(data, _array_types()) or not numeric:
        return data
    if backend == "numpy":
        import numpy as np

        # np.asarray of a JAX array is read-only
        return np.array(data)
    import jax.numpy as jnp

    return jnp.asarray(data)

"""Operator base class — the composition primitive.

Every concrete operator (`MaskClouds`, `NDVI`, `ModelOp`, …) subclasses
`Operator` and implements `_apply`. The base class handles three
behaviours every operator inherits:

1. **Dual-mode `__call__`** — `op(x)` runs eagerly on data; `op(node)`
   builds a `Node` in a `Graph`. Subclasses only implement `_apply`.
2. **Config round-trip via `ConfigMixin`** — `get_config()` is
   auto-derived from `__init__` parameter names by reading matching
   instance attributes. Subclasses opt out with
   `__config_mixin_auto__ = False` or exclude fields with
   `__config_exclude__ = ("foo",)`.
3. **JSON-safe `state` / `from_state`** — a serialisable record that
   round-trips through any subclass of `Operator` that's been imported,
   nested operators included: a child operator appears in its parent's
   config as its own `state` record, and `from_state` rebuilds the tree
   from the leaves up.

Operators that themselves hold non-serialisable runtime state — user
closures (`Tap`, `Lambda`, `Branch`, …) or runtime arrays — set
`forbid_in_yaml = True` to signal that `get_config()` is a debug repr,
not a faithful round-trip; `from_state` refuses flagged classes, at any
depth, and `check_pickleable` surfaces flagged instances as
pickling hazards. Operators that merely *nest* other operators (`Cache`,
`Try`, the parallel maps, …) do not set the flag: they round-trip, and
nesting is discovered structurally by `check_pickleable`.

See master plan Report 2, Group A.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from pipekit_ops.carriers._adapters import (
    BackendError,
    backend_of,
    signature_of,
    to_backend,
)
from pipekit_ops.carriers._guards import report_move
from pipekit_ops.carriers._tracing import is_traced


if TYPE_CHECKING:
    from pipekit_ops.core._sequential import Sequential


# The carrier that flows through a pipeline. `Carrier = Any` because
# pipekit is carrier-agnostic — sister libraries narrow this at their
# own signatures (geotoolz → GeoTensor, xr_toolz → xr.Dataset, etc.).
Carrier = Any


# Shared "argument was omitted" sentinel — distinguishes an omitted
# parameter from an explicit None (used by `Sequential._apply` and
# `qc.AssertAttr`).
#: While `pipekit_ops.fingerprints` builds a pipeline's state, every state
#: record and the operator it came from, so a fingerprint can be keyed by
#: where its operator sits in the state.
STATE_RECORDS: ContextVar[list[tuple[dict[str, Any], Operator]] | None] = ContextVar(
    "STATE_RECORDS", default=None
)


#: Printers that `pipekit_ops.display` installs when it is imported, by name
#: (``"summary"``): core comes before display, so it cannot import them.
PRINTERS: dict[str, Callable[..., Any]] = {}

#: How operators print; `pipekit_ops.set_display` changes it.
#: ``changed_only``: a repr shows only the settings that differ from their
#: defaults, as scikit-learn's ``print_changed_only`` does.
#: ``style``: ``"html"`` lets a notebook draw `_repr_html_`, ``"text"`` not.
DISPLAY: dict[str, Any] = {"changed_only": True, "style": "html"}


class _Missing:
    """The type of `_MISSING`; a copy unpickles to the same object."""

    def __reduce__(self) -> str:
        # a pickled `Get("id")` sent to a process keeps `default is _MISSING`
        return "_MISSING"

    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


class ConfigMixin:
    """Auto-derive `get_config()` from `__init__` parameter names.

    Reads `inspect.signature(type(self).__init__)`, then for each
    declared parameter name looks up the matching instance attribute on
    `self`. The discipline: store `__init__` kwargs as attributes of the
    same name (the geotoolz / xr_toolz convention).

    Opt-out: set ``__config_mixin_auto__ = False`` to disable
    auto-derivation entirely (subclasses then must override
    `get_config` themselves).

    Exclude: set ``__config_exclude__ = ("field_a",)`` to skip specific
    parameters (useful for runtime-only state).

    Subclasses can override `get_config` directly when auto-derivation
    isn't appropriate (e.g. `Sequential` whose config is a list of
    nested operators, not constructor parameters).
    """

    __config_mixin_auto__: ClassVar[bool] = True
    __config_exclude__: ClassVar[tuple[str, ...]] = ()

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of constructor args."""
        if not type(self).__config_mixin_auto__:
            return {}
        init = type(self).__init__
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            return {}
        excluded = set(type(self).__config_exclude__)
        config: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if name in excluded:
                continue
            if hasattr(self, name):
                config[name] = getattr(self, name)
        return config


class Operator(ConfigMixin):
    """Base class for pipekit operators.

    Subclasses implement ``_apply(self, *args, **kwargs)``. The base
    class dispatches ``__call__`` to either ``_apply`` (eager) or
    `Node` construction (symbolic) based on whether any positional
    argument is a graph node.

    Attributes:
        forbid_in_yaml: ``True`` on subclasses that *directly* hold
            non-serialisable user state (callables, closures, runtime
            arrays, RNGs). YAML loaders and `from_state` refuse to
            instantiate flagged operators; `check_pickleable`
            surfaces them as pickleability warnings. Operators that only
            nest other operators leave this ``False`` — the walker finds
            flagged children structurally. Default ``False``.
        _terminal: ``True`` on subclasses that legitimately return
            ``None`` (or otherwise break the carrier-in / carrier-out
            contract). `Sequential` rejects terminal operators except
            as the last step. Default ``False``.
        backends: The array backends the operator runs on (``"numpy"``,
            ``"jax"``, ``"dask"``), or ``None`` (the default) for an
            operator that does not care. When set, NumPy and JAX inputs
            go where the operator runs: NumPy joins JAX if it lists
            ``"jax"``; otherwise JAX data goes to the host, and the result
            comes back as JAX. `pipekit_ops.guard` reports each move. An
            input on any other backend, a mix with dask, or a traced input
            of an operator without ``"jax"`` raises
            `pipekit_ops.carriers.BackendError` before ``_apply`` runs.
            Values with no backend (numbers, strings, tables) stay as they
            are.
        traceable: ``False`` on an operator that must not run inside
            ``jax.jit``: it stores what it computes, or acts on the world.
            `pipekit_ops.jit_report` reads it; nothing else does. Default
            ``True``.

    Example:
        Define and compose::

            class Scale(Operator):
                def __init__(self, factor: float) -> None:
                    self.factor = factor

                def _apply(self, x):
                    return x * self.factor

            pipe = Scale(0.5) | Scale(2.0)   # Sequential([Scale(0.5), Scale(2.0)])
            assert pipe(10.0) == 10.0
    """

    forbid_in_yaml: ClassVar[bool] = False
    _terminal: ClassVar[bool] = False
    backends: ClassVar[tuple[str, ...] | None] = None
    traceable: ClassVar[bool] = True
    # True on a wrapper that calls each child on its own input (`Cache`,
    # `Retry`, `Branch`, …); `child_signature` reads it.
    hands_input_to_children: ClassVar[bool] = False
    # Stateful-pipeline marker — `StatefulOperator` overrides to True; the
    # `Sequential` plumbing reads this to decide whether to thread state.
    # See `pipekit_ops.core` (Group M).
    _is_stateful: ClassVar[bool] = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Take ``name=`` for an operator with no constructor of its own.

        ``Identity(name="skip")`` reaches ``object.__init__``, which ignores
        its arguments because ``__new__`` is overridden; the name is set
        here, and any other argument is refused, as Python does for a class
        without a constructor. Every other operator takes ``name=`` in its
        wrapped ``__init__`` (see `__init_subclass__`).

        Raises:
            TypeError: If an operator with no constructor is given an
                argument other than ``name``.
        """
        op = super().__new__(cls)
        if cls.__init__ is object.__init__:
            if args or kwargs.keys() - {"name"}:
                raise TypeError(f"{cls.__name__}() takes no arguments except name=")
            if kwargs.get("name") is not None:
                _set_name(op, kwargs["name"])
        return op

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Let every subclass take ``name=`` without declaring it.

        A subclass's own ``__init__`` is wrapped so that it accepts a
        keyword ``name``, which sets the display name and never reaches
        the original. ``inspect.signature`` still reads the original
        (``functools.wraps``), so ``get_config`` and the saved state are
        unchanged. A class whose ``__init__`` declares ``name`` itself
        (`Tap`, `AssertAttr`) or takes ``**kwargs`` (`MergeDims`, whose
        keywords are dims) keeps its own meaning for it, and a class
        whose ``__init__`` is written after it is created (a dataclass, an
        Equinox module) does not take ``name=``.
        """
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None or getattr(init, "_takes_name", False):
            return
        try:
            params = inspect.signature(init).parameters
        except (TypeError, ValueError):
            return
        if "name" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return

        @functools.wraps(init)
        def __init__(self: Operator, *args: Any, name: str | None = None, **kw: Any):
            init(self, *args, **kw)
            if name is not None:
                _set_name(self, name)

        # setattr: an assignment would tell a type checker that every
        # operator's constructor is this wrapper
        setattr(__init__, "_takes_name", True)  # noqa: B010
        setattr(cls, "__init__", __init__)  # noqa: B010

    @property
    def name(self) -> str:
        """The operator's display name.

        The ``name=`` it was built with, else the snake_case of its class
        (``MatchedFilter`` → ``"matched_filter"``). A container names its
        children with `named_children`, where a child without a name of
        its own takes the key or attribute it is held under. The name is
        for people: it is not part of `get_config`, so it changes neither
        the saved state nor `pipeline_hash`.
        """
        held = self.__dict__
        if "_display_name" in held:
            return held["_display_name"]
        if "name" in held:
            # pickled before ``name`` was a property: a setting of its own
            # (`AssertHasAttribute`, `Tap`) sits in the instance dict
            return held["name"]
        return snake_case(type(self).__name__)

    @name.setter
    def name(self, value: str) -> None:
        # a subclass that keeps a ``name`` setting of its own (`Tap`) stores
        # it here; only ``name=`` through the wrapped constructor is explicit,
        # and renaming an operator that has one renames it for look-ups too
        self.__dict__["_display_name"] = value
        if "_explicit_name" in self.__dict__:
            _set_name(self, value)

    def named_children(self) -> dict[str, Operator]:
        """The direct children (`children`) keyed by their display names.

        A child's name is its own ``name=``, else the dict key or
        attribute it is held under (a `Sequential` built from a dict
        names its steps), else the snake_case of its class. Names that
        were not given are made unique among siblings with a suffix
        (``rescale``, ``rescale_1``), as Keras does. `Sequential` and `Graph`
        refuse two children given one name when they are built.

        Example:
            >>> from pipekit_ops import Identity, Sequential
            >>> pipe = Sequential({"first": Identity(), "second": Identity()})
            >>> list(pipe.named_children())
            ['first', 'second']
        """
        keys: dict[int, list[str]] = {}
        for key, child in self._held():
            keys.setdefault(id(child), []).append(key)
        held: list[tuple[str | None, Operator]] = []
        for child in self.children():
            left = keys.get(id(child))
            held.append((left.pop(0) if left else None, child))
        return unique_names(held)

    def _held(self) -> list[tuple[str, Operator]]:
        """Each child held under an attribute or a dict key, once per place."""
        held: list[tuple[str, Operator]] = []
        for attr, value in getattr(self, "__dict__", {}).items():
            if attr.startswith("_"):
                continue
            if isinstance(value, Operator):
                held.append((attr, value))
            elif isinstance(value, dict):
                held.extend(
                    (key, item)
                    for key, item in value.items()
                    if isinstance(item, Operator) and isinstance(key, str)
                )
        return held

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Dispatch eager vs symbolic on positional arguments.

        If any positional argument is a `Node` (which `Input` subclasses),
        all positional args must be `Node`s and the call returns a new
        `Node` recording this operator and its parents. Otherwise the
        call routes to `_apply`. Subclasses override `_apply`, not
        `__call__`.

        Raises:
            BackendError: ``backends`` is set, and the inputs sit on a
                backend that cannot move to one it lists, or are traced and
                it does not list JAX.
            TypeError: if graph-construction mode is triggered (at
                least one `Node` arg) but other positional args are not
                `Node`s. Mixing nodes and literals would crash
                downstream when `Graph` walks ``parents``; reject it at
                construction with a clear message.
        """
        # Lazy import to break the operator <-> graph circular dependency.
        from pipekit_ops.core._graph import Node

        if any(isinstance(a, Node) for a in args):
            non_node = [
                (i, type(a).__name__)
                for i, a in enumerate(args)
                if not isinstance(a, Node)
            ]
            if non_node:
                raise TypeError(
                    f"{type(self).__name__}: graph-construction mode requires "
                    "every positional arg to be a Node. Non-Node arg(s) at "
                    f"position(s) {non_node!r}. Wrap literals in `Const(value)` "
                    "or supply them as a separate `Input`."
                )
            return Node(operator=self, parents=tuple(args))
        placed, named, on_host = self._place_inputs(args, kwargs)
        out = self._apply(*placed, **named)
        if on_host:
            out = to_backend(out, "jax")
        # Reserved hook dispatch — no-op in v0.1; Spy/Hook family lands later
        # without requiring every Operator subclass to be edited.
        self._dispatch_post_apply_hooks(args, out)
        return out

    def _place_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        backends: tuple[str, ...] | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any], bool]:
        """The inputs on a backend of ``backends``, and whether JAX data left JAX.

        ``backends`` is the class's own unless an override passes another (a
        `pipekit_array.KernelOp` has its kernel's).

        `__call__` runs it before ``_apply``, and returns the result to JAX
        when the third value is True; anything else that calls ``_apply``
        directly (`AsyncMap` awaiting a coroutine ``_apply``) does both too.

        Raises:
            BackendError: The inputs break ``backends``.
        """
        runs_on = self.backends if backends is None else backends
        if runs_on is None:
            return args, kwargs, False
        return _place(type(self).__name__, runs_on, args, kwargs)

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        """Implement the operator's behaviour. Override in subclasses."""
        raise NotImplementedError(f"{type(self).__name__} must implement _apply().")

    def _dispatch_post_apply_hooks(self, args: tuple[Any, ...], out: Any) -> None:
        """No-op in v0.1. Reserved for the Spy/Hook family (Group E v0.2)."""
        return None

    def compute_output_signature(self, input_signature: Any) -> Any:
        """Return the signature of this operator's output given an input signature.

        Default is passthrough — most carrier-agnostic operators preserve
        shape and dtype. Subclasses that reshape / reduce / retype override.
        Returning ``None`` signals "this operator does not track shape"
        (carriers without named dimensions); `Sequential.summary` and
        `Graph.summary` show ``?`` for it, and every later step in a
        `Sequential` is unknown too.

        Handed a carrier instead of a signature, the default reads the
        carrier's `Signature` through its registered adapter
        (`pipekit_ops.carriers.signature_of`), so ``Sequential.summary`` can
        start from data.

        The annotation is `Any` rather than `Signature | None` so domain
        libraries can thread their own signature types.
        """
        return signature_of(input_signature)

    def child_signature(self, key: str, input_signature: Any) -> Any:
        """The signature this operator hands its child ``key``, or ``None``.

        `pipekit_ops.inspect` (and so ``summary``, the repr card and
        ``plot``) reads each child of a wrapper with it. The default is
        the wrapper's own input when ``hands_input_to_children`` is set,
        and unknown otherwise: a wrapper may hand its child a slice, an
        item or a chunk. A wrapper that changes what its child sees
        overrides this (``ApplyAlong`` drops the dim it maps over).

        Args:
            key: The child's name, as in `named_children`.
            input_signature: The signature reaching this operator.

        Example:
            >>> from pipekit_ops import Identity, Retry
            >>> Retry(Identity()).child_signature("op", "sig")
            'sig'
        """
        return input_signature if self.hands_input_to_children else None

    def open(self) -> None:
        """Acquire what this operator holds for a run. The default does nothing.

        `pipekit_ops.opened` calls it once before a run, parents before
        children, in the order they run. An operator that installs a signal
        handler, starts a clock or opens a file overrides it. Calling an
        operator that was never opened works as it always has.
        """

    def close(self, ok: bool) -> None:
        """Release what `open` acquired. The default does nothing.

        `pipekit_ops.opened` calls it on each operator whose `open` returned,
        in reverse order, even when the run raised.

        Args:
            ok: ``False`` when the run raised, or when it ended on a `Stop`
                that is neither ``resumable`` nor ``complete``.
        """

    def children(self) -> tuple[Operator, ...]:
        """The operators this one holds directly, in the order they run.

        The default reads the public attributes (names not starting with
        ``_``) in the order they were set, and takes each one that is an
        `Operator`, or the operators among the items of a list or tuple, or
        among the values of a dict. Private attributes are implementation
        detail and are not read. A container whose children run in another
        order overrides this (`Graph`, `Cache`).

        Returns:
            The direct children; grandchildren are their children's.

        Example:
            >>> from pipekit_ops import Identity, Sequential, Try
            >>> a, b = Identity(), Identity()
            >>> Sequential([a, b]).children() == (a, b)
            True
            >>> Try(a, b, on=(KeyError,)).children() == (a, b)
            True
        """
        found: list[Operator] = []
        for name, value in getattr(self, "__dict__", {}).items():
            if name.startswith("_"):
                continue
            if isinstance(value, Operator):
                found.append(value)
            elif isinstance(value, dict):
                found.extend(v for v in value.values() if isinstance(v, Operator))
            elif isinstance(value, (list, tuple)):
                found.extend(v for v in value if isinstance(v, Operator))
        return tuple(found)

    def summary(
        self,
        input_signature: Any = None,
        *,
        expand_nested: bool = False,
        columns: Sequence[str] | None = None,
        line_length: int | None = None,
        print_fn: Callable[[str], Any] | None = None,
    ) -> str:
        """A Keras-style summary table of this operator and its steps.

        One row per step with its name and type, what it gives (carrier,
        shape, dtype, grid, units), its parameter count and its fitted
        values; a footer with the totals, the backends and the hash. Nothing
        runs: signatures are carried through `compute_output_signature`.
        See `pipekit_ops.display.summary` for the arguments.

        Example:
            >>> from pipekit_ops import Identity, Sequential
            >>> print(Sequential({"skip": Identity()}).summary().splitlines()[0])
            Sequential "sequential"
        """
        options: dict[str, Any] = {
            "expand_nested": expand_nested,
            "line_length": line_length,
            "print_fn": print_fn,
        }
        if columns is not None:
            options["columns"] = columns
        return PRINTERS["summary"](self, input_signature, **options)

    def fitted_state(self) -> dict[str, FittedAttr]:
        """What the operator has learned: each fitted attribute's shape and dtype.

        The default follows scikit-learn: the public attributes whose names
        end in ``_`` (``mean_``, ``cov_``) and hold an array or a number,
        in the order they were set. Shapes and dtypes are read, never
        values, so an attribute traced by JAX reports its shape too. An
        operator that keeps its learned state elsewhere overrides this.

        Returns:
            ``{attribute: FittedAttr}``; empty before `fit`, or for an
            operator that learns nothing.

        Example:
            >>> from pipekit_ops import Identity
            >>> op = Identity()
            >>> op.fitted_state()
            {}
            >>> op.scale_ = 0.5
            >>> op.fitted_state()["scale_"]
            FittedAttr(shape=(), dtype='float64', nbytes=8)
        """
        fitted: dict[str, FittedAttr] = {}
        for attr, value in getattr(self, "__dict__", {}).items():
            if attr.startswith("_") or not attr.endswith("_"):
                continue
            described = FittedAttr.of(value)
            if described is not None:
                fitted[attr] = described
        return fitted

    @property
    def is_fitted(self) -> bool | None:
        """Whether the operator has learned its state; ``None`` if it learns none.

        An operator with a ``fit`` method is fitted once one of its public
        trailing-underscore attributes holds something other than ``None``,
        as scikit-learn's ``check_is_fitted`` reads it, so learned state that
        is not an array (a wrapped estimator) counts too. A container
        without a ``fit`` of its own is fitted when every child that fits
        is, and ``None`` when no child fits.
        """
        if callable(getattr(self, "fit", None)):
            return bool(self.fitted_state()) or any(
                value is not None
                for attr, value in getattr(self, "__dict__", {}).items()
                if not attr.startswith("_") and attr.endswith("_")
            )
        found = [child.is_fitted for child in self.children()]
        known = [status for status in found if status is not None]
        return all(known) if known else None

    def fingerprint(self) -> dict[str, str]:
        """Digests of what `get_config` leaves out. The default is ``{}``.

        `pipeline_hash` folds in the fingerprint of every operator in a
        pipeline, so an operator that holds arrays, a model or a PRNG key
        outside its config overrides this to make the hash see them. Each
        value is a digest string: `array_digest` for an array, `model_digest`
        for a model. A value ``"unhashable:<name>"`` says the operator holds
        something it cannot digest (a bare callable); `pipeline_hash` then
        warns `UnhashableStateWarning`. Fingerprints identify an operator;
        they do not rebuild it, so `loads` never reads them.

        Returns:
            A mapping from field name to digest; ``{}`` when `get_config`
            already records everything the operator computes with.

        Example:
            >>> from pipekit_ops import Identity
            >>> Identity().fingerprint()
            {}
        """
        return {}

    @property
    def state(self) -> dict[str, Any]:
        """Return a JSON-serialisable state record for this operator."""
        record = {
            "module": type(self).__module__,
            "class": type(self).__name__,
            "config": self.get_config(),
        }
        seen = STATE_RECORDS.get()
        if seen is not None:
            seen.append((record, self))
        return record

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Operator:
        """Reconstruct an operator, and any operators nested in it, from `state`.

        Resolves classes among `cls` and all its transitive subclasses,
        so ``Operator.from_state(state)`` resolves any imported subclass;
        nothing is imported. Config values are rebuilt recursively: a
        nested `state` record becomes an operator, an
        ``{"exception": "module.Name"}`` record becomes that (already
        imported) exception class, lists and dicts are rebuilt item by
        item, and JSON primitives pass through. The class's
        `from_config` then builds the operator.

        Raises:
            ValueError: if a state record is malformed.
            TypeError: if a class isn't a loaded `Operator` subclass, or an
                exception record doesn't name a loaded exception class.
            RuntimeError: if any class in the tree is marked
                ``forbid_in_yaml``, or a config holds a value that is not
                JSON (or a nested payload without a ``module``, as
                written before nested round-trips existed).
        """
        module_name, class_name, _ = _check_record(state)
        op_type = resolve_loaded(module_name, class_name)
        if not issubclass(op_type, cls):
            raise TypeError(f"{module_name}.{class_name} is not a {cls.__name__}.")
        return build_operator(state, resolve_loaded)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Build an operator from its decoded `get_config()` record.

        The default calls ``cls(**config)``, which is right for every
        operator whose config keys are its constructor's arguments.
        Operators whose config is not a constructor call (`Graph`,
        whose config is a topology) override this.

        Args:
            config: The config with nested operators already rebuilt.
        """
        return cls(**config)

    def __repr__(self) -> str:
        """``Type(setting=value, …)``, which ``eval`` turns back into the operator.

        By default only the settings that differ from the constructor's
        defaults are shown (``MatchedFilter()``, not every default), and a
        nested operator prints as its own repr; ``pipekit_ops.set_display(
        changed_only=False)`` shows every config value, as before 0.5. An
        explicit ``name=`` comes last.
        """
        return self._repr(named=True)

    def _repr(self, *, named: bool) -> str:
        """The repr, with the explicit ``name=`` only when ``named``.

        A step printed under a dict key leaves its name out: the key names
        it, and two keys for one shared named step then rebuild.
        """
        config = self.get_config()
        if DISPLAY["changed_only"]:
            changed = changed_settings(self, config)
            config = {
                # a nested operator prints as itself, not as its state record
                k: getattr(self, k) if _holds_operator(getattr(self, k, None)) else v
                for k, v in config.items()
                if k in changed
            }
        params = [f"{k}={v!r}" for k, v in config.items()]
        explicit = self.__dict__.get("_explicit_name")
        if explicit is not None and named:
            params.append(f"name={explicit!r}")
        return f"{type(self).__name__}({', '.join(params)})"

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        """IPython's form: nested pipelines across lines, as PyTorch prints them."""
        printer.text(PRINTERS["pretty"](self) if "pretty" in PRINTERS else repr(self))

    def _repr_html_(self) -> str | None:
        """The notebook view: folding steps, parameter tables, fitted state.

        ``None`` (so the notebook prints the text form) after
        ``pipekit_ops.set_display(style="text")``.
        """
        if DISPLAY["style"] != "html" or "html" not in PRINTERS:
            return None
        return PRINTERS["html"](self)

    def card(self) -> str:
        """Every parameter of this operator, and of every operator inside it.

        One line per parameter with its type, value and whether it was set
        or left at its default (and its docstring description), then the
        backends, the docs link and the fitted attributes with their shapes.
        Unlike the repr, nothing is left out.

        Example:
            >>> from pipekit_ops import Identity
            >>> print(Identity(name="skip").card().splitlines()[0])
            skip (Identity)  pipekit_ops
        """
        return PRINTERS["card"](self)

    def __or__(self, other: Operator) -> Sequential:
        """``op1 | op2`` returns ``Sequential([op1, op2])``, flattening on the right.

        ``a | (b | c)`` produces a single three-element `Sequential`; the
        names of its steps are kept.
        """
        # Lazy import — Sequential subclasses Operator.
        from pipekit_ops.core._sequential import Sequential

        if not isinstance(other, Operator):
            return NotImplemented
        return Sequential._joined(self, other)


def _place(
    name: str,
    backends: tuple[str, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], bool]:
    """The inputs on one listed backend, and whether JAX data went to the host.

    The inputs are the positional and keyword arguments, and the items of a
    list or tuple among them (a mosaic's scenes).
    """
    inputs = (*args, *kwargs.values())
    found: set[str] = set()
    for value in inputs:
        items = value if isinstance(value, list | tuple) else (value,)
        for item in items:
            backend = backend_of(item)
            if backend is not None:
                found.add(backend)
    if len(found) < 2 and found <= set(backends):
        return args, kwargs, False
    target = _target(name, backends, found)
    if "jax" in found and any(map(is_traced, inputs)):
        if target == "numpy":
            raise BackendError(
                f"{name} runs on {' and '.join(backends)} only, so it cannot run "
                "inside jax.jit, grad or vmap: the data is traced and has no values."
            )
    elif target == "numpy":
        report_move(name, "JAX data copied to the host")
    else:
        report_move(name, "NumPy data joined jax")
    placed = tuple(to_backend(value, target) for value in args)
    named = {key: to_backend(value, target) for key, value in kwargs.items()}
    return placed, named, target == "numpy"


def _target(
    name: str, backends: tuple[str, ...], found: set[str]
) -> Literal["numpy", "jax"]:
    """Where inputs on the backends ``found`` go, for an operator that lists others."""
    if found <= {"numpy", "jax"}:
        if "jax" in backends:
            return "jax"
        if "numpy" in backends:
            return "numpy"
    if len(found) > 1:
        raise BackendError(f"{name}: inputs on {sorted(found)}; put them on one first.")
    runs = " and ".join(backends)
    raise BackendError(
        f"{name} runs on {runs} only, not {found.pop()}. Convert the input first."
    )


def nested_config(op: Operator) -> dict[str, Any]:
    """Config payload for an operator nested inside another's config.

    The child's full `state` record (``module``, ``class``, ``config``),
    which `Operator.from_state` rebuilds. Every container operator
    (`Sequential`, `Cache`, `Branch`, the parallel maps, …) emits its
    children through this one helper, so the payload can never drift
    between operators.
    """
    return op.state


def exception_config(exc: type[BaseException]) -> dict[str, str]:
    """Config payload for an exception class (`Try.on`, `Retry.on`).

    ``{"exception": "module.QualName"}``, which `Operator.from_state`
    resolves back to the class among already-imported modules.
    """
    return {"exception": f"{exc.__module__}.{exc.__qualname__}"}


Resolver = Callable[[str, str], "type[Operator]"]


def build_operator(state: dict[str, Any], resolve: Resolver) -> Operator:
    """Rebuild an operator tree from a `state` record.

    The engine behind `Operator.from_state` and the sandboxed loader:
    ``resolve(module, class)`` maps each class name in the tree to a
    class (and may refuse, by raising); everything else is shared.

    Args:
        state: A ``{"module", "class", "config"}`` record.
        resolve: Maps a module and class name to an `Operator` subclass.

    Raises:
        ValueError / TypeError / RuntimeError: as `Operator.from_state`.
    """
    module_name, class_name, config = _check_record(state)
    op_type = resolve(module_name, class_name)
    if op_type.forbid_in_yaml:
        # A flagged operator's get_config() is a debug payload: its keys
        # need not match the constructor.
        raise RuntimeError(
            f"from_state cannot reconstruct {op_type.__name__}: it is marked "
            "forbid_in_yaml (its config is a debug payload, not a faithful "
            "round-trip). Rebuild it in code instead."
        )
    decoded: dict[str, Any] = {}
    for key, value in config.items():
        decoded[key] = _decode(value, resolve, f"{op_type.__name__}.{key}")
    return op_type.from_config(decoded)


def _check_record(state: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Validate a state record's shape; return its module, class and config."""
    module_name = state.get("module")
    class_name = state.get("class")
    config = state.get("config", {})
    if not isinstance(module_name, str):
        raise ValueError("Operator state must include a module name")
    if not isinstance(class_name, str):
        raise ValueError("Operator state must include a class name")
    if not isinstance(config, dict):
        raise ValueError("Operator state config must be a dictionary")
    return module_name, class_name, config


def _decode(value: Any, resolve: Resolver, where: str) -> Any:
    """Rebuild one config value: operators, exception classes, containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for i, item in enumerate(value):
            items.append(_decode(item, resolve, f"{where}[{i}]"))
        # keep a tuple a tuple: a state built in memory round-trips exactly
        if isinstance(value, tuple):
            return tuple(items)
        return items
    if isinstance(value, dict):
        keys = set(value)
        if keys == {"module", "class", "config"}:
            return build_operator(value, resolve)
        if keys == {"class", "config"}:
            raise RuntimeError(
                f"from_state cannot reconstruct {where}: it is a nested "
                "operator payload without a `module`, written before nested "
                "round-trips existed. Dump the pipeline again."
            )
        if keys == {"exception"}:
            return _resolve_exception(value["exception"])
        rebuilt: dict[str, Any] = {}
        for key, item in value.items():
            rebuilt[key] = _decode(item, resolve, f"{where}[{key!r}]")
        return rebuilt
    raise RuntimeError(
        f"from_state cannot reconstruct {where}: {type(value).__name__} is "
        "not a JSON value."
    )


def current_module(module_name: str) -> str:
    """Today's name for a module that a saved state names.

    The package was imported as ``pipekit`` until 0.2.0 and as ``pipekit_ops``
    since, so a state saved earlier names ``pipekit.control`` where a later one
    says ``pipekit_ops.control``. A module that a library moved is renamed as
    `record_moves` says, so ``pipekit_ops.control`` is now ``pipekit_ops``.
    Every other module name passes through.
    """
    if module_name == "pipekit" or module_name.startswith("pipekit."):
        module_name = "pipekit_ops" + module_name.removeprefix("pipekit")
    return _MOVED.get(module_name, module_name)


#: a module that states were saved under -> the module they load from now
_MOVED: dict[str, str] = {}


def record_moves(module: str, *former: str) -> None:
    """Let states saved under the modules ``former`` load from ``module``.

    The module of an operator is part of its saved state, so a state saved
    before a library moved its code names a module that no longer exists.
    `Operator.from_state`, `loads_sandboxed` and the exception records of
    `Try` and `Retry` all read the name through `current_module`, so one call
    covers every way a state is loaded.

    Args:
        module: Where the classes are recorded now, as `record_under` set it.
        *former: The modules that states were saved under before.

    Example:
        >>> record_moves("mylib", "mylib.old_ops", "mylib.older_ops")
    """
    for name in former:
        _MOVED[name] = module


def record_under(module: str, *classes: type) -> None:
    """Record ``classes`` under ``module``, wherever their code is.

    A saved state and `pipeline_hash` name an operator by its module, so
    recording it under the module that a library imports it from keeps both
    the same when the code moves between files. ``module`` must hold each
    class by its name, so that pickle finds it there too.

    `typing.get_type_hints` reads a class's string annotations in the namespace
    of ``cls.__module__``, so the class's own annotations are evaluated here,
    in the namespace of the module that defines it, before it is re-homed.
    An annotation that cannot be evaluated yet (a name only imported under
    ``TYPE_CHECKING``) stays a string.

    Args:
        module: The module that a library imports the classes from.
        *classes: The classes, operators and exceptions alike.

    Raises:
        ValueError: if ``module`` is imported and has no class of that name.
    """
    holder = sys.modules.get(module)
    for cls in classes:
        if holder is not None and getattr(holder, cls.__name__, None) is not cls:
            raise ValueError(f"{module} has no {cls.__name__} to record it under.")
        _resolve_own_annotations(cls)
        cls.__module__ = module


def _resolve_own_annotations(cls: type) -> None:
    """Evaluate the string annotations of ``cls`` in its defining module."""
    annotations = cls.__dict__.get("__annotations__")
    source = sys.modules.get(cls.__module__)
    if not annotations or source is None:
        return
    namespace = {**vars(source), **vars(cls)}
    for name, value in list(annotations.items()):
        if isinstance(value, str):
            try:
                annotations[name] = eval(value, namespace)
            except Exception:  # leave a name we cannot see yet
                continue


def _resolve_exception(path: Any) -> type[BaseException]:
    """``"module.QualName"`` ↦ an exception class from an imported module."""
    if not isinstance(path, str) or "." not in path:
        raise ValueError(f"Exception record must be 'module.Name', got {path!r}.")
    module_name, _, qualname = path.rpartition(".")
    # Already-imported modules only: loading a pipeline never imports code.
    target: Any = sys.modules.get(current_module(module_name))
    for part in qualname.split("."):
        target = getattr(target, part, None)
    if not (isinstance(target, type) and issubclass(target, BaseException)):
        raise TypeError(f"{path} is not a loaded exception class.")
    return target


def resolve_loaded(module_name: str, class_name: str) -> type[Operator]:
    """The loaded `Operator` subclass named ``module.class``; nothing is imported.

    A class that moved lists its old modules in ``__former_modules__``, so
    states saved before the move still load; so do states saved under the
    package's pre-0.2.0 name, ``pipekit`` (see `current_module`).

    Raises:
        TypeError: if no loaded `Operator` subclass has that name.
    """
    renamed = current_module(module_name)
    for op_type in (Operator, *_operator_subclasses(Operator)):
        if op_type.__name__ != class_name:
            continue
        # a class that moved keeps loading states saved under its old module
        former = getattr(op_type, "__former_modules__", ())
        if op_type.__module__ in (module_name, renamed) or module_name in former:
            return op_type
    raise TypeError(f"{module_name}.{class_name} is not a loaded Operator")


def callable_name(fn: Any) -> str:
    """Best-effort display name for a user-supplied callable.

    ``__name__`` when present (functions, classes), else ``repr`` (lambdas
    assigned through functools.partial, callable instances, …).
    """
    return getattr(fn, "__name__", repr(fn))


@dataclass(frozen=True)
class FittedAttr:
    """The shape, dtype and size of one fitted attribute (`Operator.fitted_state`).

    Attributes:
        shape: The array's shape, ``()`` for a number; a size is ``None``
            where it is not known.
        dtype: The dtype's name (``"float64"``), or ``None``.
        nbytes: Bytes the values take, or ``None`` when a size or the
            itemsize is unknown.
    """

    shape: tuple[int | None, ...]
    dtype: str | None
    nbytes: int | None

    @property
    def size(self) -> int | None:
        """How many values: the product of the shape, or ``None``."""
        if any(n is None for n in self.shape):
            return None
        return math.prod(n for n in self.shape if n is not None)

    @classmethod
    def of(cls, value: Any) -> FittedAttr | None:
        """``value`` described without reading it, or ``None`` if it is no array.

        Anything with a ``shape`` and a ``dtype`` counts as an array (NumPy,
        JAX, a tracer, dask); a Python number is a 0-d array of the default
        type. Strings, operators and containers are not fitted values.
        """
        if isinstance(value, bool):
            return cls((), "bool", 1)
        if isinstance(value, int):
            return cls((), "int64", 8)
        if isinstance(value, float):
            return cls((), "float64", 8)
        if isinstance(value, complex):
            return cls((), "complex128", 16)
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if not isinstance(shape, tuple) or dtype is None:
            return None
        dims = tuple(n if isinstance(n, int) else None for n in shape)
        itemsize = getattr(dtype, "itemsize", None)
        described = cls(dims, str(dtype), None)
        size = described.size
        if size is not None and isinstance(itemsize, int):
            return cls(dims, str(dtype), size * itemsize)
        return described


def _holds_operator(value: Any) -> bool:
    """Whether ``value`` is an operator, or a list, tuple or dict holding one."""
    if isinstance(value, Operator):
        return True
    if isinstance(value, list | tuple):
        return any(isinstance(item, Operator) for item in value)
    if isinstance(value, dict):
        return any(isinstance(item, Operator) for item in value.values())
    return False


def changed_settings(op: Operator, config: dict[str, Any]) -> set[str]:
    """The keys of ``config`` whose values differ from ``op``'s constructor defaults.

    A key the constructor gives no default for (or that is no constructor
    parameter at all, in a hand-written `get_config`) counts as changed.
    """
    try:
        params = inspect.signature(type(op).__init__).parameters
    except (TypeError, ValueError):
        return set(config)
    changed: set[str] = set()
    for key, value in config.items():
        param = params.get(key)
        empty = inspect.Parameter.empty
        default = empty if param is None else param.default
        if default is empty or not same_value(value, default):
            changed.add(key)
    return changed


def same_value(value: Any, default: Any) -> bool:
    """Whether a config value equals a default; a list and a tuple agree.

    Examples:
        >>> same_value([1, 2], (1, 2)), same_value(0.5, 1.0)
        (True, False)
    """
    if isinstance(value, list | tuple) and isinstance(default, list | tuple):
        return len(value) == len(default) and all(
            same_value(a, b) for a, b in zip(value, default, strict=True)
        )
    if type(value) is not type(default) and not (
        isinstance(value, int | float) and isinstance(default, int | float)
    ):
        return False
    try:
        return bool(value == default)
    except Exception:  # an array compares elementwise
        return value is default


def snake_case(name: str) -> str:
    """``"MatchedFilter"`` → ``"matched_filter"``; acronyms stay one word.

    Examples:
        >>> snake_case("MatchedFilter"), snake_case("NDVI"), snake_case("HTTPGet")
        ('matched_filter', 'ndvi', 'http_get')
    """
    return _CAMEL.sub("_", name).lower()


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def unique_names(
    held: Iterable[tuple[str | None, Operator]], *, strict: bool = False
) -> dict[str, Operator]:
    """Names for operators held by one parent, each with its key (or ``None``).

    A child's name is its own ``name=``, else its key, else the snake_case
    of its class. A name already taken gets a suffix (``rescale``,
    ``rescale_1``): one that nobody gave, the same operator held twice, and,
    unless ``strict``, two operators given one name (as a JAX pytree leaves
    a shared step it rebuilt as two copies).

    Args:
        held: ``(key or None, child)`` for each place a child is held.
        strict: Raise when two different children were given one name, as
            `Sequential` and `Graph` do when they are built.

    Raises:
        ValueError: ``strict``, and two different children were given the
            same name.
    """
    given: list[tuple[str | None, Operator]] = []
    owner: dict[str, int] = {}
    for key, child in held:
        fixed = child.__dict__.get("_explicit_name") or key
        clash = fixed is not None and owner.setdefault(fixed, id(child)) != id(child)
        if clash and strict:
            raise ValueError(
                f"Two operators are named {fixed!r}; names must be unique "
                "among siblings."
            )
        given.append((fixed, child))
    taken: set[str] = set()
    named: dict[str, Operator] = {}
    for fixed, child in given:
        base = fixed or child.name
        if fixed is not None and fixed not in taken:
            key = fixed
        else:
            key, n = base, 0
            while key in taken or (key != fixed and key in owner):
                n += 1
                key = f"{base}_{n}"
        taken.add(key)
        named[key] = child
    return named


def _set_name(op: Operator, name: Any) -> None:
    """Give ``op`` an explicit display name, checked."""
    if not isinstance(name, str) or not name:
        raise TypeError(
            f"{type(op).__name__}: name must be a non-empty string, got {name!r}."
        )
    op.__dict__["_display_name"] = name
    op.__dict__["_explicit_name"] = name


def require_operator(value: Any, owner: str, field: str) -> None:
    """Raise a standardized ``TypeError`` unless ``value`` is an `Operator`.

    Args:
        value: The candidate object.
        owner: The validating class's name (for the message).
        field: The parameter/attribute name (may include an index, e.g.
            ``"sources[2]"``).
    """
    if not isinstance(value, Operator):
        raise TypeError(
            f"{owner}.{field} must be an Operator, got {type(value).__name__}."
        )


def _operator_subclasses(cls: type[Operator]) -> tuple[type[Operator], ...]:
    """All transitive subclasses of ``cls``, in definition order."""
    subclasses: list[type[Operator]] = []
    for subclass in cls.__subclasses__():
        subclasses.append(subclass)
        subclasses.extend(_operator_subclasses(subclass))
    return tuple(subclasses)

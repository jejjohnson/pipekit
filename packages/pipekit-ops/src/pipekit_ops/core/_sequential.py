"""Sequential — eager linear composition of operators.

`Sequential` is the workhorse pipekit pipeline: a list of operators
applied left-to-right, each consuming the previous one's output.

    pipe = Sequential([Scale(0.5), Scale(2.0)])
    result = pipe(10.0)

Equivalent and idiomatic via the ``|`` operator on `Operator`::

    pipe = Scale(0.5) | Scale(2.0)

`Sequential` is itself an `Operator`, so it composes recursively. The
right-fold `__or__` keeps nested `Sequential`s flat.

Construction-time invariants:

1. **No terminal operators in non-terminal position.** Subclasses
   marked ``_terminal = True`` (write-to-disk, viz, etc.) can only
   appear as the last step. Catching this at construction gives a
   clear error rather than a confusing runtime failure.
2. **All steps are `Operator` instances.** Same logic — clearer error
   than an ``AttributeError`` deep in the chain.

See master plan Report 2, Group A.2.
"""

from __future__ import annotations

from typing import Any

from pipekit_ops.carriers._adapters import signature_of
from pipekit_ops.core._operator import (
    _MISSING,
    Carrier,
    Operator,
    nested_config,
    require_operator,
    unique_names,
)


class Sequential(Operator):
    """Apply a list of operators in order, threading the output of each into the next.

    Args:
        operators: A list of `Operator` instances. The empty list is
            allowed but degenerate: ``Sequential([])(x)`` returns ``x``
            unchanged, while ``Sequential([])()`` raises `TypeError`
            (the empty pipeline has no first operator to consult, and
            the carrier has to come from somewhere).

    Raises:
        TypeError: if any element is not an `Operator`, or if any
            non-final element is marked ``_terminal``.

    Example:
        Basic::

            pipe = Sequential([Scale(0.5), Scale(2.0)])
            assert pipe(10.0) == 10.0

        Slice into a sub-pipeline::

            head = pipe[:1]   # Sequential([Scale(0.5)])

        Index a single step::

            first = pipe[0]   # Scale(0.5)
    """

    __config_mixin_auto__ = False  # custom get_config — nested-operator list

    def __init__(self, operators: list[Operator] | dict[str, Operator]) -> None:
        keys: list[str | None]
        if isinstance(operators, dict):
            keys = list(operators)
            for key in keys:
                if not isinstance(key, str) or not key:
                    raise TypeError(
                        f"Sequential step names must be non-empty strings, got {key!r}."
                    )
            steps = list(operators.values())
        else:
            steps = list(operators)
            keys = [None] * len(steps)
        self._check_steps(steps)
        self.operators = steps
        self._keys = keys
        # two steps given one name raise here, when the pipeline is built
        unique_names(zip(keys, steps, strict=True), strict=True)

    @staticmethod
    def _check_steps(steps: list[Operator]) -> None:
        """Refuse a non-operator, or a terminal operator before the end."""
        for i, op in enumerate(steps):
            require_operator(op, "Sequential", f"operators[{i}]")
        for i, op in enumerate(steps[:-1]):
            if op._terminal:
                raise TypeError(
                    f"Sequential[{i}] is a terminal operator "
                    f"({type(op).__name__}) — terminal operators are only "
                    "valid as the last step of a Sequential."
                )

    @classmethod
    def _joined(cls, *parts: Operator) -> Sequential:
        """One flat `Sequential` of ``parts``, keeping the names of its steps.

        A `Sequential` among the parts contributes its steps and their keys.
        """
        steps: list[Operator] = []
        keys: list[str | None] = []
        for part in parts:
            if isinstance(part, Sequential):
                steps.extend(part.operators)
                keys.extend(part.step_keys())
            else:
                steps.append(part)
                keys.append(None)
        return cls._with_keys(steps, keys)

    @classmethod
    def _with_keys(cls, steps: list[Operator], keys: list[str | None]) -> Sequential:
        """A `Sequential` of ``steps``, each held under its key (or none).

        Names are not checked again: a slice or a join of valid pipelines
        is derived, not built, as for a pipeline a JAX pytree rebuilt with
        one shared step as two copies (repeats get suffixes, as in
        `named_children`).
        """
        cls._check_steps(steps)
        joined = cls([])
        joined.operators = list(steps)
        joined._keys = list(keys)
        return joined

    def children(self) -> tuple[Operator, ...]:
        """The steps, in order."""
        return tuple(self.operators)

    def step_keys(self) -> list[str | None]:
        """The dict key each step is held under, or ``None``, one per step.

        A `Sequential` rebuilt without its constructor (by a JAX pytree, or
        unpickled from before steps had keys) has none.
        """
        keys = self.__dict__.get("_keys")
        if keys is None or len(keys) != len(self.operators):
            return [None] * len(self.operators)
        return list(keys)

    def named_children(self) -> dict[str, Operator]:
        """The steps keyed by name: ``name=``, else the dict key, else the class.

        Every step is listed, so an operator placed at two steps appears
        twice, the second time with a suffix.
        """
        return unique_names(zip(self.step_keys(), self.operators, strict=True))

    @property
    def _is_stateful(self) -> bool:  # type: ignore[override]
        """True if any contained operator is a `StatefulOperator`.

        Overrides the ``_is_stateful: ClassVar[bool] = False`` default
        on `Operator` with a per-instance property — the answer depends
        on what the user composed.
        """
        return any(getattr(op, "_is_stateful", False) for op in self.operators)

    @property
    def is_stateful(self) -> bool:
        """True if any contained operator is a `StatefulOperator`.

        Such a pipeline is called as ``pipe(carrier, state)`` and returns
        ``(carrier, state)``, so it can step a pipekit-cycle cycle.
        """
        return self._is_stateful

    def _apply(self, carrier: Carrier = _MISSING, state: Any = _MISSING) -> Any:
        """Run the pipeline, dispatching between stateless and stateful modes.

        Stateless (the common case): thread ``carrier`` through each
        operator left to right. Stateful — chosen when a ``state`` kwarg
        is supplied or any step is a `StatefulOperator` — delegates to
        `_apply_stateful`, which threads ``(carrier, state)`` pairs. The
        `_MISSING` sentinel distinguishes "argument omitted" from an
        explicit ``None`` so ``pipe(None)`` still means "carrier is None".

        Raises:
            TypeError: Calling an empty pipeline with no input, or
                supplying ``state`` without a carrier.
        """
        if carrier is _MISSING and not self.operators:
            raise TypeError(
                "Sequential([]) cannot be called without an input: "
                "empty pipeline has no operations to perform."
            )
        # Stateful path: any stateful op present *or* state explicitly supplied.
        if state is not _MISSING or self._is_stateful:
            if state is _MISSING:
                raise TypeError(
                    "Sequential contains StatefulOperator(s) but was called "
                    "without a `state` argument. Supply the initial CarryState."
                )
            if carrier is _MISSING:
                raise TypeError(
                    "Sequential was called with `state` but no carrier. "
                    "Stateful pipelines need both: pipe(carrier, state)."
                )
            return self._apply_stateful(carrier, state)
        # Stateless path — original behaviour.
        if carrier is _MISSING:
            out = self.operators[0]()
            remaining = self.operators[1:]
        else:
            out = carrier
            remaining = self.operators
        for op in remaining:
            out = op(out)
        return out

    def _apply_stateful(self, carrier: Carrier, state: Any) -> tuple[Any, Any]:
        """Thread state through stateful ops; pass through stateless ones unchanged.

        Returns ``(carrier, state)`` so the caller can checkpoint or
        feed the state back into the next call.
        """
        out = carrier
        for op in self.operators:
            if getattr(op, "_is_stateful", False):
                out, state = op(out, state)
            else:
                out = op(out)
        return out, state

    def compute_output_signature(self, input_signature: Any) -> Any:
        """Thread the signature through every operator in order.

        A registered carrier is read as its `Signature` first.
        """
        sig = signature_of(input_signature)
        for op in self.operators:
            sig = op.compute_output_signature(sig)
            if sig is None:
                return None
        return sig

    def get_config(self) -> dict[str, Any]:
        return {"operators": [nested_config(op) for op in self.operators]}

    def __or__(self, other: Operator) -> Sequential:
        """Append on the right; flatten nested `Sequential`s."""
        if not isinstance(other, Operator):
            return NotImplemented
        return Sequential._joined(self, other)

    def __repr__(self) -> str:
        if not self.operators:
            return "Sequential([])"
        inner = ", ".join(repr(op) for op in self.operators)
        return f"Sequential([{inner}])"

    def __len__(self) -> int:
        return len(self.operators)

    def __getitem__(self, key: int | slice | str) -> Operator | Sequential:
        """Index, slice or look a step up by name.

        ``pipe[0]`` returns the first operator, ``pipe[1:3]`` a new
        `Sequential` of the slice (names kept), and ``pipe["regrid"]`` the
        step named ``regrid`` (see `named_children`). Look-ups nest:
        ``pipe["preprocess"]["regrid"]``.

        Raises:
            KeyError: No step has that name.
        """
        if isinstance(key, str):
            named = self.named_children()
            if key not in named:
                raise KeyError(
                    f"Sequential has no step named {key!r}; it has {list(named)}."
                )
            return named[key]
        if isinstance(key, slice):
            return Sequential._with_keys(self.operators[key], self.step_keys()[key])
        return self.operators[key]

    def describe(self, indent: int = 0) -> str:
        """Return an indented-tree pretty-print of the pipeline.

        Recurses into nested `Sequential` / `Graph` operators. Useful
        for notebook exploration; not parsed.
        """
        pad = "  " * indent
        if not self.operators:
            return f"{pad}Sequential([])"
        lines: list[str] = [f"{pad}Sequential(["]
        for op in self.operators:
            if isinstance(op, Sequential):
                lines.append(op.describe(indent=indent + 1) + ",")
            else:
                lines.append(f"{pad}  {op!r},")
        lines.append(f"{pad}])")
        return "\n".join(lines)

    def summary(self, input_signature: Any = None) -> str:
        """Render a Keras-style summary table.

        Threads ``input_signature`` through `compute_output_signature`;
        a registered carrier is read as its `Signature` first. If any
        operator returns ``None`` (does not track shape), the summary
        still lists the operator but shows ``?`` for its output
        signature. With ``input_signature=None``, only operator names
        and types are shown.

        The return type is ``str`` rather than printing directly so the
        caller decides where it goes (notebook, log, file).
        """
        rows: list[tuple[str, str, str]] = []
        sig = signature_of(input_signature)
        for i, op in enumerate(self.operators):
            sig_in = "?" if sig is None else repr(sig)
            sig = op.compute_output_signature(sig)
            sig_out = "?" if sig is None else repr(sig)
            rows.append((f"[{i}] {type(op).__name__}", sig_in, sig_out))

        # Column widths
        w_name = max((len(r[0]) for r in rows), default=4)
        w_in = max((len(r[1]) for r in rows), default=8)
        w_out = max((len(r[2]) for r in rows), default=8)

        header = (
            f"{'Operator'.ljust(w_name)}  "
            f"{'Input sig'.ljust(w_in)}  "
            f"{'Output sig'.ljust(w_out)}"
        )
        rule = "-" * len(header)
        body = [
            f"{name.ljust(w_name)}  {sin.ljust(w_in)}  {sout.ljust(w_out)}"
            for name, sin, sout in rows
        ]
        return "\n".join([header, rule, *body])

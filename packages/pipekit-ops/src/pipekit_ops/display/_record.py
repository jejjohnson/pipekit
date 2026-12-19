"""`inspect`: one JSON-able record of an operator tree, for every printer.

The text summary, the repr, the notebook view, the diagram and the geoapps
Lab all read the same `OpInfo` tree, so they can never disagree. The walk
carries a signature through the tree without running any data: a
`Sequential` threads it step to step, a `Graph` node by node, and any other
container hands its input to each child.
"""

from __future__ import annotations

import inspect as _inspect
import re
import warnings
from dataclasses import dataclass, field, replace
from typing import Any

from pipekit_ops.carriers import Signature, signature_of
from pipekit_ops.core import FittedAttr, Graph, Operator, Sequential
from pipekit_ops.core._operator import same_value, unique_names
from pipekit_ops.saving import pipeline_hash


__all__ = ["OpInfo", "ParamInfo", "inspect"]


@dataclass
class ParamInfo:
    """One constructor parameter of an operator.

    Attributes:
        name: The parameter's name.
        value: Its value, as `get_config` records it.
        default: The constructor's default, or ``None`` when it has none
            (see ``required``).
        changed: True when the value differs from the default, or the
            parameter has no default: what a changed-only repr shows.
        required: True when the constructor gives no default.
        description: The parameter's line in the docstring's ``Args``
            section, or ``None``.
        annotation: The constructor's annotation for it, as written
            (``"float | None"``), or ``None``.
    """

    name: str
    value: Any
    default: Any = None
    changed: bool = False
    required: bool = False
    description: str | None = None
    annotation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """A JSON-able dict; a value JSON cannot hold becomes its repr."""
        return {
            "name": self.name,
            "value": _jsonable(self.value),
            "default": _jsonable(self.default),
            "changed": self.changed,
            "required": self.required,
            "description": self.description,
            "annotation": self.annotation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParamInfo:
        """Rebuild from `to_dict`."""
        return cls(**data)


@dataclass
class OpInfo:
    """What one operator is, where it sits, and what flows through it.

    Attributes:
        path: Dotted names from the root (``"preprocess.regrid"``); ``""``
            for the root itself.
        name: The display name (`Operator.name`, or the name its parent
            gives it).
        type: The class name.
        module: The module the class is recorded under.
        params: Its constructor parameters (nested operators left out:
            they are ``children``).
        in_sig: The signature that reaches it, or ``None`` if unknown.
        out_sig: The signature it gives, or ``None`` if unknown.
        fitted: `Operator.fitted_state`.
        is_fitted: `Operator.is_fitted`.
        backends: The backends it declares, or ``None``.
        hash: `pipeline_hash` of the operator and everything in it.
        doc_url: The class's ``__doc_url__``, or ``None``.
        parents: In a `Graph`, the names of the inputs and nodes it reads.
        children: The operators inside it, in the order they run; a
            `Graph` lists its inputs first, as ``type="Input"``.
        outputs: In a `Graph`, each output's name and the node it reads.
        kind: ``"sequential"`` or ``"graph"`` for a `Sequential` or a
            `Graph` (or a subclass of one), else ``None``; how its
            children are wired, whatever ``type`` says.
    """

    path: str
    name: str
    type: str
    module: str
    params: list[ParamInfo] = field(default_factory=list)
    in_sig: Any = None
    out_sig: Any = None
    fitted: dict[str, FittedAttr] = field(default_factory=dict)
    is_fitted: bool | None = None
    backends: tuple[str, ...] | None = None
    hash: str | None = None
    doc_url: str | None = None
    parents: list[str] = field(default_factory=list)
    children: list[OpInfo] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    kind: str | None = None

    def walk(self) -> list[OpInfo]:
        """This record and every record under it, depth first."""
        found: list[OpInfo] = [self]
        for child in self.children:
            found.extend(child.walk())
        return found

    def to_dict(self) -> dict[str, Any]:
        """A JSON-able dict, the schema the geoapps Lab reads."""
        return {
            "path": self.path,
            "name": self.name,
            "type": self.type,
            "module": self.module,
            "params": [param.to_dict() for param in self.params],
            "in_sig": signature_to_dict(self.in_sig),
            "out_sig": signature_to_dict(self.out_sig),
            "fitted": {
                key: {"shape": list(a.shape), "dtype": a.dtype, "nbytes": a.nbytes}
                for key, a in self.fitted.items()
            },
            "is_fitted": self.is_fitted,
            "backends": None if self.backends is None else list(self.backends),
            "hash": self.hash,
            "doc_url": self.doc_url,
            "parents": list(self.parents),
            "children": [child.to_dict() for child in self.children],
            "outputs": dict(self.outputs),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpInfo:
        """Rebuild from `to_dict` (or its JSON)."""
        backends = data.get("backends")
        return cls(
            path=data["path"],
            name=data["name"],
            type=data["type"],
            module=data["module"],
            params=[ParamInfo.from_dict(p) for p in data.get("params", [])],
            in_sig=signature_from_dict(data.get("in_sig")),
            out_sig=signature_from_dict(data.get("out_sig")),
            fitted={
                key: FittedAttr(tuple(a["shape"]), a["dtype"], a["nbytes"])
                for key, a in data.get("fitted", {}).items()
            },
            is_fitted=data.get("is_fitted"),
            backends=None if backends is None else tuple(backends),
            hash=data.get("hash"),
            doc_url=data.get("doc_url"),
            parents=list(data.get("parents", [])),
            children=[cls.from_dict(c) for c in data.get("children", [])],
            outputs=dict(data.get("outputs", {})),
            kind=data.get("kind"),
        )


def inspect(op: Operator, input_signature: Any = None) -> OpInfo:
    """The `OpInfo` record of ``op`` and everything inside it.

    Args:
        op: Any operator: a leaf, a `Sequential`, a `Graph` or a container
            such as `Cache` or `Try`.
        input_signature: What flows in: a `Signature`, a registered
            carrier (read with `signature_of`), ``None`` for unknown, or
            for a `Graph` ``{input name: signature}``.

    Returns:
        The root record; ``record.walk()`` lists every operator.

    Example:
        >>> from pipekit_ops import Identity, Sequential, Signature, inspect
        >>> sig = Signature(dims=(("y", 4), ("x", 4)), dtype="float32")
        >>> info = inspect(Sequential({"a": Identity(), "b": Identity()}), sig)
        >>> ", ".join(child.path for child in info.children)
        'a, b'
        >>> info.children[1].out_sig.format()
        '(y=4, x=4) float32'
    """
    if isinstance(op, Graph):
        sig: Any = input_signature
    else:
        sig = signature_of(input_signature)
    return _record(op, op.name, "", sig)


def _record(op: Operator, name: str, path: str, in_sig: Any) -> OpInfo:
    """The record of ``op``, held under ``name`` at ``path``."""
    info = OpInfo(
        path=path,
        name=name,
        type=type(op).__name__,
        module=type(op).__module__,
        params=_params(op),
        fitted=op.fitted_state(),
        is_fitted=op.is_fitted,
        backends=op.backends,
        hash=_hash(op),
        doc_url=getattr(type(op), "__doc_url__", None),
    )
    if isinstance(op, Graph):
        info.kind = "graph"
        _graph(op, info, in_sig)
        return info
    info.in_sig = in_sig
    if isinstance(op, Sequential):
        info.kind = "sequential"
        sig = in_sig
        for key, child in op.named_children().items():
            child_info = _record(child, key, _join(path, key), sig)
            info.children.append(child_info)
            # a Graph returns a dict of its outputs, not a carrier
            sig = None if isinstance(child, Graph) else child_info.out_sig
        info.out_sig = sig
        return info
    for key, child in op.named_children().items():
        info.children.append(_wrapped(op, child, key, _join(path, key), in_sig))
    info.out_sig = _output(op, in_sig)
    return info


def _wrapped(
    owner: Operator, child: Operator, key: str, path: str, in_sig: Any
) -> OpInfo:
    """The record of a child of a container other than `Sequential` or `Graph`.

    Such a container may hand its child something other than its own input
    (`ApplyAlong` passes a slice, `Map` an item), so the child is read with
    what ``owner.child_signature`` says it sees. A child that rejects that
    signature raises, as a step of a `Sequential` does.
    """
    return _record(child, key, path, owner.child_signature(key, in_sig))


def _graph(graph: Graph, info: OpInfo, given: Any) -> None:
    """Fill ``info`` with a graph's inputs, nodes and outputs.

    Signatures flow node by node as in `Graph.output_signatures`, but from
    each node's own record, so a step's carrier and grid reach the next.
    """
    signatures = graph._node_signatures(given)  # validates the input names
    labels: dict[int, str] = {}
    flowing: dict[int, Any] = {}
    for name, node in graph.inputs.items():
        labels[id(node)] = name
        flowing[id(node)] = signatures[id(node)]
        info.children.append(
            OpInfo(
                path=_join(info.path, name),
                name=name,
                type="Input",
                module=type(node).__module__,
                in_sig=signatures[id(node)],
                out_sig=signatures[id(node)],
            )
        )
    ops = [node.operator for node in graph._order if node.operator is not None]
    named = _reserve(list(unique_names((None, op) for op in ops)), set(graph.inputs))
    for key, node in zip(named, graph._order, strict=True):
        assert node.operator is not None  # guaranteed by Graph's sort
        parents = [flowing[id(p)] for p in node.parents]
        # several inputs give a signature only when they agree (an elementwise
        # join), as in `Graph.output_signatures`; a source has none
        agree = all(p == parents[0] for p in parents)
        op = node.operator
        if isinstance(op, Graph):
            # a nested graph takes its parents by its own input names; the
            # ones not known here stay unknown inside it
            bound = {
                name: sig
                for name, sig in zip(op.inputs, parents, strict=False)
                if sig is not None
            }
            child = _record(op, key, _join(info.path, key), bound or None)
        else:
            joined = parents[0] if parents and agree else None
            child = _record(op, key, _join(info.path, key), joined)
            if not agree:
                child.out_sig = None
        child.parents = [labels[id(p)] for p in node.parents]
        labels[id(node)] = key
        # a nested Graph hands on a dict of its outputs, not a carrier
        flowing[id(node)] = None if isinstance(op, Graph) else child.out_sig
        info.children.append(child)
    info.outputs = {name: labels[id(node)] for name, node in graph.outputs.items()}
    if len(graph.inputs) == 1:
        info.in_sig = flowing[id(next(iter(graph.inputs.values())))]
    if len(graph.outputs) == 1:
        info.out_sig = flowing[id(next(iter(graph.outputs.values())))]


def _reserve(names: list[str], taken: set[str]) -> list[str]:
    """``names`` with a suffix on any that an input name already holds."""
    used = taken | set(names)
    out = []
    for name in names:
        if name in taken:
            base, n = name, 1
            while f"{base}_{n}" in used:
                n += 1
            name = f"{base}_{n}"
            used.add(name)
        out.append(name)
    return out


def _output(op: Operator, in_sig: Any) -> Any:
    """``op``'s output signature, with the display fields carried forward."""
    # an error here is a finding (an `AssertSignature` that does not fit),
    # so it reaches the caller as it does from `compute_output_signature`
    return _carry(in_sig, op.compute_output_signature(in_sig))


def _carry(in_sig: Any, out: Any) -> Any:
    """``out`` with the input's carrier and extras where it has none.

    Operators that predate the display fields build a plain `Signature`; a
    step that keeps the carrier keeps its kind and grid. An operator that
    changes them says so in its own output signature. Labels are not
    carried: an operator that dropped them (a reversed selection) meant to.
    """
    if not (isinstance(in_sig, Signature) and isinstance(out, Signature)):
        return out
    return replace(
        out,
        carrier=out.carrier or in_sig.carrier,
        extras=out.extras or dict(in_sig.extras),
    )


def _params(op: Operator) -> list[ParamInfo]:
    """The constructor parameters of ``op``, nested operators left out."""
    if isinstance(op, Graph | Sequential):
        return []
    try:
        config = op.get_config()
    except Exception:
        return []
    try:
        signature = _inspect.signature(type(op).__init__)
    except (TypeError, ValueError):
        signature = None
    described = _arg_descriptions(type(op))
    params: list[ParamInfo] = []
    for key, value in config.items():
        if _holds_operator(value) or _holds_operator(getattr(op, key, None)):
            continue
        param = signature.parameters.get(key) if signature is not None else None
        has_default = param is not None and param.default is not param.empty
        default = param.default if has_default and param is not None else None
        params.append(
            ParamInfo(
                name=key,
                value=value,
                default=default,
                changed=not has_default or not same_value(value, default),
                required=not has_default,
                description=described.get(key),
                annotation=_annotation(param),
            )
        )
    return params


def _annotation(param: _inspect.Parameter | None) -> str | None:
    """A parameter's annotation as written, or ``None``."""
    if param is None or param.annotation is param.empty:
        return None
    if isinstance(param.annotation, str):
        return param.annotation
    return getattr(param.annotation, "__name__", None) or repr(param.annotation)


def _holds_operator(value: Any) -> bool:
    """Whether ``value`` is, or holds, an operator or an operator's state."""
    if isinstance(value, Operator):
        return True
    if isinstance(value, dict):
        if {"module", "class", "config"} <= set(value):
            return True
        return any(_holds_operator(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_holds_operator(v) for v in value)
    return False


_ARG = re.compile(r"^(\s*)(\*{0,2}\w+)(?:\s*\([^)]*\))?:\s*(.*)$")


def _arg_descriptions(cls: type) -> dict[str, str]:
    """``{parameter: first sentence}`` from the Google-style ``Args`` section.

    The class docstring is read first, then ``__init__``'s.
    """
    found: dict[str, str] = {}
    for doc in (cls.__doc__, getattr(cls.__init__, "__doc__", None)):
        if not doc:
            continue
        lines = _inspect.cleandoc(doc).splitlines()
        inside, indent, current = False, None, None
        for line in lines:
            if line.strip() in ("Args:", "Arguments:", "Parameters:"):
                inside, indent, current = True, None, None
                continue
            if not inside:
                continue
            if not line.strip():
                current = None
                continue
            depth = len(line) - len(line.lstrip())
            if depth == 0:
                inside = False
                continue
            match = _ARG.match(line)
            if match and (indent is None or len(match.group(1)) == indent):
                indent = len(match.group(1))
                current = match.group(2).lstrip("*")
                found.setdefault(current, match.group(3).strip())
            elif current is not None and current in found:
                found[current] = f"{found[current]} {line.strip()}".strip()
    return {key: _first_sentence(text) for key, text in found.items()}


def _first_sentence(text: str) -> str:
    """The text up to its first full stop followed by a space, or all of it."""
    head, dot, _ = text.partition(". ")
    return f"{head}." if dot else text


def _hash(op: Operator) -> str | None:
    """`pipeline_hash` of ``op``, or ``None`` when its state cannot be hashed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pipeline_hash(op)
        except Exception:
            return None


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _jsonable(value: Any) -> Any:
    """``value`` if JSON can hold it, else its repr; containers item by item."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _jsonable(v) for k, v in value.items()}
    return repr(value)


def signature_to_dict(sig: Any) -> Any:
    """A `Signature` as a JSON-able dict; ``None`` stays ``None``.

    Anything else a domain library threads as a signature becomes its repr.
    """
    if sig is None:
        return None
    if not isinstance(sig, Signature):
        return {"repr": repr(sig)}
    return {
        "dims": [[name, size] for name, size in sig.dims],
        "dtype": sig.dtype,
        "carrier": sig.carrier,
        "extras": _jsonable(sig.extras),
        "labels": {dim: _jsonable(values) for dim, values in sig.labels.items()},
    }


def signature_from_dict(data: Any) -> Any:
    """Rebuild a `Signature` from `signature_to_dict`."""
    if data is None:
        return None
    if "dims" not in data:
        return data.get("repr")
    return Signature(
        dims=tuple((name, size) for name, size in data["dims"]),
        dtype=data.get("dtype"),
        carrier=data.get("carrier"),
        extras=dict(data.get("extras") or {}),
        labels={dim: tuple(v) for dim, v in (data.get("labels") or {}).items()},
    )

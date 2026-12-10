"""Stable hashing primitives shared across the workspace.

One canonical implementation of the content-hash building blocks that
`pipekit_ops.Cache`, `pipekit_train.TrainingDataset.content_hash`, and the
content-addressed registries in `pipekit_experiment` all rely on.
Before this module each of those sites carried its own copy of the
same ``json.dumps(sort_keys=True, default=repr)`` + sha256 dance;
keeping the primitives here means a framing change can never silently
diverge between the cache key, the dataset hash, and the registry hash.

The helpers are deliberately tiny and dependency-free:

- `stable_json` — deterministic JSON encoding (sorted keys, ``repr``
  fallback for non-JSON values).
- `stable_repr` — ``repr`` with a safe fallback for objects whose
  ``repr`` raises.
- `sha256_hex` — hex digest over a sequence of chunks; callers control
  the framing (separators, optional parts) so existing digests stay
  byte-for-byte stable.
- `pipeline_hash` — the content hash of a whole pipeline (and optional
  weights): the one the pipekit-experiment registries store under, and
  the key for anything that must recognise "the same pipeline again"
  (an orchestrator task, a cache, an artifact).
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pipekit_ops.core._operator import Operator


__all__ = ["pipeline_hash", "sha256_hex", "stable_json", "stable_repr"]


def stable_json(obj: Any) -> str:
    """JSON-encode ``obj`` deterministically for hashing.

    Keys are sorted so dict ordering never changes the digest; values
    that are not JSON-serialisable fall back to ``repr``. The result is
    stable across processes for JSON-native payloads (the common case:
    ``Operator.get_config()`` dicts).

    Args:
        obj: Any value. Non-JSON values are encoded via ``repr``.

    Returns:
        The canonical JSON string.
    """
    return json.dumps(obj, sort_keys=True, default=repr)


def stable_repr(value: Any) -> str:
    """Return a stable string representation of ``value`` for hashing.

    Tries ``repr`` first; falls back to a type-name placeholder for
    objects whose ``repr`` raises. The result need not be reversible —
    only deterministic per-process for equal inputs.

    Args:
        value: Any value.

    Returns:
        ``repr(value)``, or ``"<unrepr TypeName>"`` if ``repr`` raises.
    """
    try:
        return repr(value)
    except Exception:
        return f"<unrepr {type(value).__name__}>"


def sha256_hex(*chunks: bytes | str) -> str:
    """Hex sha256 digest of the concatenated ``chunks``.

    String chunks are UTF-8 encoded; bytes chunks are hashed as-is.
    Callers own the framing — pass explicit separator chunks (e.g.
    ``b"\\x00"``) between variable-length parts to avoid ambiguity.

    Args:
        *chunks: The parts to fold into the digest, in order.

    Returns:
        The 64-character lowercase hex digest.
    """
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)
    return h.hexdigest()


def pipeline_hash(op: Operator, weights: bytes | None = None) -> str:
    """Content hash of a pipeline's whole configuration, and optional weights.

    ``sha256(stable_json(op.state) ‖ 0x00 ‖ weights)`` when no operator in
    the pipeline has a fingerprint, and
    ``sha256(stable_json(op.state) ‖ 0x00 ‖ stable_json(prints) ‖ 0x00 ‖
    weights)`` when some do, where ``prints`` is `fingerprints` of ``op``:
    each operator's path (``"/"``, ``"/0"``, ``"/0/1"``, …, along
    `Operator.children`) mapped to its non-empty `Operator.fingerprint`.
    ``op.state`` records every nested operator and, for a `Graph`, every
    node and its wiring; the fingerprints add what configs leave out
    (arrays, models, PRNG keys). Two pipelines get the same hash exactly
    when they are configured the same and hold the same such state. An
    operator without a fingerprint hashes as it did before fingerprints
    existed. It is the hash the pipekit-experiment registries store under,
    so ``registry.store(op)`` returns ``pipeline_hash(op)``.

    Operators that hold closures (``forbid_in_yaml``) are hashed by
    their debug config, which names the callable but not its code: two
    different lambdas can share a hash. A fingerprint value
    ``"unhashable:<name>"`` says the same of state an operator holds, and
    warns `UnhashableStateWarning` once per operator class.

    Args:
        op: The operator (or pipeline) to hash.
        weights: Optional weight bytes; ``None`` and ``b""`` hash alike.

    Returns:
        The 64-character lowercase hex digest.

    Raises:
        TypeError: An operator's fingerprint is not a mapping of strings
            to strings.

    Examples:
        >>> from pipekit_ops import Const
        >>> pipeline_hash(Const(1)) == pipeline_hash(Const(1))
        True
        >>> pipeline_hash(Const(1)) == pipeline_hash(Const(2))
        False
    """
    # _fingerprint imports this module's primitives, so import it here.
    from pipekit_ops.saving._fingerprint import fingerprints

    state = stable_json(op.state)
    prints = fingerprints(op)
    if not prints:
        # the framing every hash stored before fingerprints existed used
        return sha256_hex(state, b"\x00", weights or b"")
    return sha256_hex(state, b"\x00", stable_json(prints), b"\x00", weights or b"")

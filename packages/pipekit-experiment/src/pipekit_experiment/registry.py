"""Content-addressed model registries.

A trained model is identified by ``hash(operator_config, weights)``;
loading by hash is the canonical path. Names (``"methane_emulator_v3"``)
are *tags* that resolve to hashes.

- `LocalModelRegistry` — local-filesystem backend. Useful for dev,
  CI, and as the reference implementation.
- `S3ModelRegistry` — fsspec-backed (works for s3, gcs, az, file …).
  Behind the ``[s3]`` extra; raises a clean ``ImportError`` if
  ``fsspec`` isn't installed.
- `FileTagStore` — the default `TagStore` of both: the ``_tags/<name>``
  files below. Pass another store as ``tags=`` to keep tag names where
  promotion is decided (a database); the bytes stay in the registry.

Layout under ``root/`` (or ``s3://bucket/prefix/``):

    <hash>/operator.json   # pipekit operator state (round-trip via Operator.from_state)
    <hash>/weights.bin     # optional raw weight bytes
    <hash>/metadata.json   # tags, training run id, …
    <hash>/fingerprints.json  # only for operators with a fingerprint
    _tags/<name>           # one-line file holding the target hash (FileTagStore)

The ``weights.bin`` blob is opaque to the registry — domain
operators round-trip their own weights via a separate channel
(`pipekit_jax.JaxModelOp.with_weights` etc.). The registry just
persists / retrieves the bytes alongside the operator config.

Both backends share their control flow via `_ModelRegistryBase`; the
subclasses only supply the storage primitives (local ``Path`` I/O vs
fsspec). References (hashes) and tag names are restricted to single
path segments so a caller-supplied string can never escape the
registry root.

Loading verifies content against its address: `load` and
`load_weights` recompute the hash of what is on disk and raise
`HashMismatchError` if it differs from the requested hash, and `load`
also checks that the rebuilt operator hashes back to it
(``pipeline_hash(load(h), load_weights(h)) == h``).

See master plan Report 12, section 2.4 and section 5.
"""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
from typing import Any

from pipekit_ops import Operator, upgrade_state
from pipekit_ops.saving import pipeline_hash, sha256_hex, stable_json

from pipekit_experiment.protocols import TagStore


try:
    from pipekit_ops.saving import fingerprints
except ImportError:  # pipekit-ops < 0.4.3, where no operator has a fingerprint

    def fingerprints(op: Operator) -> dict[str, dict[str, str]]:
        """No fingerprints: this pipekit-ops hashes configs only."""
        return {}


class HashMismatchError(ValueError):
    """Stored content does not match the hash it is stored under.

    Raised on load when the bytes on disk (``operator.json``,
    ``weights.bin``) were modified after `store`, or when the operator
    rebuilt from them hashes to something else. Subclass of `ValueError`.
    """


def _check_component(value: str, kind: str) -> str:
    """Validate that ``value`` is a safe single path segment.

    Hashes, tag names, and refs are all used to build storage paths, so
    they must not contain separators or traversal sequences and must not
    collide with the reserved ``_tags`` directory.

    Args:
        value: The caller-supplied hash / tag name / ref.
        kind: Human-readable noun for the error message.

    Returns:
        ``value`` unchanged, if valid.

    Raises:
        ValueError: If ``value`` is empty, contains a path separator,
            is a traversal component (``.``/``..``), or is ``_tags``.
    """
    if not value or "/" in value or "\\" in value or value in (".", "..", "_tags"):
        raise ValueError(
            f"Invalid {kind} {value!r}: must be a non-empty name without "
            "path separators (and not '_tags')."
        )
    return value


class _ModelRegistryBase:
    """Shared store/load/tag control flow for model registries.

    Subclasses provide the storage primitives (``_exists``,
    ``_read_text`` / ``_write_text``, ``_read_bytes`` / ``_write_bytes``,
    ``_children``, ``_files``, ``_where``) and set ``_tags``, the
    `TagStore`; everything user-facing lives here so the local and fsspec
    backends cannot drift apart.
    """

    _tags: TagStore

    # -- storage primitives (implemented by subclasses) -------------------

    def _exists(self, *parts: str) -> bool:
        raise NotImplementedError

    def _read_text(self, *parts: str) -> str:
        raise NotImplementedError

    def _write_text(self, text: str, *parts: str) -> None:
        raise NotImplementedError

    def _read_bytes(self, *parts: str) -> bytes:
        raise NotImplementedError

    def _write_bytes(self, data: bytes, *parts: str) -> None:
        raise NotImplementedError

    def _children(self) -> builtins.list[str]:
        # `builtins.list`: the public `list` method below shadows the builtin
        # inside this class body.
        raise NotImplementedError

    def _files(self, *parts: str) -> builtins.list[str]:
        """The names of the files directly under ``parts``, sorted."""
        raise NotImplementedError

    def _where(self) -> str:
        raise NotImplementedError

    # -- public API --------------------------------------------------------

    def store(
        self,
        model_op: Operator,
        *,
        name: str | None = None,
        tags: dict[str, Any] | None = None,
        weights: bytes | None = None,
    ) -> str:
        """Store ``model_op`` (and optional weights) under its content hash.

        Re-storing identical content is idempotent and *merges* ``tags``
        into any previously stored ones (existing tags are never wiped by
        a later ``store`` call that omits them).

        Args:
            model_op: The operator whose state is persisted.
            name: Optional tag name bound to the new hash (``force=True``
                semantics — an existing binding is moved).
            tags: Key/value metadata used by :meth:`list` filtering.
            weights: Optional opaque weight bytes. Empty bytes are
                normalized to "absent" so ``b""`` and ``None`` cannot
                produce divergent layouts for the same content hash.

        Returns:
            The content hash the model was stored under.

        Raises:
            TypeError: If ``model_op`` is not an `Operator`.
        """
        if not isinstance(model_op, Operator):
            raise TypeError(
                f"store: model_op must be an Operator, got {type(model_op).__name__}."
            )
        if not weights:
            # b"" and None hash identically; storing them differently would
            # make load_weights() depend on write order.
            weights = None
        state = model_op.state
        h = pipeline_hash(model_op, weights)
        self._write_text(stable_json(state), h, "operator.json")
        if weights is not None:
            self._write_bytes(weights, h, "weights.bin")
        prints = fingerprints(model_op)
        if prints:
            # what the hash saw beyond the config, so `_read_verified` can check it
            self._write_text(stable_json(prints), h, "fingerprints.json")
        merged: dict[str, Any] = {}
        if self._exists(h, "metadata.json"):
            merged = json.loads(self._read_text(h, "metadata.json")).get("tags", {})
        if tags:
            merged.update(tags)
        self._write_text(stable_json({"tags": merged}), h, "metadata.json")
        if name is not None:
            self.tag(h, name, force=True)
        return h

    def load(self, ref: str) -> Operator:
        """Reconstruct the operator stored under ``ref`` (hash or tag).

        The stored content is checked against its hash, and so is the
        rebuilt operator: ``pipeline_hash(op, load_weights(ref))`` equals
        the resolved hash. An operator whose `Operator.fingerprint` sees
        state its config does not record (an array, a model) fails this
        check unless rebuilding it from its config restores that state;
        its weights still load. An entry stored before pipekit 0.2.0 names the
        core's modules ``pipekit.*``; it loads when its state matches the
        rebuilt operator's once those names are updated (`upgrade_state`),
        and its operator then hashes to a new value.

        Raises:
            KeyError: If nothing is stored under ``ref``.
            HashMismatchError: If the stored content, or the operator
                rebuilt from it, does not hash to the resolved hash.
        """
        h = self._resolve(ref)
        text, weights = self._read_verified(h)
        stored = json.loads(text)
        op = Operator.from_state(stored)
        rebuilt = pipeline_hash(op, weights)
        # An entry stored before pipekit 0.2.0 names `pipekit.*` modules, so the
        # operator rebuilt from it hashes differently. The text was checked
        # against `h` above; accept it when only those module names differ.
        # An entry with nothing renamed gets no pass: its operator may hold
        # state outside its config (a fingerprint) that did not come back.
        upgraded = stable_json(upgrade_state(stored))
        renamed = upgraded != stable_json(stored) and upgraded == stable_json(op.state)
        if rebuilt != h and not renamed:
            raise HashMismatchError(
                f"Model {h!r} in {self._where()} rebuilds to an operator with "
                f"hash {rebuilt!r}: its state does not "
                "round-trip through Operator.from_state."
            )
        return op

    def load_weights(self, ref: str) -> bytes | None:
        """Return the raw weight bytes for ``ref``, or ``None`` if absent.

        Raises:
            KeyError: If nothing is stored under ``ref``.
            HashMismatchError: If the stored content does not hash to the
                resolved hash.
        """
        return self._read_verified(self._resolve(ref))[1]

    def _read_verified(self, h: str) -> tuple[str, bytes | None]:
        """Read ``operator.json`` and ``weights.bin`` of ``h`` and check them.

        `store` writes ``stable_json(op.state)``, and the operator's
        `fingerprints` when it has any, so hashing the stored text with
        `pipeline_hash`'s framing reproduces ``h`` unless a file changed
        after it was written. Checking the text (rather than
        a rebuilt operator) also covers operators that cannot be rebuilt
        (``forbid_in_yaml``), whose weights are still loadable.
        """
        if not self._exists(h, "operator.json"):
            raise KeyError(f"No model with hash {h!r} in {self._where()}.")
        text = self._read_text(h, "operator.json")
        weights = (
            self._read_bytes(h, "weights.bin")
            if self._exists(h, "weights.bin")
            else None
        )
        # The framing of `pipeline_hash`, applied to the stored text.
        if self._exists(h, "fingerprints.json"):
            prints = self._read_text(h, "fingerprints.json")
            actual = sha256_hex(text, b"\x00", prints, b"\x00", weights or b"")
        else:
            actual = sha256_hex(text, b"\x00", weights or b"")
        if actual != h:
            raise HashMismatchError(
                f"Model {h!r} in {self._where()} is corrupted: its stored "
                f"operator.json, fingerprints.json and weights.bin hash to "
                f"{actual!r}."
            )
        return text, weights

    def list(
        self,
        *,
        tags: dict[str, Any] | None = None,
    ) -> builtins.list[str]:
        """Return stored model hashes, optionally filtered by tag values."""
        hashes: list[str] = []
        for name in self._children():
            if name == "_tags":
                continue
            if tags:
                if not self._exists(name, "metadata.json"):
                    continue
                meta = json.loads(self._read_text(name, "metadata.json"))
                stored = meta.get("tags", {})
                if not all(stored.get(k) == v for k, v in tags.items()):
                    continue
            hashes.append(name)
        return sorted(hashes)

    @property
    def tag_store(self) -> TagStore:
        """The `TagStore` that holds this registry's tag names."""
        return self._tags

    def tag(self, hash: str, name: str, *, force: bool = False) -> None:
        """Bind tag ``name`` to ``hash`` in the registry's `TagStore`.

        The registry checks ``hash`` and ``name`` and that it holds
        ``hash`` before the store is called.

        Args:
            hash: An existing content hash.
            name: The tag name (a single path segment).
            force: Overwrite an existing binding instead of raising.

        Raises:
            ValueError: If ``hash`` or ``name`` is not a safe path segment.
            KeyError: If ``hash`` is not stored in this registry.
            FileExistsError: If ``name`` exists and ``force`` is false.
        """
        _check_component(hash, "hash")
        _check_component(name, "tag name")
        if not self._exists(hash, "operator.json"):
            raise KeyError(f"Cannot tag unknown hash {hash!r}.")
        self._tags.set(name, hash, force=force)

    def resolve_tag(self, name: str) -> str:
        """Return the hash bound to ``name`` in the registry's `TagStore`.

        Raises:
            ValueError: If ``name`` is not a safe path segment.
            KeyError: If the tag does not exist.
        """
        _check_component(name, "tag name")
        return self._tags.get(name)

    def _resolve(self, ref: str) -> str:
        """Treat ``ref`` as a hash if its ``operator.json`` exists,
        otherwise as a tag.
        """
        _check_component(ref, "ref")
        if self._exists(ref, "operator.json"):
            return ref
        return self.resolve_tag(ref)


class FileTagStore:
    """The default `TagStore`: one ``_tags/<name>`` file per tag, holding a hash.

    It writes through its registry's own storage, so the tags sit beside
    the models (in the same directory or bucket) and every registry stored
    before tag stores existed reads the same.

    Args:
        registry: The `LocalModelRegistry` or `S3ModelRegistry` whose
            storage holds the ``_tags/`` files.
    """

    def __init__(self, registry: _ModelRegistryBase) -> None:
        self._registry = registry

    def set(self, name: str, hash: str, *, force: bool = False) -> None:
        """Write ``hash`` to ``_tags/<name>``.

        Raises:
            FileExistsError: If ``name`` exists and ``force`` is false.
        """
        if self._registry._exists("_tags", name) and not force:
            raise FileExistsError(
                f"Tag {name!r} already exists. Pass force=True to overwrite."
            )
        self._registry._write_text(hash, "_tags", name)

    def get(self, name: str) -> str:
        """Read the hash in ``_tags/<name>``.

        Raises:
            KeyError: If the tag does not exist.
        """
        if not self._registry._exists("_tags", name):
            raise KeyError(f"Unknown tag {name!r}.")
        return self._registry._read_text("_tags", name).strip()

    def names(self) -> builtins.list[str]:
        """The names of the files under ``_tags/``, sorted."""
        if not self._registry._exists("_tags"):
            return []
        return self._registry._files("_tags")


class LocalModelRegistry(_ModelRegistryBase):
    """Local-filesystem model registry.

    Writes are atomic (temp file + ``os.replace``), so a crash mid-write
    can never leave a truncated ``operator.json`` or tag file behind.

    Args:
        root: Directory under which models are stored. Created on
            construction if it doesn't exist.
        tags: Where tag names live. Defaults to a `FileTagStore`, the
            ``_tags/`` directory under ``root``.

    Storage layout (under ``root``):

        ``<hash>/operator.json`` — operator state
        ``<hash>/weights.bin``   — optional weight bytes
        ``<hash>/metadata.json`` — tags + arbitrary metadata
        ``_tags/<name>``         — file containing the target hash
    """

    def __init__(
        self, root: str | os.PathLike[str], *, tags: TagStore | None = None
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if tags is None:
            (self.root / "_tags").mkdir(exist_ok=True)
        self._tags = tags if tags is not None else FileTagStore(self)

    def _exists(self, *parts: str) -> bool:
        return self.root.joinpath(*parts).exists()

    def _read_text(self, *parts: str) -> str:
        return self.root.joinpath(*parts).read_text()

    def _write_text(self, text: str, *parts: str) -> None:
        self._atomic_write(text.encode("utf-8"), *parts)

    def _read_bytes(self, *parts: str) -> bytes:
        return self.root.joinpath(*parts).read_bytes()

    def _write_bytes(self, data: bytes, *parts: str) -> None:
        self._atomic_write(data, *parts)

    def _atomic_write(self, data: bytes, *parts: str) -> None:
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def _children(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def _files(self, *parts: str) -> list[str]:
        # an interrupted `_atomic_write` can leave a ``.tmp`` file behind
        return sorted(
            p.name
            for p in self.root.joinpath(*parts).iterdir()
            if p.is_file() and not p.name.endswith(".tmp")
        )

    def _where(self) -> str:
        return str(self.root)


class S3ModelRegistry(_ModelRegistryBase):
    """fsspec-backed model registry.

    Works with any fsspec-supported scheme (``s3://``, ``gs://``,
    ``az://``, ``memory://``, plain ``file://`` paths). Behind the
    ``[s3]`` extra.

    Unlike `LocalModelRegistry`, writes are only as atomic as the
    backing store makes them (object stores typically are; plain
    ``file://`` through fsspec is not).

    Args:
        uri: Root URI (e.g. ``"s3://bucket/models/"``).
        storage_options: Passed straight to ``fsspec.open``. Use this
            for credentials / endpoints.
        tags: Where tag names live. Defaults to a `FileTagStore`, the
            ``_tags/`` prefix under ``uri``.

    Raises:
        ImportError: If ``fsspec`` is not installed.
    """

    def __init__(
        self,
        uri: str,
        storage_options: dict[str, Any] | None = None,
        *,
        tags: TagStore | None = None,
    ) -> None:
        try:
            import fsspec  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "S3ModelRegistry requires fsspec. Install with "
                "`pip install pipekit-experiment[s3]`."
            ) from e
        self.uri = uri.rstrip("/") + "/"
        self.storage_options = dict(storage_options) if storage_options else {}
        self._tags = tags if tags is not None else FileTagStore(self)

    def _fs(self):
        import fsspec

        fs, _ = fsspec.core.url_to_fs(self.uri, **self.storage_options)
        return fs

    def _path(self, *parts: str) -> str:
        return self.uri + "/".join(parts)

    def _exists(self, *parts: str) -> bool:
        return self._fs().exists(self._path(*parts))

    def _read_text(self, *parts: str) -> str:
        with self._fs().open(self._path(*parts), "r") as f:
            return f.read()

    def _write_text(self, text: str, *parts: str) -> None:
        with self._fs().open(self._path(*parts), "w") as f:
            f.write(text)

    def _read_bytes(self, *parts: str) -> bytes:
        with self._fs().open(self._path(*parts), "rb") as f:
            return f.read()

    def _write_bytes(self, data: bytes, *parts: str) -> None:
        with self._fs().open(self._path(*parts), "wb") as f:
            f.write(data)

    def _children(self) -> list[str]:
        # detail=False explicitly: several backends (memory, local) default
        # to detail=True and return dicts instead of path strings.
        entries = self._fs().ls(self.uri.rstrip("/"), detail=False)
        return sorted(entry.rstrip("/").split("/")[-1] for entry in entries)

    def _files(self, *parts: str) -> list[str]:
        fs = self._fs()
        entries = fs.ls(self._path(*parts), detail=True)
        return sorted(
            entry["name"].rstrip("/").split("/")[-1]
            for entry in entries
            if entry["type"] == "file"
        )

    def _where(self) -> str:
        return self.uri

"""The batches every backend reads, from an indexable or a streaming dataset.

`BatchSource` turns a `TrainingDataset` into ``(x, y)`` training batches with a
shuffle fixed by the seed and a position that can be saved and restored, and
`eval_batches` reads a validation set in order. Neither imports Keras, nor JAX
for array samples, so each backend converts and places the batches itself:
the Equinox backend turns them into JAX arrays on its devices, and the Keras
backend hands them to ``fit``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Literal, cast

import numpy as np


def is_indexable(dataset: Any) -> bool:
    """True when ``dataset`` supports random access (``len`` and ``getitem``)."""
    return hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")


def stack_pairs(samples: list[tuple[Any, Any]]) -> tuple[Any, Any]:
    """Stack ``(x, y)`` samples into one ``(x, y)`` batch along a new leading axis.

    Each of ``x`` and ``y`` may be an array, a scalar, or any pytree of arrays
    (a tuple, a dict, an ``eqx.Module``), stacked leaf by leaf into NumPy arrays,
    as long as every sample has the same structure.
    """
    return _stack([s[0] for s in samples]), _stack([s[1] for s in samples])


def _stack(values: list[Any]) -> Any:
    """Stack ``values`` along a new leading axis, leaf by leaf for a pytree."""
    first = values[0]
    if hasattr(first, "shape") or np.isscalar(first):
        return np.stack([np.asarray(value) for value in values])
    import jax  # a pytree of arrays that is not one array means JAX is installed

    return jax.tree.map(
        lambda *leaves: np.stack([np.asarray(leaf) for leaf in leaves]), *values
    )


def eval_batches(dataset: Any, batch_size: int) -> Iterator[tuple[Any, Any]]:
    """One pass over a validation set: its rows in order, in batches.

    Every batch holds ``batch_size`` rows but the last, which holds the rest,
    and nothing is shuffled or dropped, so a metric that is a per-batch mean,
    weighted by each batch's size, is the mean over the whole split. A dataset
    with a ``rows(indices)`` method and a length (`ArrayDataset`) is read with
    one index per batch; any other is iterated and its samples stacked with
    `stack_pairs`. Each call starts a new pass.

    Args:
        dataset: The validation set: a `TrainingDataset`, or any iterable of
            ``(x, y)`` samples.
        batch_size: The number of rows per batch.

    Yields:
        ``(x, y)`` batches, whose leaves have a leading axis of at most
        ``batch_size``.
    """
    rows = getattr(dataset, "rows", None)
    if callable(rows) and is_indexable(dataset):
        n = len(dataset)
        for start in range(0, n, batch_size):
            yield rows(np.arange(start, min(start + batch_size, n)))
        return
    batch: list[tuple[Any, Any]] = []
    for x, y in dataset:
        batch.append((x, y))
        if len(batch) == batch_size:
            yield stack_pairs(batch)
            batch = []
    if batch:
        yield stack_pairs(batch)


class BatchSource:
    """Batches of ``(x, y)`` from a `TrainingDataset`, with a saveable position.

    An indexable dataset is read through Grain's ``MapDataset`` chain, whose
    iterator state `get_state` returns. A streaming dataset is iterated
    directly and restarts when it runs out. Its position is the number of
    batches read, with the iterator's own state when the iterator has
    ``get_state()`` and ``set_state()`` (as a Grain iterator has). `set_state`
    restores that iterator state, or else reads the dataset again from the
    start and skips the batches already read. Skipping is exact only for a
    dataset that yields the same samples in the same order on every pass; one
    that shuffles or draws afresh on each pass resumes on different batches
    from an uninterrupted run. A dataset may also
    build its own Grain iterator through a ``build_batch_iter(batch_size, seed)``
    method, which is tried first and may return ``None`` to decline.

    Args:
        dataset: The `TrainingDataset` to read.
        batch_size: The global number of samples per batch.
        seed: The shuffle seed.
        process_index: This process's index, for multi-process reading.
        process_count: The number of processes. Above one, each process reads a
            disjoint shard of an indexable dataset and batches
            ``batch_size // process_count`` samples, so the local batches
            assemble into a global batch of ``batch_size``.
        stack: How a streaming dataset's samples become one batch; NumPy's
            `stack_pairs` by default. The Equinox backend stacks with JAX.

    Raises:
        ValueError: If an indexable dataset is smaller than ``batch_size``, or
            ``batch_size`` is not divisible by ``process_count``.
        NotImplementedError: For a streaming dataset read by several processes.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        seed: int,
        *,
        process_index: int = 0,
        process_count: int = 1,
        stack: Callable[[list[tuple[Any, Any]]], tuple[Any, Any]] = stack_pairs,
    ) -> None:
        self.batch_size = batch_size
        self.seed = seed
        build = getattr(dataset, "build_batch_iter", None)
        custom = build(batch_size, seed) if build is not None else None
        self.kind: Literal["grain", "streaming"]
        if custom is not None:
            self._inner: Iterator[Any] = custom
            self.kind = "grain"
        elif is_indexable(dataset):
            self._inner = _grain_iter(
                dataset, batch_size, seed, process_index, process_count
            )
            self.kind = "grain"
        else:
            if process_count > 1:
                raise NotImplementedError(
                    "Multi-host sharding needs an indexable dataset (the Grain "
                    "process-shard path); streaming IterableDatasets are "
                    "single-process. Materialise the dataset or wrap it as an "
                    "indexable TrainingDataset."
                )
            self._stream = _Stream(dataset, batch_size, stack)
            self._inner = self._stream
            self.kind = "streaming"

    def next_batch(self) -> tuple[Any, Any]:
        """Return the next ``(x, y)`` batch.

        Grain batches are NumPy arrays, streaming batches are what ``stack``
        returns, and a dataset's own iterator returns whatever it yields.
        """
        batch = next(self._inner)
        return batch[0], batch[1]

    def get_state(self) -> Any:
        """Return the position: the Grain iterator's state, or a stream's."""
        if self.kind == "grain":
            return cast(Any, self._inner).get_state()
        return self._stream.get_state()

    def set_state(self, state: Any) -> None:
        """Restore a position from `get_state`; ``None`` leaves it unchanged."""
        if state is None:
            return
        if self.kind == "grain":
            cast(Any, self._inner).set_state(state)
        else:
            self._stream.set_state(state)


def _grain_iter(
    dataset: Any,
    batch_size: int,
    seed: int,
    process_index: int,
    process_count: int,
) -> Iterator[Any]:
    """Build the Grain iterator over an indexable dataset.

    The chain is ``MapDataset.source(dataset) → .shuffle(seed) →
    .repeat(num_epochs=None) → .batch(local_batch, drop_remainder=True) →
    .to_iter_dataset()``. Dropping the remainder keeps every batch the same
    shape, so a compiled step does not recompile at an epoch boundary.
    """
    try:
        import grain  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise ImportError(
            "The training data path needs grain (part of the [equinox] and "
            "[keras] extras). Install with `pip install pipekit-train[equinox]` "
            "or `pip install pipekit-train[keras]`."
        ) from exc

    n = len(dataset)
    if n < batch_size:
        raise ValueError(
            f"Dataset has {n} samples but batch_size={batch_size}. "
            "Reduce batch_size, grow the dataset, or wrap as "
            "IterableDataset for streaming (which doesn't have this "
            "constraint)."
        )
    map_ds = grain.MapDataset.source(dataset)
    local_batch = batch_size
    if process_count > 1:
        if batch_size % process_count != 0:
            raise ValueError(
                f"Multi-host batch_size={batch_size} must be divisible by "
                f"process_count={process_count} so the global batch stays "
                f"{batch_size}."
            )
        map_ds = map_ds[process_index::process_count]
        local_batch = batch_size // process_count
    map_ds = (
        map_ds.shuffle(seed=seed)
        .repeat(num_epochs=None)
        .batch(batch_size=local_batch, drop_remainder=True)
    )
    return iter(map_ds.to_iter_dataset())


class _Stream:
    """Batches of a dataset without random access, restarting when it runs out.

    The position is ``{"batches": n}``, the number of batches read, plus
    ``"iterator"``, the iterator's own state, when the iterator that
    ``iter(dataset)`` returns has ``get_state()`` and ``set_state()``. A pass
    that ends inside a batch drops those samples, so every batch is full.

    Args:
        dataset: An iterable of ``(x, y)`` samples, iterable again for each pass.
        batch_size: The number of samples per batch.
        stack: How the samples become one batch.

    Raises:
        ValueError: From `__next__`, if one pass over the dataset holds fewer
            than ``batch_size`` samples, which would otherwise loop forever.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        stack: Callable[[list[tuple[Any, Any]]], tuple[Any, Any]],
    ) -> None:
        self._dataset = dataset
        self._batch_size = batch_size
        self._stack = stack
        self._start(iter(dataset), 0)

    def _start(self, source: Iterator[Any], read: int, *, midway: bool = False) -> None:
        """Read from ``source``, having read ``read`` batches.

        ``midway`` marks a source restored inside a pass, whose rest may hold
        fewer than ``batch_size`` samples without the dataset being too small.
        """
        self._source = source
        self._read = read
        self._batches = self._generate(midway)

    def _generate(self, midway: bool) -> Iterator[tuple[Any, Any]]:
        while True:
            batch: list[tuple[Any, Any]] = []
            seen = 0
            for x, y in self._source:
                batch.append((x, y))
                seen += 1
                if len(batch) == self._batch_size:
                    yield self._stack(batch)
                    batch = []
            if seen < self._batch_size and not midway:
                raise ValueError(
                    f"The streaming dataset has {seen} samples per pass but "
                    f"batch_size={self._batch_size}; no full batch can be read. "
                    "Reduce batch_size or grow the dataset."
                )
            midway = False
            self._source = iter(self._dataset)

    def __iter__(self) -> _Stream:
        return self

    def __next__(self) -> tuple[Any, Any]:
        batch = next(self._batches)
        self._read += 1
        return batch

    def get_state(self) -> dict[str, Any]:
        """The number of batches read, and the iterator's state if it has one."""
        state: dict[str, Any] = {"batches": self._read}
        if _has_state(self._source):
            state["iterator"] = cast(Any, self._source).get_state()
        return state

    def set_state(self, state: dict[str, Any]) -> None:
        """Move to ``state``: through the iterator's state, or by skipping.

        Without an iterator state the dataset is read again from its start and
        the first ``state["batches"]`` batches are skipped.
        """
        source = iter(self._dataset)
        read = int(state["batches"])
        if "iterator" in state and _has_state(source):
            cast(Any, source).set_state(state["iterator"])
            self._start(source, read, midway=True)
            return
        self._start(source, 0)
        for _ in range(read):
            next(self)


def _has_state(iterator: Any) -> bool:
    """True when ``iterator`` saves and restores its own position."""
    return callable(getattr(iterator, "get_state", None)) and callable(
        getattr(iterator, "set_state", None)
    )


def _jsonify_grain_state(state: Any) -> Any:
    """Make a Grain iterator state dict JSON-serialisable.

    Grain's `iterator.get_state()` may include bytes (np serialised
    integers, prefetch buffer markers). We base64-encode bytes leaves
    and tag them so `_unjsonify_grain_state` can round-trip back.
    """
    import base64

    if isinstance(state, dict):
        return {k: _jsonify_grain_state(v) for k, v in state.items()}
    if isinstance(state, list):
        return [_jsonify_grain_state(v) for v in state]
    if isinstance(state, tuple):
        return {"__tuple__": [_jsonify_grain_state(v) for v in state]}
    if isinstance(state, bytes):
        return {"__bytes_b64__": base64.b64encode(state).decode("ascii")}
    return state


def _unjsonify_grain_state(state: Any) -> Any:
    """Inverse of `_jsonify_grain_state`."""
    import base64

    if isinstance(state, dict):
        if "__bytes_b64__" in state:
            return base64.b64decode(state["__bytes_b64__"])
        if "__tuple__" in state:
            return tuple(_unjsonify_grain_state(v) for v in state["__tuple__"])
        return {k: _unjsonify_grain_state(v) for k, v in state.items()}
    if isinstance(state, list):
        return [_unjsonify_grain_state(v) for v in state]
    return state

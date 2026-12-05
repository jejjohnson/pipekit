"""The batch source every backend reads (`pipekit_train.backends._batches`)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pipekit_train import ArrayDataset, IterableDataset, TrainingDataset
from pipekit_train.backends._batches import BatchSource, eval_batches, is_indexable


class _Indexed(TrainingDataset):
    forbid_in_yaml = True
    __config_mixin_auto__ = False

    def __init__(self, n: int = 20) -> None:
        super().__init__()
        self._x = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
        self._y = np.arange(n, dtype=np.float32)[:, None]

    def __len__(self) -> int:
        return len(self._x)

    def __getitem__(self, i: int):
        return self._x[i], self._y[i]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def content_hash(self) -> str:
        return "indexed-20"


def test_indexable_batches_are_numpy_and_cover_a_shuffled_epoch() -> None:
    source = BatchSource(_Indexed(), batch_size=4, seed=0)
    assert source.kind == "indexable"
    batches = [source.next_batch() for _ in range(5)]
    for x, y in batches:
        assert isinstance(x, np.ndarray)
        assert x.shape == (4, 2)
        assert y.shape == (4, 1)
    seen = np.sort(np.concatenate([y[:, 0] for _, y in batches]))
    np.testing.assert_array_equal(seen, np.arange(20, dtype=np.float32))


def test_same_seed_same_batches_and_state_resumes() -> None:
    first = BatchSource(_Indexed(), batch_size=4, seed=3)
    second = BatchSource(_Indexed(), batch_size=4, seed=3)
    for _ in range(3):
        np.testing.assert_array_equal(first.next_batch()[0], second.next_batch()[0])
    state = first.get_state()
    resumed = BatchSource(_Indexed(), batch_size=4, seed=3)
    resumed.set_state(state)
    np.testing.assert_array_equal(first.next_batch()[0], resumed.next_batch()[0])


def test_equinox_wrapper_reads_the_shared_batches() -> None:
    pytest.importorskip("equinox")
    from pipekit_train.backends.equinox._batches import _BatchSource

    shared = BatchSource(_Indexed(), batch_size=4, seed=1)
    wrapped = _BatchSource(_Indexed(), batch_size=4, seed=1)
    for _ in range(3):
        x_shared, y_shared = shared.next_batch()
        x_jax, y_jax = wrapped.next_batch()
        np.testing.assert_array_equal(np.asarray(x_jax), x_shared)
        np.testing.assert_array_equal(np.asarray(y_jax), y_shared)


def test_streaming_dataset_counts_its_batches_and_restarts() -> None:
    pairs = [(np.full(2, i, np.float32), np.full(1, i, np.float32)) for i in range(5)]
    source = BatchSource(IterableDataset(source=pairs, content_hash="s5"), 2, 0)
    assert source.kind == "streaming"
    assert not is_indexable(IterableDataset(source=pairs, content_hash="s5"))
    assert source.get_state() == {"batches": 0}
    source.set_state(None)
    ys = [source.next_batch()[1][:, 0].tolist() for _ in range(3)]
    # five samples give two full batches, then the dataset restarts
    assert ys == [[0.0, 1.0], [2.0, 3.0], [0.0, 1.0]]
    assert source.get_state() == {"batches": 3}


class _Positioned:
    """An iterator over samples that saves and restores its own position."""

    def __init__(self, n: int, log: list[tuple[str, int]]) -> None:
        self.n = n
        self.i = 0
        self.log = log

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= self.n:
            raise StopIteration
        self.log.append(("read", self.i))
        self.i += 1
        return np.full(2, self.i - 1, np.float32), np.full(1, self.i - 1, np.float32)

    def get_state(self) -> dict[str, int]:
        return {"i": self.i}

    def set_state(self, state: dict[str, int]) -> None:
        self.log.append(("restore", state["i"]))
        self.i = state["i"]


class _PositionedStream(TrainingDataset):
    forbid_in_yaml = True
    __config_mixin_auto__ = False

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n
        self.log: list[tuple[str, int]] = []

    def __iter__(self):
        return _Positioned(self.n, self.log)

    def content_hash(self) -> str:
        return f"positioned-{self.n}"


@pytest.mark.parametrize("kind", ["skipped", "restored"])
def test_a_restored_stream_reads_the_batches_of_an_uninterrupted_one(kind) -> None:
    def dataset():
        if kind == "restored":
            return _PositionedStream(7)
        pairs = [
            (np.full(2, i, np.float32), np.full(1, i, np.float32)) for i in range(7)
        ]
        return IterableDataset(source=pairs, content_hash="s7")

    uninterrupted = BatchSource(dataset(), 2, 0)
    ys = [uninterrupted.next_batch()[1][:, 0].tolist() for _ in range(8)]

    first = BatchSource(dataset(), 2, 0)
    for _ in range(5):
        first.next_batch()
    state = first.get_state()
    assert state["batches"] == 5
    assert ("iterator" in state) == (kind == "restored")

    again = dataset()
    resumed = BatchSource(again, 2, 0)
    resumed.set_state(state)
    assert [resumed.next_batch()[1][:, 0].tolist() for _ in range(3)] == ys[5:]
    if kind == "restored":
        # restored at sample 4 of the second pass: nothing before it is re-read
        assert again.log[0] == ("restore", 4)
        assert again.log[1:3] == [("read", 4), ("read", 5)]


def test_a_streaming_dataset_smaller_than_a_batch_raises() -> None:
    pairs = [(np.zeros(1), np.zeros(1))] * 3
    source = BatchSource(IterableDataset(source=pairs, content_hash="s3"), 4, 0)
    with pytest.raises(ValueError, match="3 samples per pass"):
        source.next_batch()


def test_errors_keep_their_messages() -> None:
    with pytest.raises(ValueError, match="batch_size=32"):
        BatchSource(_Indexed(), batch_size=32, seed=0)
    with pytest.raises(ValueError, match="divisible by process_count=3"):
        BatchSource(_Indexed(), batch_size=4, seed=0, process_count=3)
    pairs = [(np.zeros(1), np.zeros(1))]
    with pytest.raises(NotImplementedError, match="indexable"):
        BatchSource(
            IterableDataset(source=pairs, content_hash="s1"), 1, 0, process_count=2
        )


def test_process_shards_are_disjoint() -> None:
    shards = [
        BatchSource(_Indexed(), batch_size=4, seed=0, process_index=i, process_count=2)
        for i in range(2)
    ]
    values = [
        set(np.concatenate([s.next_batch()[1][:, 0] for _ in range(5)]).tolist())
        for s in shards
    ]
    assert values[0].isdisjoint(values[1])


@pytest.mark.parametrize("kind", ["rows", "iterated"])
def test_eval_batches_read_the_rows_in_order_with_a_short_last_batch(kind) -> None:
    x = np.arange(140, dtype=np.float32).reshape(70, 2)
    y = np.arange(70, dtype=np.float32)[:, None]
    if kind == "rows":
        dataset = ArrayDataset(x, y)
    else:
        dataset = IterableDataset(list(zip(x, y, strict=True)), content_hash="70")
    for _ in range(2):  # each call is a new pass
        batches = list(eval_batches(dataset, 32))
        assert [len(b[0]) for b in batches] == [32, 32, 6]
        np.testing.assert_array_equal(np.concatenate([b[0] for b in batches]), x)
        np.testing.assert_array_equal(np.concatenate([b[1] for b in batches]), y)


def test_importing_the_module_imports_neither_jax_nor_keras() -> None:
    code = (
        "import sys; import pipekit_train.backends._batches; "
        "print('jax' in sys.modules, 'keras' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False False"


# --- the built-in batcher on several processes -------------------------------


@pytest.mark.parametrize("rows", [True, False])
def test_two_processes_read_disjoint_halves_that_cover_each_epoch(rows: bool) -> None:
    """64 rows, B = 8, P = 2: local batches of 4, disjoint, one pass per epoch."""
    dataset: TrainingDataset = (
        ArrayDataset(np.arange(64.0)[:, None], np.arange(64.0)[:, None])
        if rows
        else _Indexed(n=64)
    )
    sources = [
        BatchSource(dataset, 8, seed=0, process_index=p, process_count=2)
        for p in (0, 1)
    ]
    seen: list[set[float]] = [set(), set()]
    for p, source in enumerate(sources):
        for _ in range(64 // 8):
            _, y = source.next_batch()
            assert y.shape == (4, 1)
            seen[p] |= set(np.asarray(y)[:, 0].tolist())
    assert not seen[0] & seen[1]
    assert seen[0] | seen[1] == set(np.arange(64.0).tolist())


def test_the_global_batch_is_the_one_process_batch() -> None:
    """The P local batches of a step are the batch one process would read."""
    dataset = _Indexed(n=40)
    one = BatchSource(dataset, 8, seed=5)
    two = [
        BatchSource(dataset, 8, seed=5, process_index=p, process_count=2)
        for p in (0, 1)
    ]
    for _ in range(12):  # past an epoch boundary (5 batches an epoch)
        _, y = one.next_batch()
        local = np.concatenate([source.next_batch()[1] for source in two])
        assert set(local[:, 0].tolist()) == set(y[:, 0].tolist())


def test_a_sharded_batcher_resumes_from_its_state() -> None:
    first = BatchSource(_Indexed(n=40), 8, seed=1, process_index=1, process_count=2)
    for _ in range(7):
        first.next_batch()
    state = first.get_state()
    assert state == {"epoch": 1, "batch": 2}
    resumed = BatchSource(_Indexed(n=40), 8, seed=1, process_index=1, process_count=2)
    resumed.set_state(state)
    np.testing.assert_array_equal(first.next_batch()[1], resumed.next_batch()[1])


def test_a_grain_position_from_an_earlier_release_is_refused() -> None:
    source = BatchSource(_Indexed(), 4, seed=0)
    with pytest.raises(ValueError, match="earlier pipekit-train"):
        source.set_state({"next_index": 3})


def test_the_batch_size_must_divide_over_the_processes() -> None:
    with pytest.raises(ValueError, match="divisible"):
        BatchSource(_Indexed(), 6, seed=0, process_index=0, process_count=4)

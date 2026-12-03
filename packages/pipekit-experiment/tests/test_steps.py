"""Tests for `pipekit_experiment.StepStore`."""

from __future__ import annotations

import pytest
from pipekit_experiment import StepStore


def _text(step):
    return lambda path: path.write_text(str(step))


def test_rotation_keeps_last_and_every(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".txt", keep_last=2, keep_every=3)
    for step in range(1, 11):
        store.save(step, _text(step))
    assert store.steps() == [3, 6, 9, 10]


def test_crash_leaves_older_steps(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".txt")
    store.save(1, _text(1))

    def boom(path):
        path.write_text("half")
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        store.save(2, boom)
    assert (tmp_path / "c" / "00000002.partial.txt").exists()
    assert not store.path(2).exists()
    assert store.steps() == [1]
    assert store.latest() == store.path(1)
    assert store.path(1).read_text() == "1"


def test_stale_partial_removed_by_next_save(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".txt")
    store.directory.mkdir()
    (store.directory / "00000005.partial.txt").write_text("stale")
    seen = []

    def write(path):
        seen.append(path.exists())
        path.write_text("fresh")

    store.save(5, write)
    assert seen == [False]
    assert store.path(5).read_text() == "fresh"
    assert not (store.directory / "00000005.partial.txt").exists()


def test_existing_step_is_not_rewritten(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".txt")
    store.save(1, _text("first"))
    calls = []
    store.save(1, lambda p: calls.append(p))
    assert calls == []
    assert store.path(1).read_text() == "first"


def test_directories_are_renamed_and_pruned(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".zarr", keep_last=1)

    def write(path):
        path.mkdir()
        (path / "a.bin").write_bytes(b"x")

    store.save(1, write)
    store.save(2, write)
    assert store.steps() == [2]
    assert (store.path(2) / "a.bin").read_bytes() == b"x"
    assert not store.path(1).exists()


def test_steps_ignores_partials_and_foreign_names(tmp_path):
    store = StepStore(tmp_path / "c", suffix=".txt", keep_last=5)
    store.save(1, _text(1))
    for name in ("00000002.partial.txt", "notes.txt", "00000003.zarr", "abc.txt"):
        (store.directory / name).write_text("x")
    assert store.steps() == [1]


def test_non_canonical_numeric_name_is_not_a_step(tmp_path):
    # "99.txt" is not step 99's name, so pruning must not count it
    store = StepStore(tmp_path / "c", suffix=".txt", keep_last=1)
    store.directory.mkdir(parents=True)
    (store.directory / "99.txt").write_text("x")
    store.save(1, _text(1))
    store.save(2, _text(2))
    assert store.steps() == [2]
    assert store.latest() == store.path(2)
    assert store.latest().exists()
    assert (store.directory / "99.txt").exists()


def test_empty_store(tmp_path):
    store = StepStore(tmp_path / "missing", suffix=".txt")
    assert store.steps() == []
    assert store.latest() is None


def test_invalid_arguments(tmp_path):
    with pytest.raises(ValueError):
        StepStore(tmp_path, suffix=".txt", keep_last=0)
    with pytest.raises(ValueError):
        StepStore(tmp_path, suffix=".txt", keep_every=0)

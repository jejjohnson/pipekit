"""Tag stores: where a registry's tag names live (#431, gates T1-T3).

T1 (the default is unchanged) is the rest of ``test_registry.py``, which
builds every registry without ``tags=``; the tests here check the files the
default writes.
"""

from __future__ import annotations

import pytest
from pipekit_experiment import (
    FileTagStore,
    LocalModelRegistry,
    S3ModelRegistry,
    TagStore,
)
from pipekit_ops import Const


class MemoryTagStore:
    """A `TagStore` in a dict, standing in for a database."""

    def __init__(self) -> None:
        self.bound: dict[str, str] = {}
        self.calls: list[tuple[str, ...]] = []

    def set(self, name: str, hash: str, *, force: bool = False) -> None:
        self.calls.append(("set", name, hash))
        if name in self.bound and not force:
            raise FileExistsError(name)
        self.bound[name] = hash

    def get(self, name: str) -> str:
        self.calls.append(("get", name))
        return self.bound[name]

    def names(self) -> list[str]:
        return sorted(self.bound)


@pytest.fixture(params=["local", "s3"])
def make_registry(request, tmp_path):
    """Build a registry of each backend, with or without a tag store."""
    if request.param == "local":
        return lambda tags=None: LocalModelRegistry(tmp_path / "models", tags=tags)
    pytest.importorskip("fsspec")
    from fsspec.implementations.memory import MemoryFileSystem

    MemoryFileSystem.store.clear()
    MemoryFileSystem.pseudo_dirs[:] = [""]
    return lambda tags=None: S3ModelRegistry("memory://tag-store/", tags=tags)


def _tag_files(reg) -> list[str]:
    return reg._files("_tags") if reg._exists("_tags") else []


def test_both_stores_satisfy_the_protocol(make_registry):
    assert isinstance(MemoryTagStore(), TagStore)
    reg = make_registry()
    assert isinstance(reg.tag_store, FileTagStore)
    assert isinstance(reg.tag_store, TagStore)


# T1: default unchanged -----------------------------------------------------


def test_the_default_writes_one_file_per_tag(make_registry):
    reg = make_registry()
    h1, h2 = reg.store(Const(1), name="v1"), reg.store(Const(2))
    reg.tag(h2, "prod")
    assert _tag_files(reg) == ["prod", "v1"]
    assert reg._read_text("_tags", "prod").strip() == h2
    assert reg.tag_store.names() == ["prod", "v1"]
    assert reg.resolve_tag("v1") == h1


def test_the_default_lists_a_tag_whose_name_ends_in_tmp(make_registry):
    reg = make_registry()
    h = reg.store(Const(1), name="candidate.tmp")
    assert reg.tag_store.names() == ["candidate.tmp"]
    assert reg.resolve_tag("candidate.tmp") == h


def test_the_default_reads_tags_written_before_tag_stores(make_registry):
    reg = make_registry()
    h = reg.store(Const(1))
    # what `tag` wrote before this change, written by hand
    reg._write_text(h, "_tags", "legacy")
    assert reg.resolve_tag("legacy") == h
    assert reg.load("legacy")() == 1


# T2: delegation ------------------------------------------------------------


def test_tags_round_trip_through_the_store_and_no_file_is_written(make_registry):
    tags = MemoryTagStore()
    reg = make_registry(tags)
    h1 = reg.store(Const(1), name="detector")
    h2 = reg.store(Const(2))
    with pytest.raises(FileExistsError):
        reg.tag(h2, "detector")
    reg.tag(h2, "detector", force=True)
    assert reg.resolve_tag("detector") == h2
    assert reg.load("detector")() == 2
    assert tags.bound == {"detector": h2}
    assert reg.tag_store is tags
    assert _tag_files(reg) == []
    del h1


def test_an_unknown_tag_is_the_stores_key_error(make_registry):
    reg = make_registry(MemoryTagStore())
    with pytest.raises(KeyError):
        reg.resolve_tag("production")
    with pytest.raises(KeyError):
        reg.load("production")


# T3: unknown hash ----------------------------------------------------------


def test_an_unknown_hash_raises_before_the_store_is_called(make_registry):
    tags = MemoryTagStore()
    reg = make_registry(tags)
    with pytest.raises(KeyError, match="unknown hash"):
        reg.tag("0" * 64, "production")
    assert tags.calls == []


def test_a_bad_name_raises_before_the_store_is_called(make_registry):
    tags = MemoryTagStore()
    reg = make_registry(tags)
    h = reg.store(Const(1))
    with pytest.raises(ValueError):
        reg.tag(h, "../escape")
    with pytest.raises(ValueError):
        reg.resolve_tag("a/b")
    assert tags.calls == []

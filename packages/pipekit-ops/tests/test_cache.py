"""Tests for `pipekit_ops.operators` — Group G."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from pipekit_ops import Cache, Identity, Lambda, Memoize, Operator
from pipekit_ops.operators._cache import _input_key


class Counter(Operator):
    """Operator that increments a class-level counter on each _apply."""

    calls = 0

    def __init__(self, label: str = "c") -> None:
        self.label = label

    def _apply(self, x):
        type(self).calls += 1
        return x * 2


@pytest.fixture(autouse=True)
def _reset_counter():
    Counter.calls = 0
    yield


def test_cache_hits_and_misses():
    c = Cache(Counter())
    assert c(3) == 6
    assert c(3) == 6
    assert c(4) == 8
    assert Counter.calls == 2  # only two unique inputs
    assert c.hits == 1
    assert c.misses == 2


def test_cache_clear_drops_entries():
    c = Cache(Counter())
    c(1)
    c.clear()
    c(1)
    assert Counter.calls == 2
    assert c.misses == 2


def test_cache_key_depends_on_inner_config():
    a = Cache(Counter("a"))
    b = Cache(Counter("b"))
    a(3)
    b(3)
    # Different caches, different counters — but inner.config differs anyway.
    assert a.hits == 0
    assert b.hits == 0


def test_memoize_is_alias_of_cache():
    assert Memoize is Cache


def test_cache_rejects_non_operator():
    with pytest.raises(TypeError):
        Cache(lambda x: x)  # type: ignore[arg-type]


def test_cache_get_config_includes_inner():
    c = Cache(Counter("hello"))
    cfg = c.get_config()
    assert "inner" in cfg
    assert cfg["inner"]["class"] == "Counter"


def test_cache_handles_unhashable_inputs():
    """Lists aren't hashable; Cache falls back to repr-based keys."""
    c = Cache(Counter())
    c([1, 2, 3])
    c([1, 2, 3])
    # Both calls share a repr-stable key, so the second is a hit.
    assert c.hits == 1
    assert c.misses == 1


class _FakeArray:
    """Array-like with a truncated repr — the NumPy large-array hazard."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.shape = (len(data),)
        self.dtype = "uint8"

    def tobytes(self) -> bytes:
        return self._data

    def __mul__(self, k):  # let Counter's `x * 2` succeed
        return self._data * k

    def __repr__(self) -> str:  # deliberately elides content, like numpy
        return f"_FakeArray(shape={self.shape}, [...])"


def test_cache_array_like_inputs_do_not_collide_on_truncated_repr():
    """Two arrays with identical reprs but different bytes must miss twice."""
    inner = Counter()
    op = Cache(inner)
    a = _FakeArray(b"\x01" * 8)
    b = _FakeArray(b"\x02" * 8)
    assert repr(a) == repr(b)  # the trap the byte-content key avoids
    op(a)
    op(b)
    assert op.misses == 2
    assert Counter.calls == 2


def test_cache_array_like_identical_content_hits():
    inner = Counter()
    op = Cache(inner)
    op(_FakeArray(b"\x03" * 4))
    op(_FakeArray(b"\x03" * 4))
    assert (op.hits, op.misses) == (1, 1)
    assert Counter.calls == 1


def test_cache_is_thread_safe_under_concurrent_access():
    """Counters must stay consistent when hammered from many threads."""
    import threading

    inner = Counter()
    op = Cache(inner)
    op(1)  # warm the key so every thread hits
    n_threads, per_thread = 8, 50

    def hammer():
        for _ in range(per_thread):
            assert op(1) == 2

    threads = [threading.Thread(target=hammer) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert op.hits == n_threads * per_thread
    assert op.misses == 1


def test_cache_pickles_without_entries_or_lock():
    """Gate G4-4 / decision O10: a copy for a process pool starts empty."""
    import pickle

    c = Cache(Counter())
    c(1.0)
    c(1.0)
    copy = pickle.loads(pickle.dumps(c))
    assert len(copy._store) == 0
    assert (copy.hits, copy.misses) == (0, 0)
    assert copy._lock is not c._lock
    # the original keeps its entries
    assert (c.hits, c.misses) == (1, 1)
    assert copy(1.0) == 2.0
    assert copy(1.0) == 2.0
    assert (copy.hits, copy.misses) == (1, 1)


# --- arrays inside containers (#441) ---


@dataclasses.dataclass
class _Scene:
    radiance: Any
    sensor: str = "S2"


@dataclasses.dataclass
class _Node:
    radiance: Any
    parent: Any = None


def _scenes() -> tuple[Any, Any]:
    """Two arrays NumPy prints alike: they differ in one elided element."""
    np = pytest.importorskip("numpy")
    a = np.zeros((96, 96))
    b = a.copy()
    b[40, 40] = 1.0
    assert repr(a) == repr(b)
    return a, b


def _hits(first: Any, second: Any) -> int:
    cached = Cache(Identity())
    cached(first)
    cached(second)
    return cached.hits


def test_cache_dict_of_arrays_returns_its_own_result():
    """The reproduction of #441."""
    a, b = _scenes()
    cached = Cache(Lambda(lambda x: float(x["m"].sum())))
    assert (cached({"m": a}), cached({"m": b})) == (0.0, 1.0)
    assert (cached.hits, cached.misses) == (0, 2)


@pytest.mark.parametrize(
    "wrap",
    [
        lambda x: {"id": "T31", "m": x},
        lambda x: (x, 1),
        lambda x: [x],
        lambda x: _Scene(x),
        lambda x: {"scenes": [(_Scene(x), None)]},
    ],
    ids=["dict", "tuple", "list", "dataclass", "nested"],
)
def test_cache_keys_arrays_in_containers_by_content(wrap):
    a, b = _scenes()
    assert _hits(wrap(a), wrap(b)) == 0
    assert _hits(wrap(a), wrap(a.copy())) == 1


def test_cache_container_layout_is_part_of_the_key():
    a, b = _scenes()
    assert _hits([a, b], (a, b)) == 0
    assert _hits([[a], b], [[a, b]]) == 0
    assert _hits({"x": a}, {"y": a}) == 0
    # an inner operator may stack the values in dict order
    assert _hits({"x": a, "y": b}, {"y": b, "x": a}) == 0
    assert _hits(_Scene(a, "S2"), _Scene(a, "EMIT")) == 0


def test_cache_keys_object_arrays_by_their_objects():
    np = pytest.importorskip("numpy")
    first = np.array(["B02", "B03"], dtype=object)
    same = np.array(["".join(("B", "02")), "".join(("B", "03"))], dtype=object)
    other = np.array(["B02", "B04"], dtype=object)
    assert _hits({"bands": first}, {"bands": same}) == 1
    assert _hits({"bands": first}, {"bands": other}) == 0


def test_cache_keys_a_container_that_holds_itself():
    a, b = _scenes()
    first, second = _Node(a), _Node(b)
    first.parent, second.parent = first, second
    assert _hits(first, second) == 0
    assert _hits(first, first) == 1


def test_cache_keys_xarray_values_and_coords():
    xr = pytest.importorskip("xarray")
    a, b = _scenes()

    def scene(values, coord):
        return xr.DataArray(
            values, dims=("y", "x"), coords={"lat": (("y", "x"), coord)}
        )

    assert _hits(scene(a, a), scene(b, a)) == 0
    assert _hits(scene(a, a), scene(a, b)) == 0
    assert _hits(scene(a, a), scene(a.copy(), a)) == 1
    assert (
        _hits(scene(a, a).to_dataset(name="m"), scene(b, a).to_dataset(name="m")) == 0
    )
    assert _hits({"m": scene(a, a)}, {"m": scene(b, a)}) == 0


def test_cache_keys_dask_arrays_by_name_without_computing():
    da = pytest.importorskip("dask.array")
    a, b = _scenes()

    def fail(block):
        raise AssertionError("computed")

    lazy = da.from_array(a).map_blocks(fail, dtype=a.dtype, meta=a[:0, :0])
    assert _hits({"m": lazy}, {"m": lazy}) == 1
    assert _hits(da.from_array(a), da.from_array(b)) == 0
    assert _hits({"m": da.from_array(a)}, {"m": da.from_array(b)}) == 0


def test_cache_keys_registered_pytrees_by_content():
    jax = pytest.importorskip("jax")

    class Swath:
        def __init__(self, radiance):
            self.radiance = radiance

        def __repr__(self):
            return "Swath(...)"

    jax.tree_util.register_pytree_node(
        Swath, lambda s: ((s.radiance,), None), lambda _, parts: Swath(*parts)
    )
    a, b = _scenes()
    assert _hits(Swath(a), Swath(b)) == 0
    assert _hits(Swath(a), Swath(a.copy())) == 1


def test_cache_key_of_a_container_without_arrays_is_its_repr():
    """Entries saved in a `DirectoryStore` before #441 stay reachable."""
    item = {"id": "T31", "bands": ["B02", ("B03", 0.5)], "cloud": None}
    assert _input_key(item) == repr(item)

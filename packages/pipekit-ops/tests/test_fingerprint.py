"""Fingerprints: what `pipeline_hash` sees beyond `get_config` (#432, gates H1-H4)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any

import pipekit_ops
import pytest
from pipekit_ops import (
    Const,
    Fanout,
    Graph,
    Identity,
    Input,
    Operator,
    Sequential,
    UnhashableStateWarning,
    array_digest,
    fingerprints,
    model_digest,
    pipeline_hash,
)
from pipekit_ops.core import nested_config
from pipekit_ops.saving import sha256_hex, stable_json
from pipekit_ops.saving._fingerprint import _WARNED
from pipekit_ops.testing import assert_hash_sees, public_operators

from tests.test_gate_a1_round_trip import CASES


np = pytest.importorskip("numpy")

#: `pipeline_hash` of every Gate A1 case, computed on main @ 974bcf6, before
#: fingerprints existed. Gate H1: none of them may change.
BEFORE: dict[str, str] = json.loads(
    (Path(__file__).parent / "data" / "pipeline_hash_974bcf6.json").read_text()
)


class _Vetting(Operator):
    """A stand-in for plumax's `PlumeVetting`: a table, a grid and a key off-config."""

    def __init__(self, window: int = 3, table=None, delta_grid=None, key=None):
        self.window = window
        self.table = np.ones((5, 4)) if table is None else table
        self.delta_grid = np.linspace(0.0, 1.0, 5) if delta_grid is None else delta_grid
        self.key = np.array([0, 7], dtype=np.uint32) if key is None else key

    def get_config(self) -> dict[str, Any]:
        return {"window": self.window}

    def fingerprint(self) -> dict[str, str]:
        return {
            "table": array_digest(self.table),
            "delta_grid": array_digest(self.delta_grid),
            "key": array_digest(self.key),
        }

    def _apply(self, x):
        return x


class _Callable(Operator):
    """An operator that holds a bare Python callable outside its config."""

    def __init__(self, obs_model=None):
        self.obs_model = obs_model or (lambda x: x)

    def get_config(self) -> dict[str, Any]:
        return {}

    def fingerprint(self) -> dict[str, str]:
        return {"obs_model": model_digest(self.obs_model)}

    def _apply(self, x):
        return self.obs_model(x)


_IDENTITY = lambda x: x
_DOUBLE = lambda x: 2 * x


class _Gain:
    """A module-level class whose bound method depends on its instance."""

    def __init__(self, gain: float) -> None:
        self.gain = gain

    def apply(self, x):
        return self.gain * x

    def __call__(self, x):
        return self.gain * x


def _graph(vetting: Operator) -> Graph:
    x = Input("x")
    return Graph(inputs={"x": x}, outputs={"y": (Identity() | vetting)(x)})


# H1: backward compatibility ------------------------------------------------


def test_no_public_operator_overrides_fingerprint():
    overriding = [
        name
        for name, cls in public_operators(pipekit_ops).items()
        if cls.fingerprint is not Operator.fingerprint
    ]
    assert overriding == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_public_operator_hash_is_unchanged(name):
    op = CASES[name][0]()
    assert pipeline_hash(op) == BEFORE[name]
    # and it is the framing used before fingerprints existed
    assert pipeline_hash(op) == sha256_hex(stable_json(op.state), b"\x00", b"")


def test_weights_framing_is_unchanged_without_fingerprints():
    op = Sequential([Identity(), Const(2)])
    expected = sha256_hex(stable_json(op.state), b"\x00", b"w")
    assert pipeline_hash(op, b"w") == expected


# H2: arrays ----------------------------------------------------------------


def test_one_element_of_a_table_changes_the_hash():
    table = np.ones((5, 4))
    other = table.copy()
    other[2, 3] = 0.5
    assert _Vetting(table=table).get_config() == _Vetting(table=other).get_config()
    assert pipeline_hash(_Vetting(table=table)) != pipeline_hash(_Vetting(table=other))


@pytest.mark.parametrize(
    ("field", "other_value"),
    [
        ("table", np.full((5, 4), 0.5)),
        ("delta_grid", 2 * np.linspace(0.0, 1.0, 5)),
        ("key", np.array([0, 8], dtype=np.uint32)),
    ],
)
def test_assert_hash_sees_every_fingerprinted_field(field, other_value):
    assert_hash_sees(_Vetting(), field, other_value)


def test_assert_hash_sees_fails_on_a_field_the_hash_misses():
    op = _Vetting()
    op.extra = np.zeros(3)
    with pytest.raises(AssertionError, match="'extra'"):
        assert_hash_sees(op, "extra", np.ones(3))


def test_assert_hash_sees_leaves_the_operator_alone():
    op = _Vetting()
    table = op.table
    assert_hash_sees(op, "table", np.zeros((5, 4)))
    assert op.table is table


def test_assert_hash_sees_rejects_an_unknown_field():
    with pytest.raises(AttributeError):
        assert_hash_sees(_Vetting(), "nope", 1)


# H3: nested ----------------------------------------------------------------


def test_a_nested_key_changes_a_graph_hash():
    a = _graph(_Vetting(key=np.array([0, 7], dtype=np.uint32)))
    b = _graph(_Vetting(key=np.array([0, 8], dtype=np.uint32)))
    assert a.state == b.state
    assert pipeline_hash(a) != pipeline_hash(b)


def test_equal_nested_state_hashes_equal():
    assert pipeline_hash(_graph(_Vetting())) == pipeline_hash(_graph(_Vetting()))


def test_fingerprints_lists_each_operator_by_path():
    vetting = _Vetting()
    pipe = Sequential([Identity(), Sequential([Identity(), vetting])])
    path = '["config", "operators", 1, "config", "operators", 1]'
    assert fingerprints(pipe) == {path: vetting.fingerprint()}
    assert fingerprints(Sequential([Identity()])) == {}


def test_fingerprints_follow_the_saved_state_not_the_build_order():
    # Fanout writes its branches with sorted keys; so must the fingerprints
    swapped = Fanout({"b": _Vetting(window=3), "a": _Vetting(key=np.zeros(2))})
    plain = Fanout({"a": _Vetting(key=np.zeros(2)), "b": _Vetting(window=3)})
    other = Fanout({"b": _Vetting(key=np.zeros(2)), "a": _Vetting(window=3)})
    assert pipeline_hash(swapped) == pipeline_hash(plain)
    assert pipeline_hash(swapped) != pipeline_hash(other)


def test_a_shared_operator_hashes_like_two_equal_ones():
    shared = _Vetting(key=np.zeros(2))
    two = Fanout({"a": _Vetting(key=np.zeros(2)), "b": _Vetting(key=np.zeros(2))})
    assert pipeline_hash(Fanout({"a": shared, "b": shared})) == pipeline_hash(two)


def test_a_child_in_the_state_but_not_in_children_is_seen():
    class Private(Operator):
        def __init__(self, inner):
            self._inner = inner

        def get_config(self):
            return {"inner": nested_config(self._inner)}

    a = Private(_Vetting(key=np.zeros(2)))
    b = Private(_Vetting(key=np.ones(2)))
    assert a.children() == ()
    assert pipeline_hash(a) != pipeline_hash(b)


def test_a_child_outside_the_state_below_a_private_one_is_seen():
    class Holder(Operator):
        def __init__(self, inner):
            self.inner = inner

        def get_config(self):
            return {}

    class Private(Operator):
        def __init__(self, inner):
            self._inner = inner

        def get_config(self):
            return {"inner": nested_config(self._inner)}

    a = Private(Holder(_Vetting(key=np.zeros(2))))
    b = Private(Holder(_Vetting(key=np.ones(2))))
    assert pipeline_hash(a) != pipeline_hash(b)


def test_an_off_config_reference_to_an_operator_in_the_state_is_seen():
    class Holder(Operator):
        def __init__(self, inner):
            self.inner = inner

        def get_config(self):
            return {}

    a, b = _Vetting(key=np.zeros(2)), _Vetting(key=np.ones(2))
    one = Fanout({"a": a, "b": b, "c": Holder(a)})
    other = Fanout({"a": a, "b": b, "c": Holder(b)})
    assert pipeline_hash(one) != pipeline_hash(other)


def test_a_child_outside_the_state_is_keyed_by_position():
    class Holder(Operator):
        def __init__(self, inner):
            self.inner = inner

        def get_config(self):
            return {}

    vetting = _Vetting()
    assert fingerprints(Holder(vetting)) == {'["children", 0]': vetting.fingerprint()}


def test_fingerprints_are_keyed_by_path():
    # the same table in another place is another pipeline
    plain = _Vetting()
    first = Sequential([_Vetting(), Identity()])
    second = Sequential([Identity(), _Vetting()])
    assert pipeline_hash(first) != pipeline_hash(second)
    assert pipeline_hash(plain) != pipeline_hash(Sequential([plain]))


# H4: determinism -----------------------------------------------------------

PROBE = textwrap.dedent(
    """
    import numpy as np
    from pipekit_ops import Graph, Identity, Input, Operator, array_digest
    from pipekit_ops import model_digest, pipeline_hash

    class Vetting(Operator):
        def __init__(self, table):
            self.table = table

        def get_config(self):
            return {}

        def fingerprint(self):
            return {"table": array_digest(self.table)}

        def _apply(self, x):
            return x

    x = Input("x")
    graph = Graph(
        inputs={"x": x},
        outputs={"y": (Identity() | Vetting(np.arange(12.0).reshape(3, 4)))(x)},
    )
    print(pipeline_hash(graph))
    try:
        import equinox as eqx
        import jax
    except ImportError:
        print("no-equinox")
    else:
        print(model_digest(eqx.nn.MLP(2, 1, 4, 1, key=jax.random.key(0))))
    """
)


def test_hash_is_the_same_in_two_processes():
    outputs = [
        subprocess.run(
            [sys.executable, "-c", PROBE],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu"},
        ).stdout
        for seed in ("1", "2")
    ]
    assert outputs[0] == outputs[1]
    assert len(outputs[0].split()) == 2


# array_digest --------------------------------------------------------------


def test_array_digest_sees_dtype_shape_and_values():
    base = np.arange(6.0).reshape(2, 3)
    assert array_digest(base) == array_digest(base.copy())
    assert array_digest(base) != array_digest(base.astype(np.float32))
    assert array_digest(base) != array_digest(base.reshape(3, 2))
    assert array_digest(base) != array_digest(base + 1)


def test_array_digest_ignores_memory_layout_and_byte_order():
    base = np.arange(6.0).reshape(2, 3)
    assert array_digest(base) == array_digest(np.asfortranarray(base))
    assert array_digest(base) == array_digest(base.astype(">f8"))
    assert array_digest(base.T) == array_digest(np.ascontiguousarray(base.T))


def test_array_digest_tells_a_scalar_from_a_one_element_vector():
    assert array_digest(np.array(1.0)) != array_digest(np.array([1.0]))


def test_array_digest_sees_the_fields_of_a_structured_dtype():
    a = np.zeros(2, dtype=[("a", "<i4")])
    b = np.zeros(2, dtype=[("b", "<f4")])
    assert array_digest(a) != array_digest(b)
    assert array_digest(a) == array_digest(np.zeros(2, dtype=[("a", "<i4")]))


def test_array_digest_tells_extended_dtypes_from_void():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    bf16 = np.zeros(3, dtype=ml_dtypes.bfloat16)
    assert array_digest(bf16) != array_digest(np.zeros(3, dtype="V2"))
    assert array_digest(bf16) == array_digest(np.zeros(3, dtype=ml_dtypes.bfloat16))


def test_array_digest_refuses_object_arrays():
    with pytest.raises(TypeError, match="Python objects"):
        array_digest(np.array([object()], dtype=object))


def test_array_digest_reads_a_typed_jax_key():
    jax = pytest.importorskip("jax")
    a, b = jax.random.key(0), jax.random.key(1)
    assert array_digest(a) == array_digest(jax.random.key(0))
    assert array_digest(a) != array_digest(b)
    # the key's implementation is part of it, not only its data
    assert array_digest(a) != array_digest(jax.random.key_data(a))


# model_digest --------------------------------------------------------------


def test_model_digest_of_an_operator_is_its_pipeline_hash():
    assert model_digest(Const(3)) == pipeline_hash(Const(3))


def test_model_digest_of_an_equinox_module():
    eqx = pytest.importorskip("equinox")
    jax = pytest.importorskip("jax")
    key = jax.random.key(0)
    mlp = eqx.nn.MLP(2, 1, 4, 1, key=key)
    assert model_digest(mlp) == model_digest(eqx.nn.MLP(2, 1, 4, 1, key=key))
    # weights
    other = eqx.nn.MLP(2, 1, 4, 1, key=jax.random.key(1))
    assert model_digest(mlp) != model_digest(other)
    # an activation function, a leaf of the tree
    tanh = eqx.nn.MLP(2, 1, 4, 1, activation=jax.nn.tanh, key=key)
    assert model_digest(mlp) != model_digest(tanh)


def test_model_digest_sees_static_fields():
    eqx = pytest.importorskip("equinox")
    jnp = pytest.importorskip("jax.numpy")

    class Scaled(eqx.Module):
        weight: Any
        scale: float = eqx.field(static=True)

    weight = jnp.ones(3)
    assert model_digest(Scaled(weight, 1.0)) == model_digest(Scaled(weight, 1.0))
    assert model_digest(Scaled(weight, 1.0)) != model_digest(Scaled(weight, 2.0))


def test_model_digest_of_an_equinox_module_with_a_closure_is_unhashable():
    eqx = pytest.importorskip("equinox")
    jnp = pytest.importorskip("jax.numpy")

    class Scaled(eqx.Module):
        weight: Any
        fn: Any

    def make(scale):
        def fn(x):
            return scale * x

        return fn

    model = Scaled(jnp.ones(3), make(2.0))
    assert model_digest(model) == "unhashable:Scaled.fn"
    # a bound method carries its object
    assert model_digest(Scaled(jnp.ones(3), _Gain(2.0).apply)).startswith(
        "unhashable:Scaled."
    )
    # an object with __call__ has no name of its own
    assert model_digest(Scaled(jnp.ones(3), _Gain(2.0))).startswith(
        "unhashable:Scaled."
    )
    # module-level lambdas are told apart by their line
    assert model_digest(Scaled(jnp.ones(3), _IDENTITY)) != model_digest(
        Scaled(jnp.ones(3), _DOUBLE)
    )
    # a module-level function, a builtin and a class are named by their module
    assert not model_digest(Scaled(jnp.ones(3), jnp.tanh)).startswith("unhashable")
    assert not model_digest(Scaled(jnp.ones(3), abs)).startswith("unhashable")
    assert (
        model_digest(Scaled(jnp.ones(3), lambda x: x)) == "unhashable:Scaled.<lambda>"
    )


def test_model_digest_sees_static_callables():
    eqx = pytest.importorskip("equinox")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    class Act(eqx.Module):
        weight: Any
        fn: Any = eqx.field(static=True)

    def make(scale):
        def fn(x):
            return scale * x

        return fn

    weight = jnp.ones(3)
    relu, gelu = Act(weight, jax.nn.relu), Act(weight, jax.nn.gelu)
    assert model_digest(relu) == model_digest(Act(weight, jax.nn.relu))
    assert model_digest(relu) != model_digest(gelu)
    assert model_digest(Act(weight, make(2.0))) == "unhashable:Act.fn"
    # an opaque object, static or a leaf, has nothing to digest
    assert model_digest(Act(weight, object())) == "unhashable:Act.object"
    # callables in a static container are checked too
    assert model_digest(Act(weight, (make(2.0),))) == "unhashable:Act.fn"
    assert model_digest(Act(weight, {"f": jax.nn.relu})) != model_digest(
        Act(weight, {"f": jax.nn.gelu})
    )


def test_model_digest_of_a_callable_is_unhashable():
    def obs_model(x):
        return x

    assert model_digest(obs_model) == "unhashable:obs_model"


# UnhashableStateWarning ----------------------------------------------------


def test_unhashable_state_warns_once_per_class():
    _WARNED.discard(_Callable)
    with pytest.warns(UnhashableStateWarning, match="_Callable holds obs_model"):
        pipeline_hash(_Callable())
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnhashableStateWarning)
        pipeline_hash(Sequential([_Callable()]))


def test_unhashable_state_warning_can_be_an_error():
    _WARNED.discard(_Callable)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnhashableStateWarning)
        # every call raises, not only the first
        for _ in range(2):
            with pytest.raises(UnhashableStateWarning):
                pipeline_hash(_Callable())


def test_a_fingerprint_must_map_strings_to_strings():
    class Bad(Operator):
        def fingerprint(self):
            return {"table": np.ones(3)}

    with pytest.raises(TypeError, match=r"Bad.fingerprint\(\) must return"):
        pipeline_hash(Bad())

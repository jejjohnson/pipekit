"""Signature carries the carrier kind and display extras (#456)."""

from __future__ import annotations

import pickle

import pytest
from pipekit_ops import Graph, Input, Operator, Signature, signature_of
from pipekit_ops.carriers import register_signature_reader


class Scene:
    """A toy georeferenced carrier."""

    def __init__(self, bands: int = 3) -> None:
        self.bands = bands


class Swath(Scene):
    pass


def read_scene(scene: Scene) -> Signature:
    return Signature(
        dims=(("band", scene.bands), ("y", 4), ("x", 5)),
        dtype="float32",
        extras={"crs": "EPSG:32611", "res": 60.0, "units": "ppm m"},
        labels={"band": tuple(f"b{i:03d}" for i in range(scene.bands))},
    )


@pytest.fixture(autouse=True)
def _reader():
    register_signature_reader(Scene, read_scene)
    yield
    from pipekit_ops.carriers import _adapters

    _adapters._SIGNATURE_READERS.pop(Scene, None)


def test_signature_of_a_registered_carrier_fills_in_carrier_and_extras() -> None:
    sig = signature_of(Scene())
    assert sig.carrier == "Scene"
    assert sig.extras == {"crs": "EPSG:32611", "res": 60.0, "units": "ppm m"}
    assert sig.labels["band"] == ("b000", "b001", "b002")


def test_a_subclass_is_read_by_its_base_reader_and_named_as_itself() -> None:
    assert signature_of(Swath()).carrier == "Swath"


def test_equality_and_the_hash_ignore_carrier_extras_and_labels() -> None:
    plain = Signature(dims=(("band", 3), ("y", 4), ("x", 5)), dtype="float32")
    read = signature_of(Scene())
    assert read == plain
    assert hash(read) == hash(plain)
    assert {read, plain} == {plain}


def test_joins_still_agree_when_only_the_extras_differ() -> None:
    class Add(Operator):
        def _apply(self, a: object, b: object) -> object:
            return a

    a, b = Input("a"), Input("b")
    graph = Graph(inputs={"a": a, "b": b}, outputs={"sum": Add()(a, b)})
    left = signature_of(Scene())
    right = Signature(dims=left.dims, dtype="float32", extras={"crs": "EPSG:4326"})
    assert graph.output_signatures({"a": left, "b": right})["sum"] == left


def test_format_and_repr_are_unchanged() -> None:
    sig = signature_of(Scene())
    assert sig.format() == "(band=3, y=4, x=5) float32"
    assert repr(sig) == "Signature((band=3, y=4, x=5) float32)"


def test_dim_helpers_keep_the_display_fields() -> None:
    sig = signature_of(Scene())
    dropped = sig.drop_dims(("band",))
    assert dropped.carrier == "Scene"
    assert dropped.extras == sig.extras
    assert dropped.labels == {}
    resized = sig.replace_dims({"band": 1})
    assert resized.labels == {}  # three labels no longer fit one band
    assert sig.replace_dims({"y": 8}).labels == sig.labels  # band untouched
    # a selection that keeps the length may still reorder: labels go
    assert sig.replace_dims({"band": 3}).labels == {}


def test_labels_must_name_dims_it_has() -> None:
    with pytest.raises(ValueError, match="does not have"):
        Signature(dims=(("y", 2),), labels={"band": ("a",)})


def test_a_signature_with_extras_pickles() -> None:
    sig = signature_of(Scene())
    back = pickle.loads(pickle.dumps(sig))
    assert back.extras == sig.extras
    assert back.carrier == "Scene"


def test_values_without_a_reader_or_adapter_pass_through() -> None:
    assert signature_of(3.0) == 3.0

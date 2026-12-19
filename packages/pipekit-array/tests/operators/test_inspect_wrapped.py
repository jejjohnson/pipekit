"""inspect reads a wrapped child with what the wrapper hands it (pipekit#467 review)."""

from __future__ import annotations

import pytest
from pipekit_array import ApplyAlong, BatchAlong, Reduce
from pipekit_ops import AssertSignature, Identity, QCError, Signature, inspect


def test_apply_along_with_an_inner_assertion_inspects() -> None:
    sig = Signature(dims=(("time", 3), ("y", 2), ("x", 2)))
    op = ApplyAlong(AssertSignature("y x"), dim="time")
    info = inspect(op, sig)
    assert info.out_sig is not None
    child = info.children[0]
    assert child.in_sig.dims == (("y", 2), ("x", 2))  # one slice along time


def test_apply_along_records_what_its_child_sees() -> None:
    sig = Signature(dims=(("time", 3), ("band", 2), ("x", 4)))
    info = inspect(ApplyAlong(Reduce("sum", dim="band"), dim="time"), sig)
    child = info.children[0]
    assert child.in_sig.dims == (("band", 2), ("x", 4))
    assert child.out_sig.dims == (("x", 4),)
    assert info.out_sig.dims == (("time", 3), ("x", 4))


@pytest.mark.parametrize(("pad", "chunk"), [("drop", 4), ("last", 4), ("none", 4)])
def test_batch_along_records_one_chunk(pad: str, chunk: int) -> None:
    sig = Signature(dims=(("sample", 10), ("x", 4)))
    info = inspect(BatchAlong(Identity(), 4, "sample", pad=pad), sig)
    assert info.children[0].in_sig.dims == (("sample", chunk), ("x", 4))


def test_a_real_mismatch_still_raises() -> None:
    sig = Signature(dims=(("time", 3), ("y", 2)))
    with pytest.raises(QCError):
        inspect(ApplyAlong(AssertSignature("y x"), dim="time"), sig)


def test_inspect_does_not_restore_labels_a_selection_dropped() -> None:
    from pipekit_array import ISel

    sig = Signature(
        dims=(("band", 3), ("y", 2)), labels={"band": ("red", "green", "blue")}
    )
    info = inspect(ISel(dim="band", index=slice(None, None, -1)), sig)
    assert "band" not in info.out_sig.labels


def test_summary_of_a_wrapper_shows_its_own_output() -> None:
    sig = Signature(dims=(("sample", 10), ("x", 4)))
    op = BatchAlong(Identity(), 4, "sample", pad="drop")
    text = op.summary(sig, columns=("shape",), expand_nested=True)
    wrapper = next(line for line in text.splitlines() if "(BatchAlong)" in line)
    inner = next(line for line in text.splitlines() if "(Identity)" in line)
    assert "batch_along (BatchAlong)" in wrapper and "sample=8 x=4" in wrapper
    assert "inner (Identity)" in inner and "sample=4 x=4" in inner

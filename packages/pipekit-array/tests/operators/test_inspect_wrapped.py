"""inspect reads a wrapped child with what the wrapper hands it (pipekit#467 review)."""

from __future__ import annotations

import pytest
from pipekit_array import ApplyAlong
from pipekit_ops import AssertSignature, QCError, Signature, inspect


def test_apply_along_with_an_inner_assertion_inspects() -> None:
    sig = Signature(dims=(("time", 3), ("y", 2), ("x", 2)))
    op = ApplyAlong(AssertSignature("y x"), dim="time")
    info = inspect(op, sig)
    assert info.out_sig is not None
    assert info.children[0].in_sig is None  # the slice it gets is not known here


def test_a_real_mismatch_still_raises() -> None:
    sig = Signature(dims=(("time", 3), ("y", 2)))
    with pytest.raises(QCError):
        inspect(ApplyAlong(AssertSignature("y x"), dim="time"), sig)

"""ISel drops the labels of the dim it selects (pipekit#465 review)."""

from __future__ import annotations

from pipekit_array import ISel
from pipekit_ops import Signature


def test_a_reversed_slice_does_not_keep_the_old_band_order() -> None:
    sig = Signature(
        dims=(("band", 3), ("y", 2)), labels={"band": ("red", "green", "blue")}
    )
    out = ISel(dim="band", index=slice(None, None, -1)).compute_output_signature(sig)
    assert out is not None
    assert out.dims == (("band", 3), ("y", 2))
    assert "band" not in out.labels

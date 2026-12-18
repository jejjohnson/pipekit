"""The EMIT methane retrieval mock from the print-system design, for display tests.

Toy operators with the parameters, signatures and fitted state of the real
geotoolz steps, so the summary, repr, notebook view and diagram can be
snapshot-tested without geotoolz.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pipekit_ops import Graph, Input, Operator, Sequential, Signature


L = "µW cm⁻² sr⁻¹ nm⁻¹"


class Rescale(Operator):
    """Scale and offset radiances.

    Args:
        scale: Multiplies the radiance.
        offset: Added after scaling.
    """

    backends = ("numpy", "dask")

    def __init__(self, *, scale: float = 1e-4, offset: float = 0.0) -> None:
        self.scale = scale
        self.offset = offset

    def _apply(self, x: Any) -> Any:
        return x


class BadBandMask(Operator):
    """Drop the water-vapour absorption bands.

    Args:
        windows: Wavelength windows to drop, in nm.
    """

    def __init__(self, *, windows: tuple = ((1340, 1450), (1800, 1960))) -> None:
        self.windows = windows

    def _apply(self, x: Any) -> Any:
        return x

    def compute_output_signature(self, sig: Any) -> Any:
        if sig is None:
            return None
        out = sig.replace_dims({"band": 246})
        wavelengths = tuple(round(381.0 + 8.6 * i, 1) for i in range(246))
        return Signature(
            dims=out.dims,
            dtype=out.dtype,
            carrier=out.carrier,
            extras=dict(out.extras),
            labels={"band": wavelengths},
        )


class Regrid(Operator):
    """Resample a swath onto a map grid.

    Args:
        crs: The target CRS.
        res: The target resolution, in metres.
    """

    def __init__(self, *, crs: str = "EPSG:4326", res: float | None = None) -> None:
        self.crs = crs
        self.res = res

    def _apply(self, x: Any) -> Any:
        return x

    def compute_output_signature(self, sig: Any) -> Any:
        if sig is None:
            return None
        return Signature(
            dims=(sig.dims[0], ("y", 1310), ("x", 1290)),
            dtype=sig.dtype,
            carrier="GeoArray",
            extras={"grid": f"{self.crs} {self.res:g} m", "units": sig.extras["units"]},
            labels=dict(sig.labels),
        )


class Interpolate(Operator):
    """Fill gaps along y and x.

    Args:
        method: How to interpolate.
        max_gap: The widest gap filled, in pixels.
    """

    def __init__(self, *, method: str = "linear", max_gap: int = 3) -> None:
        self.method = method
        self.max_gap = max_gap

    def _apply(self, x: Any) -> Any:
        return x


class MatchedFilter(Operator):
    """Methane enhancement by a clustered matched filter.

    Args:
        target: The gas.
        n_clusters: How many background clusters.
        window: The fitting window, in µm.
    """

    backends = ("numpy", "jax")

    def __init__(
        self, *, target: str = "ch4", n_clusters: int = 8, window: tuple = (2.1, 2.5)
    ) -> None:
        self.target = target
        self.n_clusters = n_clusters
        self.window = window

    def fit(self, x: Any) -> MatchedFilter:
        self.mean_ = np.zeros(246)
        self.cov_ = np.zeros((246, 246))
        return self

    def _apply(self, x: Any) -> Any:
        return x

    def compute_output_signature(self, sig: Any) -> Any:
        if sig is None:
            return None
        return Signature(
            dims=(("band", 1), *sig.dims[1:]),
            dtype=sig.dtype,
            extras={**sig.extras, "units": "ppm·m"},
        )


class Threshold(Operator):
    """Mask enhancements above a threshold.

    Args:
        alpha_thr: The threshold, in ppm·m.
    """

    def __init__(self, *, alpha_thr: float = 500.0) -> None:
        self.alpha_thr = alpha_thr

    def _apply(self, x: Any) -> Any:
        return x

    def compute_output_signature(self, sig: Any) -> Any:
        if sig is None:
            return None
        return Signature(
            dims=sig.dims, dtype="bool", extras={**sig.extras, "units": ""}
        )


class WindAt(Operator):
    """Sample the wind at plume points."""

    def _apply(self, wind: Any, mask: Any) -> Any:
        return wind


class EmissionRate(Operator):
    """Integrated mass enhancement times wind speed over plume length."""

    def __init__(self, *, method: str = "ime") -> None:
        self.method = method

    def _apply(self, enhancement: Any, mask: Any, wind: Any) -> Any:
        return wind


SCENE = Signature(
    dims=(("band", 285), ("row", 1280), ("col", 1242)),
    dtype="float32",
    carrier="GeoSwath",
    extras={"grid": "swath", "units": "L"},
)


def retrieval() -> Sequential:
    """The six-step retrieval, its matched filter fitted."""
    return Sequential(
        {
            "preprocess": Sequential(
                {
                    "rescale": Rescale(),
                    "bad_bands": BadBandMask(),
                    "regrid": Regrid(crs="EPSG:32611", res=60.0),
                }
            ),
            "interpolate": Interpolate(),
            "matched_filter": MatchedFilter().fit(None),
            "threshold": Threshold(alpha_thr=750.0),
        },
        name="emit_ch4_retrieval",
    )


def plume_graph() -> Graph:
    """Two inputs, two joins: the plume graph of the design's option B."""
    scene, wind = Input("scene"), Input("wind")
    enhancement = retrieval()(scene)
    detector = Threshold(alpha_thr=750.0, name="detector")(enhancement)
    wind_at = WindAt()(wind, detector)
    rate = EmissionRate(name="quantify")(enhancement, detector, wind_at)
    return Graph(
        inputs={"scene": scene, "wind": wind},
        outputs={"emission": rate},
        name="plume",
    )

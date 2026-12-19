"""Group F — combination.

One-input → many-outputs operators. `Fanout` is dict-keyed; the
tuple-keyed sibling is `juxt` (in `compose.py`).

`Fanout` is intentionally minimal — it's sugar over a single-input
`Graph` with multiple named outputs. Carrier-specific merging
(`Augment`, `ApplyToEach`, anything that uses ``xr.merge``) stays in
sister libraries (xr_toolz) because it isn't carrier-agnostic.

See master plan Report 2, Group F.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pipekit_ops.core._operator import Operator, nested_config, require_operator


class Fanout(Operator):
    """Apply each named operator to the same input; return a dict of outputs.

    The dict-keyed companion to `juxt`. Each operator runs on the same
    carrier; the results are collected under their keys.

    Args:
        branches: Mapping from output name to `Operator`.

    Raises:
        TypeError: if any branch isn't an `Operator`.
        ValueError: if ``branches`` is empty.

    Example::

        rgb = Fanout({
            "red":   SelectBand(0),
            "green": SelectBand(1),
            "blue":  SelectBand(2),
        })
        out = rgb(image)
        # {"red": ..., "green": ..., "blue": ...}
    """

    hands_input_to_children: ClassVar[bool] = True

    __config_mixin_auto__ = False  # custom config — nested operators

    def __init__(self, branches: dict[str, Operator]) -> None:
        if not branches:
            raise ValueError("Fanout requires at least one branch.")
        for name, op in branches.items():
            require_operator(op, "Fanout", f"branches[{name!r}]")
        self.branches = dict(branches)

    def _apply(self, x: Any) -> dict[str, Any]:
        return {name: op(x) for name, op in self.branches.items()}

    def get_config(self) -> dict[str, Any]:
        return {
            "branches": {name: nested_config(op) for name, op in self.branches.items()}
        }

    def compute_output_signature(self, input_signature: Any) -> Any:
        """``None``: the output is a dict of branches, not one carrier."""
        return None

    def __repr__(self) -> str:
        names = ", ".join(self.branches)
        return f"Fanout([{names}])"

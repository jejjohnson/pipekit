"""The operator and the ways to put operators together.

`Operator` and `ConfigMixin`; `Sequential` and `Graph` (with `Input` and `Node`);
`StatefulOperator` and `CarryState` for operators that carry state from call to call;
the structural seams `Predictor` and `FittableTransformer`; `Stop`, which an operator
raises to end the loop around it; `opened`, which sets up every operator of a pipeline
before a run and tears it down after; and `pipe`, `compose`, `compose_left`, `juxt` and
`complement`.

For libraries that write operators: `nested_config` is the config of an operator held by
another, `require_operator` checks that a value is one, `resolve_loaded` finds a loaded
operator class by name, `record_under` records classes under the module a library
imports them from, and `record_moves` lets states saved under a former module load.
"""

from __future__ import annotations

from pipekit_ops.core._compose import (
    complement,
    compose,
    compose_left,
    juxt,
    pipe,
)
from pipekit_ops.core._graph import (
    Graph,
    Input,
    Node,
)
from pipekit_ops.core._lifecycle import (
    opened,
)
from pipekit_ops.core._operator import (
    Carrier,
    ConfigMixin,
    FittedAttr,
    Operator,
    nested_config,
    record_moves,
    record_under,
    require_operator,
    resolve_loaded,
)
from pipekit_ops.core._protocols import (
    FittableTransformer,
    Predictor,
)
from pipekit_ops.core._sequential import (
    Sequential,
)
from pipekit_ops.core._state import (
    CarryState,
    StatefulOperator,
)
from pipekit_ops.core._stop import (
    Stop,
)


__all__ = [
    "Carrier",
    "CarryState",
    "ConfigMixin",
    "FittableTransformer",
    "FittedAttr",
    "Graph",
    "Input",
    "Node",
    "Operator",
    "Predictor",
    "Sequential",
    "StatefulOperator",
    "Stop",
    "complement",
    "compose",
    "compose_left",
    "juxt",
    "nested_config",
    "opened",
    "pipe",
    "record_moves",
    "record_under",
    "require_operator",
    "resolve_loaded",
]

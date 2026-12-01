"""Checks for the test suites of the libraries built on pipekit-array.

They ship in the wheel, so that a library tests itself with one call instead of
copying the check. Each raises `AssertionError`, saying where and by how much.
A check of a number has a twin that returns what it measured, for a notebook or
a run report: `oracle_error`, `adjoint_error`, `equivariance_error`,
`idempotence_error`, `grad_fd_error`, `invariant_ratio`, `taylor_slopes` and
`observed_order`.

- **Contracts** of a carrier library (gates PK-K1 and PK-K4): `check_adapter`
  and `check_kernel_op`.
- **Array libraries**: `assert_backends_agree` runs a function on each kind of
  array that is installed (`array_kinds`), and `assert_refuses_dataarrays` checks
  that labels are never lost silently.
- **Values**: `assert_matches_oracle`, `assert_adjoint`, the dot-product test,
  and `assert_order`, the order of convergence of a scheme under refinement.
- **Structure**: `assert_equivariant` (a function commutes with a transform)
  and `assert_idempotent` (a function is a projection), on any array library.
- **JAX**: `assert_traces`, `assert_grad_matches_fd`, `assert_finite_gradient`,
  `assert_taylor` (the Taylor remainder along one direction falls as ε², for a
  state too large for a Jacobian) and `assert_invariant` (a field conserves a
  functional). They skip without JAX, and need its 64-bit mode.
- **Samples**: `assert_mean`, `assert_variance` and `assert_uniform`, with
  thresholds from the sampling distribution.

Importing this module needs NumPy, and neither pytest nor another array library.
"""

from __future__ import annotations

from pipekit_array.testing._arrays import (
    ArrayKind,
    array_kinds,
    assert_backends_agree,
    assert_refuses_dataarrays,
)
from pipekit_array.testing._carriers import (
    DIMS,
    LABELS,
    check_adapter,
    check_kernel_op,
    values_of,
)
from pipekit_array.testing._oracles import (
    adjoint_error,
    assert_adjoint,
    assert_equivariant,
    assert_idempotent,
    assert_matches_oracle,
    assert_order,
    equivariance_error,
    idempotence_error,
    observed_order,
    oracle_error,
)
from pipekit_array.testing._samples import (
    assert_mean,
    assert_uniform,
    assert_variance,
    ks_critical_value,
    ks_statistic,
)
from pipekit_array.testing._transforms import (
    assert_finite_gradient,
    assert_grad_matches_fd,
    assert_invariant,
    assert_taylor,
    assert_traces,
    grad_fd_error,
    invariant_ratio,
    taylor_slopes,
)


__all__ = [
    "DIMS",
    "LABELS",
    "ArrayKind",
    "adjoint_error",
    "array_kinds",
    "assert_adjoint",
    "assert_backends_agree",
    "assert_equivariant",
    "assert_finite_gradient",
    "assert_grad_matches_fd",
    "assert_idempotent",
    "assert_invariant",
    "assert_matches_oracle",
    "assert_mean",
    "assert_order",
    "assert_refuses_dataarrays",
    "assert_taylor",
    "assert_traces",
    "assert_uniform",
    "assert_variance",
    "check_adapter",
    "check_kernel_op",
    "equivariance_error",
    "grad_fd_error",
    "idempotence_error",
    "invariant_ratio",
    "ks_critical_value",
    "ks_statistic",
    "observed_order",
    "oracle_error",
    "taylor_slopes",
    "values_of",
]

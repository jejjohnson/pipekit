# pipekit-ops

The pipekit core, imported as `pipekit_ops`: carrier-agnostic operators and operator graphs.
Pure Python, no third-party dependencies.
Until 0.2.0 this package was `pipekit`.
Master plan reference: Report 2.

The package is eight areas, each with one job.
Import a name from the package or from its area, never from a file in it.
An area imports only from the ones before it, and `testing` from all of them ([O17](https://github.com/jejjohnson/pipekit/blob/main/packages/pipekit-ops/docs/design/decisions.md)).

## Carriers

`pipekit_ops.carriers` is how code reaches a value: the named-array adapters and their registry, the array backend a value sits on, its `Signature`, the NumPy–JAX `guard`, tracer detection and optional imports.

::: pipekit_ops.carriers

## Core

`pipekit_ops.core` has `Operator`, `Sequential`, `Graph`, the state primitives, the structural protocols and the composition helpers.
`Stop` ends the loop around the operator that raises it, and `opened` calls `Operator.open` on every operator of a pipeline before a run and `Operator.close` after it, in the order given by `Operator.children`.
It also has the helpers for libraries that write operators: `nested_config`, `require_operator`, `resolve_loaded`, `record_under` and `record_moves`.

::: pipekit_ops.core

## Saving

`pipekit_ops.saving` writes and reads a pipeline's state, hashes it, and holds the stores that `Cache` keeps its entries in.
`pipeline_hash` also folds in `fingerprints`, each operator's `Operator.fingerprint`: the digests of what its config leaves out, `array_digest` for an array, `model_digest` for a model, and `UnhashableStateWarning` when an operator holds a bare callable it cannot digest.

::: pipekit_ops.saving

## Operators

`pipekit_ops.operators` has the ready-made operators: blocks, dict and iterable plumbing, `Fanout`, control flow, flow limits, caching and quality control.

::: pipekit_ops.operators

## Execution

`pipekit_ops.execution` runs an operator over many inputs: `Map`, its presets, `Prefetch` and `Fold`.

::: pipekit_ops.execution

## Observe

`pipekit_ops.observe` looks inside a running pipeline: the observers and `jit_report`.

::: pipekit_ops.observe

## Display

`pipekit_ops.display` prints operators and pipelines. `inspect` walks an operator tree once, carrying a signature through it, and returns an `OpInfo` record that every printer reads; `OpInfo.to_dict` is the JSON the geoapps Lab reads.

::: pipekit_ops.display

## Testing

`pipekit_ops.testing` has the contract checks for the test suites of libraries that write operators: `assert_round_trip` for the config round trip, `assert_hash_sees` for a field that only a fingerprint records, and `public_operators` for a sweep over a module's operators.

::: pipekit_ops.testing

---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## Workspace layout

```
packages/
├── pipekit/                  # Umbrella: no code, installs every package below
├── pipekit-ops/              # Core framework (no internal deps), import pipekit_ops
│   ├── src/pipekit_ops/
│   │   ├── carriers/         # NamedArrayAdapter and its registry, backend_of,
│   │   │                     # to_backend, Signature, guard, is_traced, on_import
│   │   ├── core/             # Operator, Sequential, Graph, StatefulOperator,
│   │   │                     # CarryState, Predictor, pipe/compose; nested_config,
│   │   │                     # require_operator, resolve_loaded, record_under,
│   │   │                     # record_moves for libraries that write operators
│   │   ├── saving/           # dumps, loads, loads_sandboxed, pipeline_hash,
│   │   │                     # stable_json, Store, MemoryStore, DirectoryStore
│   │   ├── operators/        # Identity…Sink, dicts, iterables, Fanout, Branch…Retry,
│   │   │                     # Timeout…Until, Cache, Memoize, Quarantine, Assert*
│   │   ├── execution/        # Map, ThreadMap, ProcessMap, AsyncMap, BatchedMap,
│   │   │                     # Prefetch, Fold, executor_scope, check_pickleable
│   │   ├── observe/          # Tap, Snapshot, ShapeTrace, Profile, Histogram, Log,
│   │   │                     # jit_report
│   │   └── testing/          # assert_round_trip, public_operators
│   │                         # an area imports only from the ones before it;
│   │                         # public classes are recorded under pipekit_ops (O17)
│   └── tests/
├── pipekit-array/            # Array-API operators and dim-level functions
│   ├── src/pipekit_array/
│   │   ├── arrays/           # plain arrays: floating_inputs, set_at, scan, checks,
│   │   │                     # safe roots, weighted reductions ([numpy,compat])
│   │   ├── named/            # named carriers: DimArray, isel, reduce, rename, pad,
│   │   │                     # window, stack, map_over, batch, to_rows
│   │   ├── kernels/          # KernelSpec, KernelOp, elementwise
│   │   ├── operators/        # the named functions as Operators (ISel, Reduce, …)
│   │   ├── bridges/          # xarray, einx, sklearn (one extra each)
│   │   └── testing/          # check_adapter, assert_backends_agree, …
│   │                         # an area imports only from the ones before it
│   └── tests/
├── pipekit-cycle/            # Time-stepping + DA on top of pipekit_ops.core
│   ├── src/pipekit_cycle/
│   │   ├── protocols/        # ForwardModel, ObservationOperator, AnalysisStep,
│   │   │                     # + ensemble/inversion seams, SupportsAdjoint
│   │   ├── cycles/           # Cycle, EnsembleCycle, WindowedCycle, Recurrence,
│   │   │                     # DAState/IterationState/WindowState, adjoint specs
│   │   ├── components/       # IdentityObs, LinearObs, CallableObs, CompositeObs,
│   │   │                     # CallableForward, CompositeForward, NeuralForward
│   │   └── assimilation/     # DACycle, EnsembleDACycle, SmootherCycle, BFNCycle
│   │                         # an area imports only from the ones before it (C1)
│   └── tests/
├── pipekit-experiment/       # Registry + tracker protocols + tool bridges
│   ├── src/pipekit_experiment/
│   │   ├── protocols.py      # ExperimentTracker, ModelRegistry
│   │   ├── run.py            # Run, RunMetrics, RunArtifacts
│   │   ├── registry.py       # LocalModelRegistry, S3ModelRegistry
│   │   ├── artifacts.py      # TrainingArtifact, InferenceArtifact
│   │   └── bridges/          # dvc, hydra, metaflow, mlflow (one module per tool, X1)
│   └── tests/
├── pipekit-evaluate/         # three areas (E1): scoring/ (Unit/Lens/Stage,
│                             # MetricScorer, Estimate, Scorer, ReferenceSource),
│                             # reports/ (EvaluationReport, evaluate), benchmark/
│                             # (cube, Task/Estimator/Oracle, ReferenceRule, run)
├── pipekit-jax/              # depends on pipekit-ops and pipekit-cycle
│   └── src/pipekit_jax/
│       ├── operator.py       # JaxOperator (an Operator that is an eqx.Module)
│       ├── model_op.py       # JaxModelOp
│       ├── weights.py        # WeightsMixin (weight-blob round trip)
│       ├── cycle.py          # ScanCycle, EnsembleScanCycle, Rollout
│       ├── kernel.py         # to_jax, JaxKernelOp ([array])
│       ├── pytree.py         # registers Sequential, Graph, JaxModelOp as pytrees
│       └── testing.py        # check_jax_operator
└── pipekit-train/            # Training loop + backends. Full design at
                              # packages/pipekit-train/docs/design/.
    └── src/pipekit_train/
        ├── data/             # TrainingDataset, IterableDataset, SimulationDataset,
        │                     # CachedDataset, Split, hash_config
        ├── losses/           # Loss Protocol, MSE, NLL, KL, Composite, call_loss
        ├── loop/             # TrainingLoop + backend dispatch, callbacks, writers
        ├── sweep/            # HyperSweep + ParameterGrid
        └── backends/         # one area per backend, behind its extra (D17)
            ├── equinox/      # reference backend (Equinox+Optax+Orbax+Grain),
            │                 # _model/_sharding/_state/_batches/_evaluation/_run
            ├── numpyro/      # run_svi, run_mcmc
            ├── blackjax/     # BlackjaxTask, run
            ├── keras/        # Keras 3 compile/fit on JAX: KerasModelOp,
            │                 # KerasTask, EquinoxLayer, run
            └── _bayes.py     # shared NumPyro/BlackJAX seam (NumpyroTask, …)
```

Each package's public API is re-exported through its
`src/<pkg>/__init__.py`. The workspace root ships no code; the
top-level `pyproject.toml` only configures `[tool.uv.workspace]`.

## Coding conventions

- Google-style docstrings.
- `dataclasses` for plain data carriers; `Protocol` for structural
  interfaces (`pipekit_cycle.protocols`, `pipekit_experiment.protocols`).
- Type hints on all public functions and methods.
- `from __future__ import annotations` in every module; ruff config
  pins `target-version = "py312"`.
- Pure functions where possible; side effects isolated and explicit.
- Operators carrying user closures (`Lambda`, `Tap`, `Branch`, …)
  set `forbid_in_yaml: ClassVar[bool] = True`; the same flag doubles
  as the pre-deployment pickleability lint via
  `pipekit_ops.check_pickleable`.

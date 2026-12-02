---
status: draft
version: 0.1.0
---

# Design Decisions

Eleven ADRs total. Decisions D1–D7 are about the carrier-agnostic
surface. Decisions D8–D11 are about the Equinox adapter
specifically (they port and extend the eqx_trainer D1–D6).

When the design lands, each accepted ADR should also be reflected in
a one-paragraph entry in the package CHANGELOG and (where it
materially constrains future work) in `AGENTS.md`.

---

## D1: Thin orchestration over existing training tools

**Status:** accepted

**Context:** PyTorch Lightning, Equinox+Optax, and Keras 3 each ship
complete, battle-tested training loops with distributed support,
mixed precision, profiling, and checkpointing. A fourth
implementation cannot improve on any of them.

**Decision:** pipekit-train wraps these tools through an
adapter pattern. It does not reimplement gradient descent,
optimiser updates, distributed primitives, or checkpoint
serialisation. Each adapter is ~150 LOC of glue.

**Consequences:** Users debugging a training failure may need to read
both pipekit-train and the underlying backend. Mitigation: error
messages name the responsible layer; per-backend debugging guides
in the docs.

---

## D2: TrainingDataset is a `pipekit_ops.Operator`

**Status:** accepted

**Context:** Could be a generator function, an iterator class, or an
operator. Generator and iterator forms lose YAML round-trip, content
hashing, and composability with the rest of pipekit. Master plan
proposes the Operator form.

**Decision:** `TrainingDataset` extends `pipekit_ops.Operator`. It
defines `__iter__` returning `(x, y)` pairs and a `content_hash()`
returning a stable identifier. Subclasses (`CatalogDataset`,
`SimulationDataset`, `CachedDataset`) inherit operator semantics:
they serialise via `get_config` / `dumps`, compose with
`Sequential`, and integrate with the registry.

**Consequences:** Iteration semantics need to be defined precisely
for the operator surface — see `api/datasets.md` for the
"`__iter__` is the side-effect entrypoint; `_apply` is undefined"
rule. Worth it for the composability gain.

---

## D3: `TrainingLoop` is a `StatefulOperator`

**Status:** accepted

**Context:** Master plan and `eqx_trainer` both treat the training
loop as the headline composable. The pipekit-core `StatefulOperator`
abstraction (Group M) already exists for cycles and iterative
processes. The training loop's natural shape is exactly
"(carrier_in, state_in) → (carrier_out, state_out)" with state
being `(model, optimizer_state, step, epoch, metrics, rng)`.

**Decision:** `TrainingLoop` extends `pipekit_ops.StatefulOperator`. Its
carry-state is a `TrainerCarryState` (subclass of
`pipekit_ops.CarryState`) carrying the six fields above.
`TrainingLoop._apply(carrier, state)` delegates to the configured
adapter and returns `(trained_model_op, new_state)`.

**Consequences:** Checkpointing reduces to "serialise the
carry-state". Resume-from-checkpoint is a single
`from_dict`. Multi-stage training (pretrain → fine-tune) is a
`Sequential` of two `TrainingLoop`s threading carry-state through.

---

## D4: Loss is a Protocol; common Losses are Operators

**Status:** accepted

**Context:** `eqx_trainer` (D4) makes `TrainTask` a Protocol and
deliberately avoids shipping common losses. The master plan ships
`MSE`, `NLL`, `KL`, `Composite` as Operators. Both can coexist.

**Decision:** Ship two surfaces. (1) A runtime-checkable `Loss`
Protocol (signature: `(predicted, target) -> float`) for users who
want to plug in their own loss. (2) Common `Loss` Operators (`MSE`,
`NLL`, `KL`, `Composite`) that satisfy the Protocol and additionally
provide YAML round-trip + composition. Per-backend, the adapter
either calls the `Loss` directly or wraps it in the backend's
expected idiom (Equinox: bundles it into a synthesised `TrainTask`;
Lightning: uses it inside the generated `LightningModule.training_step`).

**Consequences:** Two ways to write a loss is an honest cost. The
Protocol is the escape hatch; the common Losses are the default.

---

## D5: Adapter pattern, extras-gated

**Status:** accepted

**Context:** Each backend has a different idiom (Lightning's
LightningModule, Equinox's filter\_jit, Keras's compile/fit). Heavy
backend dependencies (torch, jax, tensorflow) cannot all be hard
requirements.

**Decision:** Each backend lives in one module under
`pipekit_train.adapters.<backend>`. Each is gated behind a
`[<backend>]` extra in `pyproject.toml`. Importing the adapter
module without its extra raises a clean `ImportError` on first use,
not at import time — so a CLI can branch on what's installed.
Equinox is the v0.1 reference. Lightning and Keras adapters are
scaffolds that raise `NotImplementedError` in v0.1; targeted v0.2 /
v0.3.

**Consequences:** Pipekit-train ships with no backend by default.
Users must `pip install pipekit-train[equinox]` (or another
backend). This matches the `pipekit-array` and `pipekit-experiment`
extras model.

---

## D6: Training artifacts integrate with `pipekit-experiment`

**Status:** accepted

**Context:** Reproducibility for training runs requires capturing the
training pipeline, dataset content hash, trained model hash, tracker
run id, and registry URI. `pipekit-experiment` already ships
`TrainingArtifact` for exactly this purpose.

**Decision:** `TrainingLoop.run()` returns
`(trained_model_op, TrainingArtifact)`. The artifact is filled in by
the callback layer: `LogToExperiment` fills `tracker_run_id`;
`Checkpoint` (when configured against a `ModelRegistry`) fills
`model_registry_uri` and `trained_model_hash`; the loop itself fills
`training_pipeline_yaml`, `dataset_hash`, `backend_info`, and
`deps_lock`. The `pipekit-experiment` dependency is gated behind the
`[experiment]` extra.

**Consequences:** No new reproducibility primitive is invented in
this package. Users without `pipekit-experiment` get a "naked"
`(trained_model_op, dict)` return value — the dict is the same
shape as `TrainingArtifact.__dict__` but not typed.

---

## D7: Trained models are pipekit Operators

**Status:** accepted

**Context:** A trained model needs to compose with inference
pipelines without rewrite. `pipekit-array.ModelOp` and (planned)
`pipekit-jax.JaxModelOp` already exist as the operator wrappers.

**Decision:** The Layer 4 adapter's `run()` returns a
`pipekit_ops.Operator`. For Equinox, this is the wrapper the user passed in:
a `JaxModelOp` stays a `JaxModelOp`, which keeps pipekit-train independent
of pipekit-jax, and an `EquinoxModelOp` stays one. For Lightning / Keras,
it's a `ModelOp`.
The wrapper round-trips its weights through a backend-defined
weight blob (`bytes`) that `ModelRegistry.store(..., weights=...)`
persists alongside the operator config.

**Consequences:** A trained emulator drops into
`pipekit_cycle.NeuralForward(model_op, dt=...)` without any
conversion. A trained classifier drops into any `Sequential`
preprocessing pipeline. This is the core "train→serve loop is one
operator swap" claim.

---

## D8: Equinox adapter uses Grain + Orbax + Optax

**Status:** accepted (ports eqx_trainer D2, D3)

**Context:** The eqx_trainer design picks Grain for data, Orbax for
checkpointing, and Optax for optimisation. These are the modern
JAX-ecosystem choices: deterministic iterators, async multi-device
checkpoints, structured gradient transformations.

**Decision:** The Equinox adapter uses these libraries directly.
`grain.DataLoader` for the iterator (with
`PyGrainCheckpointHandler` so preemption recovery restores both
weights *and* iterator position); `orbax-checkpoint.CheckpointManager`
with `eqx.partition` bridge for serialisation; `optax` for the
optimiser.

**Consequences:** The `[equinox]` extra pins six libraries
(equinox, optax, jax, grain, orbax-checkpoint, jaxtyping). All are
single-binary-friendly on CPU+GPU. No TensorFlow dependency leaks
through.

---

## D9: TrainTask Protocol per backend; Callback hooks are optional

**Status:** accepted (ports eqx_trainer D4)

**Context:** Two related issues. (1) `eqx_trainer` (D4) makes the
user-supplied training target a `TrainTask` Protocol (`loss_fn` +
optional `eval_fn`). This is the cleanest interface for JAX where
the loss function returns auxiliary metrics from inside the same
`eqx.filter_grad`. Other backends have their own idioms
(Lightning's `LightningModule.training_step`). (2) The `Callback`
surface defines five hooks but most callbacks only care about one
or two; the adapter must tolerate partial implementations.

**Decision:**

1. Each adapter defines its own `TrainTask` Protocol or equivalent.
   For the Equinox adapter, this is the eqx_trainer `TrainTask`
   Protocol verbatim. For the Lightning adapter (v0.2), the
   equivalent is a `LightningModule` factory function. For Keras
   (v0.3), it's a `(loss, metrics)` tuple. The carrier-agnostic
   `Loss` from D4 is the *default* — if the user doesn't supply a
   backend `TrainTask`, the adapter synthesises one from the `Loss`
   Operator.
2. The `Callback` Protocol is **not** `@runtime_checkable`.
   `runtime_checkable` would require every callback to implement
   all five hooks (otherwise `isinstance(cb, Callback)` returns
   False), which contradicts the partial-implementation model.
   The Protocol stays as the static-typing contract for the *full*
   hook surface; runtime dispatch in adapters uses `getattr(cb,
   hook, None)`. `Loss` and `MetricWriter` *are* runtime-checkable
   because every implementation has the same single-method surface.

**Consequences:** Power users see backend idioms; default users
only see `Loss`. The synthesised path is what the worked examples
in `examples/` use. Partial `Callback` implementations (e.g. a
metric logger that only cares about `on_step_end`) are valid by
design, and the test suite encodes this contract structurally
rather than via `isinstance`.

---

## D10: Per-step is the unit of training, not per-epoch

**Status:** accepted

**Context:** Master plan uses `n_epochs`. eqx_trainer uses
`num_steps`. Grain iterators are typically infinite (`num_epochs=None`).
Per-epoch semantics break down when the dataset is a streaming
simulator or when steps_per_epoch isn't well-defined.

**Decision:** The training loop's unit is the step. `TrainingLoop`
takes `max_steps` (required); `steps_per_epoch` is optional and
purely cosmetic (controls when `on_epoch_end` callbacks fire).
Eval and checkpoint cadences are `every_n_steps`. Datasets are
expected to be infinite iterators; finite datasets are wrapped to
repeat.

**Consequences:** Existing-user mental model of "10 epochs" needs
translation to "10 × steps_per_epoch steps". Documented prominently
in the examples.

---

## D11: TrainerConfig is the operator's config dict, not a separate dataclass

**Status:** accepted (refines eqx_trainer D5)

**Context:** `eqx_trainer` (D5) ships a `TrainerConfig` dataclass and
explicitly avoids YAML / ml_collections. The pipekit world already
has a YAML round-trip via `pipekit_ops.serial.dumps`. A separate config
dataclass would duplicate machinery.

**Decision:** `TrainingLoop` is constructed with the same flat-config
shape that the eqx_trainer `TrainerConfig` proposes (`max_steps`,
`seed`, `checkpoint_every_n_steps`, `max_checkpoints_to_keep`,
`eval_every_n_steps`, `log_every_n_steps`, …), but those fields live
directly on the operator and are surfaced through its
`get_config()`. The YAML round-trip is free. Users who prefer the
dataclass-only style can ignore the YAML side and treat
`TrainingLoop` exactly like the eqx_trainer's `Trainer` +
`TrainerConfig` pair.

**Consequences:** Slight tension with eqx_trainer D5's "config files
are the caller's responsibility". Resolved by saying: pipekit-train
*provides* the YAML facility (via the operator surface) but does not
*require* it. Callers using a dataclass-style API see no YAML.

---

## D12: Sharding is an optional `ShardingSpec`, not a new code path

**Status:** accepted (resolves boundaries.md Q1, issue #15)

**Context:** The v0.1 Equinox adapter was single-host, single-device.
Multi-GPU (model parallelism, larger batches) and multi-host (training
across nodes) are the most-requested extension. The risk was forking the
adapter into a parallel "distributed" code path.

**Decision:** Add one optional, frozen `ShardingSpec(mesh, model_pspec,
data_pspec)` and thread it through the *existing* path rather than
branching:

- `TrainState.create(..., sharding=spec)` places model + optimiser array
  leaves on `spec.model_sharding`; the step counter is replicated.
- `train_step` is unchanged — `eqx.filter_jit` compiles sharding-aware
  automatically once its inputs are sharded (replicated model + a batch
  sharded along `data_pspec` gives data-parallel SPMD with XLA inserting
  the collectives). No explicit `pjit` wrapper is needed for the
  data-parallel case.
- The data iterator places each batch on `spec.data_sharding`; for
  multi-host it first reads a disjoint **process-shard** of the `grain`
  `MapDataset` (`map_ds[process_index::process_count]`, the modern
  equivalent of `grain.ShardByJaxProcess`) and assembles the global array
  with `jax.make_array_from_process_local_data`.
- Orbax restore is sharding-aware *for free*: the restore template is the
  already-sharded `TrainState`, so `to_shape_dtype_struct` carries each
  leaf's sharding into `StandardRestore`.
- `TrainingLoop.sharding` is typed `Any | None` so the carrier-agnostic
  core never imports JAX (the spec lives in `adapters.equinox`).

**Consequences:** `sharding=None` is byte-for-byte the old single-device
path. The default (data-parallel) spec is `model_pspec=PartitionSpec()`
(replicated) + `data_pspec=PartitionSpec("data")`; uniform model-parallel
specs work when leaf ranks are compatible. Verified on a CPU-simulated
2-device mesh and a scripted 2-process `jax.distributed` smoke. The
Lightning adapter keeps its own native distributed support (D5).

---

## D13: NumPyro = two task-first adapters — `numpyro-svi` + `numpyro-mcmc`

**Status:** accepted (design; implementation planned)

**Context:** A NumPyro backend would make Bayesian inference a first-class
`TrainingLoop` target, complementing the `pipekit-evaluate` benchmark ladder
(MCMC = rung-2 oracle, SVI = rung-4). But NumPyro's "training" is inference
over a probabilistic model — it does not match the carrier-agnostic
`Loss(pred, target)` surface (D4) — and its two paradigms have **very
different loop shapes**: SVI's `svi.update` is a per-step gradient step,
while MCMC's `mcmc.run` is a single blocking sampler.

**Decision:**

- **Two adapters, split by paradigm**, not one method-dispatched module:
  `backend="numpyro-svi"` and `backend="numpyro-mcmc"`. SVI genuinely *is*
  the per-step `TrainingLoop` (`max_steps`, `optimizer_config`, per-step
  eval/checkpoint, `_BatchSource` minibatching all apply; `SVI(optim=...)`
  takes an optax transformation). MCMC is a single `mcmc.run` over the full
  dataset (begin/end callbacks only; those loop fields do not apply).
  Splitting removes the "ignored for nuts" caveats and lines NumPyro up with
  BlackJAX (D14): `numpyro-mcmc` and `blackjax` are sibling *sampler*
  backends, `numpyro-svi` is the *variational* one. The two NumPyro backends
  share the **same `[numpyro]` extra** — a deliberate, minor exception to
  D5's "one extra per backend" (the dependency is identical; only the
  paradigm differs).
- **Task-first, shared task.** Both require `loop.task` (one shared
  `NumpyroTask`: model + predictive config + SVI fields + MCMC fields), not
  `loop.loss` — the objective is the model's ELBO / joint log-density. No
  `method` field: the backend string selects the paradigm, so the *same task
  works under either backend*. Uses the D9 per-backend `TrainTask` seam;
  passing only `loss=` errors (no loss→task synthesis).
- **Shared seam.** `NumpyroPredictiveOp`, the model→logdensity bridge, and
  the `Predictive` wrapping live in `pipekit_train.adapters.bayes`, reused
  by both NumPyro adapters and the BlackJAX adapter (D14). The artifact is a
  posterior-predictive `Operator` returning the mean of a configured
  `predictive_site`; weight-blob = the params / posterior-samples PyTree (D7).

**Consequences:** Two thin adapters over one shared seam, rather than one
overloaded module. No hard dependency (gated behind `[numpyro]`). Full design
in [`numpyro_adapter.md`](numpyro_adapter.md); concise entries in
`api/adapters.md`. Scope: SVI + NUTS.

---

## D14: BlackJAX is a separate backend, sharing a Bayesian seam with NumPyro

**Status:** accepted (design; implementation planned)

**Context:** BlackJAX is also wanted as a backend. But BlackJAX is a
*sampler library*, not a PPL: it operates on a `logdensity_fn` and is
PPL-agnostic (it consumes log-densities from NumPyro, PyMC, or hand-written
functions). The question was whether to bundle it into the NumPyro adapter
or ship it separately.

**Decision:** A **separate** `backend="blackjax"` module, gated behind a
`[blackjax]` extra — **not** a NumPyro mode — for four reasons:

1. **Different tool / extra / contract** (D5). The `[numpyro]` extra must
   not pull BlackJAX, and BlackJAX must not require NumPyro (that would deny
   its PPL-agnostic purpose). Its task is a `logdensity_fn`, not a model.
2. **It fits the per-step loop *better* than NumPyro.** BlackJAX's
   `kernel.step(rng, state) -> (state, info)` is one sample per step, so the
   adapter reuses the per-step `TrainingLoop` (per-sample diagnostics,
   checkpoint, early-stop) — unlike NumPyro's blocking `mcmc.run`, which the
   NumPyro adapter runs as a single `fit` (D13).
3. **A larger algorithm zoo** — MCLMC, stochastic-gradient MCMC
   (`sgld`/`sghmc`, minibatch MCMC via `_BatchSource`), tempered SMC,
   `pathfinder`/`svgd`.
4. **Cross-checking.** A second, independent engine for the same model
   strengthens the benchmark-ladder oracle story.

**Shared seam, not bundling.** Both adapters emit the same
posterior-predictive `Operator` (D7) and both can start from a NumPyro
model. The model→logdensity bridge + `Predictive` wrapping is factored into
`pipekit_train.adapters.bayes`; a `NumpyroTask` is one accepted task source
for the BlackJAX adapter. Net UX: write a NumPyro model once, switch the
MCMC engine by flipping `backend="numpyro-mcmc"` ↔ `"blackjax"`.

**Consequences:** Two thin Bayesian adapters over one shared seam rather
than one overloaded module. Full design (user story, math, CS background,
API, examples, build order, references) in
[`blackjax_adapter.md`](blackjax_adapter.md). Scope agreed as NUTS + SG-MCMC
first, MCLMC / SMC / VI as follow-ons.

---

## D15: Drop the Lightning backend

**Status:** accepted (supersedes the Lightning part of D5)

**Context:** D5 listed Lightning as a scaffolded backend for v0.2.
The project does not want to maintain PyTorch training integration.

**Decision:** pipekit-train does not support Lightning or PyTorch
training. The `lightning` backend stub, the `[lightning]` extra and
the Lightning documentation are removed. Keras (v0.3 scaffold) and the
Equinox, NumPyro and BlackJAX backends are unaffected.

**Consequences:** `backend="lightning"` is no longer a valid choice.
Whether pipekit-array keeps `torch` carrier support is a separate
question, not decided here.

---

## D16: Padded evaluation is opt-in through `TrainTask.eval_fn`

**Status:** accepted

**Context:** Evaluation compiles `loss_fn` on ragged batches, which gives exact
per-sample means and no API change. A ragged batch can't split evenly across
devices, though, and a task can't tell padding from data unless something passes
it a mask.

**Decision:** A task may define `eval_fn(model, batch, key, valid) -> metrics`.
Its presence, checked with `hasattr`, switches the Equinox adapter to padded
batches. Padding copies the last real row across the batch pytree, so padded rows
are finite and in distribution. Each batch's metrics are weighted by `valid.sum()`.

**Consequences:** A masked per-sample mean is exact across the validation set, and
the step compiles once. A task that doesn't define `eval_fn` is unaffected. A
non-mean metric such as a quantile isn't exact across batches, because returning
sufficient statistics would make every task's contract heavier. Tasks can't ignore
the mask by accident, because `valid` is a required argument of `eval_fn`, whereas
adding it to `loss_fn` would let a task silently average padded rows. The adapter
doesn't shard evaluation yet; this makes that possible.


---

## D17: Five areas, and backends that are areas of their own (#297)

**Status:** accepted

**Context:** The package was six flat modules and an `adapters` package whose name meant something else in pipekit-ops (named-array adapters) and in pipekit-experiment (tool integrations). The Equinox adapter was one file of 1146 lines holding the model operator, the training state, sharding, batching, evaluation and the run. pipekit-ops (O17) and pipekit-array (A30) are already areas.

**Decision:** The package is `data`, `losses`, `loop`, `sweep` and `backends`, and an area imports only from the ones before it. `backends` holds one area per backend, `equinox`, `numpyro`, `blackjax` and `keras`, each behind its extra, with the seam that NumPyro and BlackJAX share in `backends._bayes`. The Equinox area is six files (`_model`, `_sharding`, `_state`, `_batches`, `_evaluation`, `_run`), each with one job. `TrainingLoop` names each backend by its area and the function that runs it, so `numpyro-svi` and `numpyro-mcmc` are `run_svi` and `run_mcmc` of one area. The operators of the first four areas are recorded under `pipekit_train`, and each backend's under its area, with `record_under`; `record_moves` lets a state saved under a flat module (`pipekit_train.loss`, `pipekit_train.adapters.equinox`, …) load.

**Consequences:** `from pipekit_train.adapters.equinox import EquinoxModelOp` becomes `from pipekit_train.backends.equinox import EquinoxModelOp`, without a deprecation window. The hash of a saved training pipeline changes once. `call_loss`, `Split` and `hash_config` are now public names of their areas. Importing pipekit-train still imports no backend.

---

## D18: The Keras backend wraps `compile` and `fit`

**Status:** accepted

**Context:** `backend="keras"` is a stub (D5). A Keras 3 model on the JAX backend can be trained two ways: by Keras's own `fit`, or by a JAX loop around `Model.stateless_call` that treats Keras only as the model definition. Users of the second user story in [`keras_adapter.md`](keras_adapter.md) rely on `compile`, `add_loss`, Keras callbacks and Keras Tuner. Measurements on Keras 3.15.1 (§5 of that page) show `fit` stopping at an exact step, validating at the end of a cut-short epoch, giving per-step losses after `reset_metrics()`, and resuming exactly from a period boundary.

**Options:**
- (A) Wrap `compile` and `fit`: one Keras epoch is one evaluation period, one Keras callback drives the pipekit callbacks, and checkpoints fall at period ends. Costs: metrics are reset after every step, and `Checkpoint.every_n_steps` must be a multiple of the period.
- (B) A stateless JAX loop that reuses the Equinox machinery. Costs: the model's `compile`, Keras callbacks and Keras Tuner are ignored, and pipekit-train writes a second training loop, which D1 rules out.

**Decision:** (A). It keeps what a Keras user comes for, and its two costs are stated limits, not wrong results. It refines D9's Keras line: the task is a `KerasTask` holding the loss and metrics, the user's Keras callbacks, and a switch to keep the model's own `compile`.

**Consequences:**
- A user's Keras callback that reads the training logs at an epoch's end sees the last step's values.
- Data-parallel training goes through `keras.distribution`, later, not through the Equinox `ShardingSpec`.
- The Grain batch pipeline moves out of the Equinox area so both backends read the same batches.

**Amended (#320):** the backend does not reset Keras's metrics after each step. It reads each step's own loss off two successive running means, so the cost in option (A) of resetting metrics, and the first consequence above, do not hold: a user's Keras callback sees the epoch's means. The measurement in the context, per-step losses after `reset_metrics()`, compared them with `train_on_batch`, which itself returns a running mean.

---

## D19: The Keras backend runs on JAX only

**Status:** accepted

**Context:** Keras 3 runs on JAX, TensorFlow and PyTorch, chosen once by `KERAS_BACKEND` at the first `import keras`. With no backend set and no TensorFlow installed, the import fails, because the default is TensorFlow. D15 removed PyTorch training, `keras.distribution` is implemented for JAX only, and the stack's arrays are JAX.

**Options:**
- (A) JAX only: set `KERAS_BACKEND=jax` when Keras is not yet imported, and raise when it was imported on another backend.
- (B) Any Keras backend. Costs: the data path, the checkpoints and the tests would cover three array libraries, one of which D15 dropped.

**Decision:** (A).

**Consequences:** `pipekit-train[keras]` installs no TensorFlow. A TensorFlow or PyTorch user of Keras gets an error naming the backend rather than a partial run.

---

## D20: `KerasModelOp` lives in the Keras area, with its own weight blob

**Status:** accepted

**Context:** D7 says a trained model is an operator whose weights round-trip through a registry, and pipekit-array's A8 planned `pipekit_array.ModelOp` for Keras. That operator is not built, holds no weights by design, and pipekit-array takes no backend dependency. A `.keras` file is a zip whose metadata records the save time, so two saves of the same weights hash differently.

**Options:**
- (A) `KerasModelOp` in `pipekit_train.backends.keras`, writing a blob of a (path, shape, dtype) header and the raw arrays, loaded into a skeleton, as `pipekit_jax.JaxModelOp` does for Equinox.
- (B) Build `pipekit_array.ModelOp` first and return it. Costs: no weights in the registry, and the backend waits on another package's phase D.
- (C) A new `pipekit-keras` package. Costs: a package for one class.

**Decision:** (A). The blob was measured byte-stable and its round trip exact.

**Consequences:** pipekit-array's `api/inference.md` and A8 are corrected to point at `KerasModelOp`. A portable `.keras` file stays available through `op.model.save`, outside the registry's hash.

---

## D21: Equinox models train under the Keras backend and come back in their own wrapper

**Status:** accepted

**Context:** A user may want Keras's loop, Keras Tuner or Keras layers around a model written in Equinox, and the cross-backend comparison in [`keras_adapter.md`](keras_adapter.md) trains one Equinox model under both backends. Keras 3 runs JAX code as a layer through `keras.layers.JaxLayer`. Measured on Keras 3.15.1 and Equinox 0.13.8: an `eqx.nn.MLP` in a `JaxLayer` takes the same SGD step as hand-written JAX (to 3.0e-8), the trained module is rebuilt exactly, and Keras deletes the arrays it was given unless they are copied first, because it donates the buffers it trains.

**Options:**
- (A) Accept an operator that is or holds an Equinox module (`JaxOperator`, `JaxModelOp`, `EquinoxModelOp`), train it as an `EquinoxLayer` over copies of its array leaves, and return the trained module in a copy of the operator given.
- (B) Refuse them, so Equinox models train only with `backend="equinox"`. Costs: no Keras tooling for Equinox models, and the comparison needs two models.
- (C) Accept them but return a `KerasModelOp`. Costs: `JaxModelOp`'s registry round trip is lost, and the class of the trained model depends on the backend.

**Decision:** (A). The output class follows the input, as the Equinox backend already does, so a `JaxModelOp` keeps its registry round trip whichever backend trained it.

**Consequences:**
- `backend="keras"` with an Equinox-backed operator needs `pipekit-train[keras,equinox]`.
- The unwrap and rewrap helpers move out of the Equinox area to `backends/_equinox_ops`, because one backend area does not import another (D17).
- An Equinox `TrainTask`, a module with `eqx.nn.State` and sharding stay with `backend="equinox"`, which remains the reference for Equinox models.

---

## D22: The loop reads iterables of batches; pipekit-train defines no data protocol

**Status:** proposed

**Context:** `TrainingLoop` accepts only a `TrainingDataset`, and the backends batch it in three private ways (`BatchSource`, `_eval_pass`, `_validation_batches`) plus `_bayes.materialize`. A dataset's own reader is reached through `build_batch_iter(batch_size, seed)`, which carries no shard and no mode. Grain already provides datasets, loaders, sharding, worker processes and Orbax checkpoints for anyone who wants them. See [`training_data.md`](training_data.md).

**Options:**
- (A) `dataset=` and `val_dataset=` take a `TrainingDataset` or any iterable of `(X, Y)` batches. An iterator with `get_state` and `set_state` is checkpointed through them; one without is resumed by skipping. `build_batch_iter` is removed.
- (B) `Dataset`, `DataLoader` and `DataModule` protocols with a `LoaderSpec` and a Grain loader behind them (version 0.1.0 of the design page). Costs: they re-describe what Grain already offers, and every library has a second contract to implement.

**Decision:** (A) (owner, 2 Dec 2026).

**Consequences:** A Grain pipeline, a generator or a library's own reader trains as it is. The training iterable must not end, and the validation iterable must start again at each `iter()`. The artifact's hash comes from `content_hash()` when the iterable has one.

---

## D23: Grain is not a dependency of pipekit-train

**Status:** proposed

**Context:** Grain is in the `[equinox]` and `[keras]` extras for one function, the shuffle, repeat, batch and shard chain in `BatchSource`. pipekit-train already has a batcher without Grain, `_ArrayBatches`, with a seeded permutation per epoch and a JSON position. Measured: a 4,096-row batch read with one index takes 0.29 ms, and read row by row and stacked without Grain 11.9 ms.

**Options:**
- (A) `_ArrayBatches` becomes the batcher for every indexable `TrainingDataset`, with the process shard added, reading a batch through `rows(indices)` when the dataset has it. Grain leaves the extras and joins the docs dependency group.
- (B) Keep Grain in the backend extras. Costs: every Equinox or Keras user installs it for one chain that pipekit already has a replacement for.

**Decision:** (A) (owner, 2 Dec 2026).

**Consequences:** Tests whose expected values depend on Grain's shuffle order change once. A package depends on Grain only when its own code builds Grain pipelines, and then in the extra of that feature (geopatcher's block reader). The docs show Grain pipelines passed to the loop.

---

## D24: Every backend reads through one internal reader

**Status:** proposed

**Context:** Equinox, Keras and `ValidationStep` each batch the validation set their own way, and `TrainingArtifact.dataset_hash` covers the training set only.

**Options:**
- (A) One internal reader in `backends/_batches.py` with training batches, evaluation batches (in order, last batch smaller) and the whole split. Equinox and Keras read the first two. The NumPyro and BlackJAX backends read the whole split for full-batch algorithms and the training batches for minibatch ones. The hash covers the training and validation sets.
- (B) Keep a reader per backend. Costs: the readers drift, as they have.

**Decision:** (A).

**Consequences:** `_eval_pass`, `_validation_batches` and `_bayes.materialize` are removed. The hashes of saved artifacts with a validation set change once. Minibatch SVI, SG-MCMC and minibatch VI, when built, read the training batches; NUTS, the other BlackJAX MCMC kernels, `HMCECS`, SMC and Pathfinder read the whole split (owner, 2 Dec 2026).

---

## D25: The Equinox optimiser sees the trainable leaves only

**Status:** accepted (owner, 2 Dec 2026)

**Context:** The Equinox backend builds and updates the optimiser state from every `eqx.is_array` leaf, while `eqx.filter_grad` differentiates the floating-point ones. A model with a PRNG-key or integer leaf (gauss_flows's `FFJORD` holds its probes' key) fails at the first step with a pytree-structure error. A leaf frozen by a stopped gradient (`paramax.NonTrainable`) still gets optimiser state, and AdamW's decoupled weight decay moves it: 0.016 in 20 steps in the case measured in [`model_leaves.md`](model_leaves.md). The Keras bridge already partitions with `eqx.is_inexact_array`.

**Options:**
- (A) `EquinoxModelOp(module, trainable=eqx.is_inexact_array)`: an Equinox filter spec (a function on leaves, or a pytree of booleans that is a prefix of the module) that chooses the leaves the optimiser sees.
- (B) The same argument on `TrainingLoop`. Costs: a backend-specific argument on the backend-neutral loop.
- (C) Recognise `paramax.NonTrainable` in pipekit. Costs: a dependency for one wrapper type.

**Decision:** (A) (owner, 2 Dec 2026).

**Consequences:** A model with key or integer leaves trains. A frozen leaf is excluded by the user's filter and gets no optimiser state. Checkpoints keep every array, because the optimiser state holds integer counters.

---

## D26: A PRNG key in a model round-trips as its key data

**Status:** accepted (owner, 2 Dec 2026)

**Context:** `EquinoxModelOp.serialize_weights` and pipekit-jax's `serialize_weights` write leaves with `eqx.tree_serialise_leaves`, which cannot write a typed key. A key that is part of a model (fixed probes, a fixed mask) changes the model's output, so it is part of the weights.

**Options:**
- (A) Write `jax.random.key_data(key)` and rebuild with `jax.random.wrap_key_data` and the skeleton leaf's `key_impl`, in the checkpoint and both weight writers.
- (B) Skip keys and take them from the skeleton. Costs: a skeleton built with another key gives another model.

**Decision:** (A) (owner, 2 Dec 2026).

**Consequences:** The weight signature records the key's implementation. Blobs of models without keys are unchanged.

---

## D27: `EarlyStopping(restore_best=True)` returns the best model

**Status:** accepted (owner, 2 Dec 2026)

**Context:** The Equinox backend returns the model from the last step, up to `patience` evaluations past the best. flowjax's `fit_to_data` and Keras's `EarlyStopping(restore_best_weights=True)` return the best.

**Options:**
- (A) A `restore_best` flag on `EarlyStopping`; the callback keeps a reference to the model at each improvement and the backend returns it through `_common.best_model(callbacks)`.
- (B) A separate `KeepBest(metric)` callback. Costs: two callbacks that track the same metric.

**Decision:** (A) (owner, 2 Dec 2026).

**Consequences:** The artifact's weights and hash are those of the returned model. Backends that do not implement it raise `NotImplementedError` when it is asked for.

---

## D28: `optimizer_config` takes `clip_norm`

**Status:** accepted (owner, 1 Dec 2026: upstream gaps found while moving notebooks to pipekit-train are fixed upstream when they fit its scope)

**Context:** `optimizer_config` builds one optax optimiser by name, so a run cannot clip its gradient. Flows with an ODE layer (gauss_flows's FFJORD notebooks) and latent ODEs train with `optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))`.

**Options:**
- (A) A `clip_norm` key: the shared builder chains `optax.clip_by_global_norm(clip_norm)` before the named optimiser. The config stays a plain dict.
- (B) Accept an `optax.GradientTransformation` in place of the config. Costs: the loop's config is no longer data.

**Decision:** (A).

**Consequences:** Every optax backend (Equinox, NumPyro SVI) reads it; a config without the key builds the same optimiser as before.

---

## Resolved Questions

| Question                            | Resolution                                         |
|-------------------------------------|----------------------------------------------------|
| Backend strategy                    | Adapter pattern, extras-gated (D5)                 |
| Carrier-agnostic surface            | Datasets + Losses as Operators (D2, D4)            |
| Loop primitive                      | StatefulOperator (D3)                              |
| Reproducibility                     | pipekit-experiment.TrainingArtifact (D6)           |
| Train→serve composition             | Trained models are Operators (D7)                  |
| JAX stack                           | Grain + Orbax + Optax (D8)                         |
| User loss interface                 | Per-backend TrainTask Protocol (D9)                |
| Training unit                       | Per-step (D10)                                     |
| Config representation               | Operator.get_config() — YAML for free (D11)        |
| Distributed training                | Delegated to backend (JAX sharding for Equinox)    |
|                                     | — see boundaries.md                                |
| Hyperparameter search               | Deferred to v0.2 sweep.py — see boundaries.md      |

## Open Questions (see boundaries.md)

- Q1: Multi-device sharding for the Equinox adapter.
- Q2: Gradient accumulation (Optax MultiSteps vs trainer-level).
- Q3: Mixed precision (per-backend, no carrier-agnostic API).
- Q4: Stateful layers (`eqx.nn.State` for BatchNorm-like layers).
- Q5: Streaming / online updates as a v0.3 follow-up.

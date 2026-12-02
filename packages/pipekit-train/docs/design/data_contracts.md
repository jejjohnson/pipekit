---
status: proposed
version: 0.1.0
---

# Design: the data contracts (`Dataset`, `DataLoader`, `DataModule`)

pipekit-train has one data contract today, the `TrainingDataset` base class, and every backend reads it in its own way. This page proposes three contracts in `pipekit_train.data`, which each backend reads in the same way. A `Dataset` yields `(input, target)` samples and hashes its contents. A `DataLoader` turns a dataset into batches and can save and restore its position. A `DataModule` holds the datasets of the train, validation and test splits with their batch sizes and per-sample transforms, and builds their loaders. The Grain chain moves behind the loader contract. The Equinox and Keras backends read their training and validation batches only through a `DataModule`, and the NumPyro and BlackJAX backends read from it either the whole split in one batch or the training batches, as their algorithm needs. Libraries such as geotoolz then implement the contracts without importing a backend.

The decisions are D22 to D25 in [`decisions.md`](decisions.md), and the build plan is §10. The Grain facts the design relies on were measured on Grain 0.2.16 with NumPy on CPU, and the NumPyro and BlackJAX facts on NumPyro 0.21.0 and BlackJAX 1.5, with the five scripts listed in §5. Every name marked `proposed` below is new; the names marked `today` were checked on `main` at pipekit-train 0.3.3.

## 1. Motivation

`TrainingDataset` (D2) settled what a dataset is: an `Operator` that yields `(input, target)` pairs, has a `content_hash()` and derives its splits with `with_split()`. Nothing settled what reads it. Three readers grew up instead, each private to a backend or to the loop:

- The training batches go through `BatchSource` in `backends/_batches.py`. It picks one of three paths by duck typing: a `build_batch_iter(batch_size, seed)` method on the dataset, a Grain chain when the dataset has `__len__` and `__getitem__`, and plain iteration otherwise.
- The validation batches of the Equinox backend go through `_eval_pass` in `backends/equinox/_evaluation.py`, which iterates the dataset sample by sample and stacks with `jnp.stack`. The Keras backend has its own `_validation_batches` in `backends/keras/_run.py`, and `ValidationStep` iterates the dataset one sample at a time.
- The NumPyro and BlackJAX backends materialise the dataset with `_bayes.materialize`.

The gaps this leaves are concrete. `build_batch_iter` is the only way for a dataset to bring its own reader, and it receives a batch size and a seed but no process shard and no mode, so geopatcher's `XarrayWindowDataset` finds the shard itself, from JAX, and batches differently from the Grain path on several hosts (§5, F3). A streaming dataset has no saved position, so a resumed run starts reading it again from the first sample (F2). The batch size is a field of `TrainingLoop`, so the validation set cannot have its own batch size. Per-sample preprocessing and augmentation have no place at all. A geoops normaliser or a `RandomFlip` has to be baked into the dataset, where its seed and its configuration stay out of the content hash. Finally, `TrainingArtifact.dataset_hash` covers only the training dataset.

The owner asked on 2 Dec 2026 for proper contracts for the dataset, the data loader and the data module, used by the Grain, Equinox and Keras integrations. The same day, the owner decided that `CatalogDataset` ([#186](https://github.com/jejjohnson/pipekit/issues/186)) belongs in geotoolz, not here. That makes the contracts the seam: pipekit-train owns the contracts and the generic loaders, and geotoolz owns the geospatial datasets that implement them.

## 2. User stories

- **The emulator builder.** A researcher with simulated fields in memory wants shuffled minibatches for training, ordered batches for validation, and the same batches after a restart, without writing a loader.
- **The geotoolz user.** Someone training a cloud mask on windows of a Zarr store wants to normalise each window with a geoops `StandardScaler`, augment it with a geoops `RandomFlip` applied to the image and to the mask alike, and find both operators, with their seeds, in the run's content hash.
- **The library author.** The geopatcher maintainer wants `XarrayWindowDataset` to bring its own block reader through a declared contract. The reader should be told which shard to read and how large the batch is, rather than guessing from JAX.
- **The backend author.** Whoever writes the next backend wants to call one function for training batches and one for validation batches, both NumPy pytrees, and to save one JSON state, without copying the Grain chain.
- **The Bayesian modeller.** Someone fits a NumPyro model to 10⁴ to 10⁶ rows. They want NUTS, or `HMCECS` with its Taylor proxy, on the whole split, and later minibatch SVI, SG-MCMC or minibatch VI on the same data, with the same transforms and the same content hash, without writing a second data path.
- **The preempted job.** A long run on a stream of files is killed. Restarting it from its checkpoint must continue at the next batch of the stream and not at the first.

## 3. Background maths

**Samples and splits.** A dataset of split s is a finite or unbounded sequence of samples, each an input and a target:

```math
\mathcal{D}_ s = \{(\mathbf{x}_ n, \mathbf{y}_ n)\}_ {n=1}^{N_ s}
```

The split s is one of train, val and test. Each of $\mathbf{x}_ n$ and $\mathbf{y}_ n$ is an array or a pytree of arrays, and N_s is unknown for a stream.

**Training batches.** With global batch size B, seed σ and epoch e, the training loader draws a permutation $\pi_ {\sigma, e}$ of the N_train indices and cuts it into batches of B, dropping the remainder, so that a compiled step sees one shape:

```math
\mathcal{B}_ {e, j} = \{\pi_ {\sigma, e}(jB + i)\}_ {i=0}^{B-1}
```

Batch j of epoch e runs over j = 0, 1, … up to $\lfloor N_ {\text{train}} / B \rfloor - 1$.

On P processes, process p reads only the indices congruent to p modulo P and batches B/P of them, so the local batches assemble into a global batch of B. B must be divisible by P.

**Per-sample randomness.** A random transform T, such as a flip, gets its own seed for each sample. The seed is derived from the loader's seed, the epoch and the sample's index, so a sample is augmented differently in each epoch, the same way in two runs, and the same way after a resume:

```math
k_ {e, n} = h(\sigma, e, n)
```

```math
\tilde{\mathbf{x}}_ n = T(\mathbf{x}_ n; k_ {e, n})
```

Here h is a seed-derivation function; Grain's `random_map` provides one (§5, M2). A transform marked as applying to both leaves uses the same $k_ {e, n}$ on the input and on the target, so a flip of an image is the same flip of its mask.

**Minibatch posteriors.** A Bayesian method that reads a minibatch each step replaces the log-likelihood of all N rows with an unbiased estimate from the B rows of the batch, scaled by N/B:

```math
\log p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \log p(\boldsymbol{\theta}) + \frac{N}{B} \sum_ {n \in \mathcal{B}} \log p(\mathbf{y}_ n \mid \mathbf{x}_ n, \boldsymbol{\theta}) + \text{const}
```

Methods that take this estimate, or its gradient, at each step read the training loader: SVI with a subsample plate, the stochastic-gradient samplers (SGLD, SGHMC, SGNHT, CSGLD), Gaussian VI fitted by stochastic gradients, and SVGD. Methods built on the exact log density or its exact gradient need all N rows in memory instead. These are the HMC family, NUTS, MALA, MCLMC and the other MCMC kernels, `HMCECS`, which proposes the subsample indices itself as part of the sampler's state, SMC, which moves every particle against the whole likelihood or a masked part of it, and Pathfinder, which runs L-BFGS on the log density. A control-variate gradient estimator reads both: the full gradient once at a centring point, and a minibatch at each step.

**Validation batches.** The evaluation loader reads the split once, in order, with batches of size B_eval and a shorter last batch. The metric of the split is the per-sample mean, each batch weighted by its size $n_ b$:

```math
m_ {\text{val}} = \frac{\sum_ b n_ b m_ b}{\sum_ b n_ b}
```

That is the weighting `_evaluate` already applies (#122) and that the Keras backend gets from Keras's loss tracker (keras_adapter.md §3).

## 4. Background numerics: the Grain surface used

| Piece | Grain 0.2.16 name | Used for |
|---|---|---|
| Random-access source | `MapDataset.source(ds)`, any object with `__len__` and `__getitem__` | an `IndexableDataset` is a Grain source as it stands |
| Shuffle and epochs | `MapDataset.shuffle(seed)`, `.repeat(num_epochs=None, reseed_each_epoch=True)` | the permutation $\pi_ {\sigma, e}$ |
| Process shard | `MapDataset[p::P]` (slicing) | the shard of process p |
| Deterministic transform | `MapDataset.map(fn)` | `MapSample(op)` |
| Random transform | `MapDataset.random_map(fn, seed=)`, where `fn(sample, rng: np.random.Generator)` | `MapSample(op, random=True)`, with k drawn from `rng` |
| Batching | `.batch(batch_size, drop_remainder=…)`, stacking each leaf of a pytree | training (drop) and evaluation (ragged last) |
| Iteration and position | `.to_iter_dataset()`, `iter(...)`, `DatasetIterator.get_state()` and `.set_state()` | `DataLoader.get_state` and `set_state` |
| Worker processes | `IterDataset.mp_prefetch(grain.MultiprocessingOptions(num_workers=…))` | `LoaderSpec.workers` |

The training chain today is `MapDataset.source → shuffle → repeat → batch → to_iter_dataset`, in `backends/_batches.py`. The design keeps it and adds the shard, the transforms and the workers to it in one place.

## 5. What was measured and what was read

Five scripts, run with Grain 0.2.16, NumPyro 0.21.0, BlackJAX 1.5 and NumPy in the repo's `.venv` on CPU, on a shared VM with a load average near 7. They used toy arrays of 4 to 100,000 rows.

| Check | Result |
|---|---|
| M1. Train chain with a seeded `random_map`, 7 batches read, state saved, 5 more read; a fresh chain restored from the state reads 5 | largest difference 0.0; the state is `{'next_index': 7}`, plain JSON |
| M2. `random_map` after `repeat(2)` on 4 rows: row 0 in epoch 1 against epoch 2, and a rebuilt chain | the two epochs differ; the rebuilt chain gives the same draw |
| M3. Evaluation batches of 70 rows with `batch(32, drop_remainder=False)` | sizes 32, 32 and 6; the last batch equals the hand-stacked rows 64 to 69 |
| M4. Samples whose input is a dict `{"x", "q"}` | batched leaf by leaf: `x` (4, 3), `q` (4, 1) |
| M5. One 4,096-row batch of a 100,000 × 64 float32 array, median of 7 | Grain reading row by row 73.2 ms; one fancy index 0.86 ms |
| M6. The chain of M1 with `mp_prefetch` on 2 worker processes, saved and restored | largest difference 0.0 |
| M7. A NumPyro model with `numpyro.plate("N", 10_000, subsample_size=100)` fed a 100-row batch from outside, its log density at μ = 0 | plate scale 100.0 (N/B); log density −14190.3027 against −14190.3008 computed by hand |
| M8. `HMCECS(NUTS(model), num_blocks=10)` through `backend="numpyro-mcmc"` with `kernel_factory`, on 10,000 draws of 𝒩(1, 1), 300 warm-up and 300 samples | runs; posterior mean of μ 0.9864, sd 0.0636, against the exact 1.0062 and 0.0100 |
| M9. M8 with `proxy=HMCECS.taylor_proxy({"mu": sample mean})` | posterior mean 1.0058, sd 0.0102 |
| M10. `sgld`, `sghmc` and `sgnht` on the data of M8, fed 100-row batches from an outside loader, 6,000 steps | means 1.0063 to 1.0078; sd 0.0101 for `sgld` with `control_variates`, 0.012 to 0.024 without |
| M11. `meanfield_vi.step` given each batch's log density, and `svgd` (200 particles) given the batch, same data | VI mean 1.0157, sd 0.0104; SVGD mean 0.9878, sd 0.0190 |

M5 is why an in-memory dataset keeps a loader of its own (today `ArrayDataset.build_batch_iter`), and why the contract has to let a dataset supply one. On JAX arrays the gap was larger still: reading row by row took 20 s per 4,096-row batch before `ArrayDataset` (pipekit#361).

M7 is why minibatch SVI can read the training loader as it stands: the plate scales a batch from outside correctly. M8 and M9 show that `HMCECS` already runs through `kernel_factory`, that it needs the whole dataset passed to the model, and that without the Taylor proxy its posterior is six times too wide, as NumPyro's documentation warns.

M10 and M11 show that BlackJAX's minibatch algorithms take batches from an outside loader as they stand, so each can read `train_loader`. The exact posterior there has mean 1.0063 and sd 0.0100. Without a control variate the SG-MCMC samplers come out wider than that, by an amount that falls with the step size: `sgld` gave sd 0.0237 at a step size of 10⁻⁵ and 0.0123 at 2 × 10⁻⁶. With `control_variates`, which reads the whole dataset once, `sgld` gave 0.0107 and 0.0101. `sghmc` and `sgnht` move the position by the step size times the momentum, so their step size is in other units than `sgld`'s: at the 10⁻⁵ that suits `sgld`, `sghmc` stayed near its start (mean 0.0376), and at 10⁻³ it gave sd 0.0241 (`sgnht` 0.0186). A backend therefore cannot share one step-size default across the three.

The scripts are `grain_spike.py`, `grain_rows.py`, `hmcecs_spike.py`, `hmcecs_spike_proxy.py` and `blackjax_minibatch.py`. They are not in the repo; the tests of §10 assert the same facts.

Seven findings come from reading the code on `main` and the installed libraries, not from running them:

- **F1. Three evaluation readers.** The Equinox backend's `_eval_pass`, the Keras backend's `_validation_batches` and `ValidationStep` each batch the validation set themselves. The first two batch at `loop.batch_size`; `ValidationStep` does not batch.
- **F2. Streams do not resume.** `BatchSource.get_state()` returns `None` for a streaming dataset, so after a restart the loop reads the stream again from its first sample.
- **F3. Two batch-size meanings on several hosts.** Under a `ShardingSpec`, `BatchSource` gives each of P processes B/P samples, so that the global batch is B. `XarrayWindowDataset.build_batch_iter` takes its shard from `jax.process_index()` and `jax.process_count()`, even when the loop has no `ShardingSpec`, and batches B samples on every host, so its global batch is B × P.
- **F4. The hook carries too little.** `build_batch_iter(batch_size, seed)` has no shard, no mode and no transforms, which is why F3 happens and why a custom reader cannot serve validation.
- **F5. The hash misses part of the data.** `TrainingArtifact.dataset_hash` is `loop.dataset.content_hash()`. The validation set and any preprocessing outside the dataset are not part of it.
- **F6. Where batched Bayesian inference lives.** NumPyro 0.21.0 has minibatch SVI through `numpyro.plate(subsample_size=…)` and batched MCMC through `HMCECS` (marked experimental), and no SMC. BlackJAX 1.5 has two families, split by what each step reads.
  - Its full-batch algorithms take one log density of all the data. They are the MCMC kernels (`hmc`, `nuts`, `dynamic_hmc`, `ghmc`, `rmhmc`, `orbital_hmc`, `mala`, `barker`, `mclmc`, `adjusted_mclmc`, `elliptical_slice`, `mgrad_gaussian` and the random-walk kernels) and their tuners (`window_adaptation`, `low_rank_window_adaptation`, `meads_adaptation`, `chees_adaptation`, `pathfinder_adaptation` and the MCLMC tuners). They also include SMC (`tempered`, `adaptive_tempered`, `persistent_sampling` and its adaptive form, `waste_free`, and `partial_posteriors_path`, which adds rows along the path through a mask) and the VI methods `pathfinder`, `multipathfinder` and `schrodinger_follmer`.
  - Its minibatch algorithms take a batch at each step. The SG-MCMC samplers (`sgld`, `sghmc`, `sgnht`, `csgld`) take it through `step(key, state, minibatch, step_size)`, with a gradient from `grad_estimator`, `logdensity_estimator` or `control_variates`. `meanfield_vi` and `fullrank_vi` take it through their module-level `step`, which takes a new log density at each call, and `svgd` through `step(state, **grad_params)`, which passes the batch to the gradient.
- **F7. What pipekit-train runs of them.** `numpyro-svi` is full-batch; minibatch SVI is a follow-on in [`numpyro_adapter.md`](numpyro_adapter.md). `numpyro-mcmc` takes any kernel through `NumpyroTask.kernel_factory`, so `HMCECS` runs today (M8). The BlackJAX backend runs only `nuts`. It names `hmc`, `mclmc`, `sgld` and `sghmc` as planned and raises `NotImplementedError` for them, and it has no SMC and no VI.

## 6. What it builds on

| Need | Upstream name | State on `main` |
|---|---|---|
| A dataset as an operator, with config, hash and splits | `TrainingDataset`, `Split`, `hash_config` (`pipekit_train.data`) | today |
| Datasets of every kind | `ArrayDataset`, `IterableDataset`, `SimulationDataset`, `CachedDataset` (`pipekit_train.data`) | today; all subclass `TrainingDataset` |
| A dataset over Zarr windows with a block reader | `XarrayWindowDataset` (`geopatcher.integrations.train`, geotoolz) | today, through `build_batch_iter` |
| A dataset over a catalog query | `CatalogDataset` | not built; [#186](https://github.com/jejjohnson/pipekit/issues/186), to move to geotoolz |
| The Grain training chain and its state | `BatchSource`, `_jsonify_grain_state` (`pipekit_train.backends._batches`) | today, but private to the backends |
| Device placement of a batch | `_BatchSource`, `_place_batch`, `ShardingSpec` (`pipekit_train.backends.equinox`) | today |
| Padding of the last evaluation batch | `_pad_batch` and `TrainTask.eval_fn` (D16) | today |
| The Keras read-ahead buffer | `Feed` (`pipekit_train.backends.keras._checkpoint`) | today; reads a `BatchSource` |
| Operators as transforms | `pipekit_ops.Operator`, `Sequential` | today |
| Seeded augmentations | `geoops.augment` (`RandomFlip`, `GaussianNoise`, …), called as `op(x, seed=k)` | today (geotoolz-ops 0.20.1) |
| Deterministic preprocessing | `geoops.normalize` (`StandardScaler`, `MinMaxScaler`, …) | today (geotoolz-ops 0.20.1) |
| The whole dataset for a full-batch fit | `materialize`, `materialize_unpaired`, `model_args` (`pipekit_train.backends._bayes`) | today; iterates the dataset, with no transforms |
| Batched MCMC on the whole dataset | `numpyro.infer.HMCECS` through `NumpyroTask.kernel_factory` | today (NumPyro 0.21.0, M8) |
| Minibatch SVI | `numpyro.plate(name, size, subsample_size=…)` | today in NumPyro (M7); not wired in `numpyro-svi` |
| Full-batch MCMC and its tuning | `blackjax.nuts`, `hmc`, `mala`, `barker`, `mclmc`, `elliptical_slice`, … with `window_adaptation`, `chees_adaptation`, … | today in BlackJAX 1.5; only `nuts` in the backend |
| SMC | `blackjax.smc` (`tempered`, `adaptive_tempered`, `persistent_sampling`, `waste_free`, `partial_posteriors_path`) | today in BlackJAX 1.5; not in the backend |
| Full-batch VI | `blackjax.pathfinder`, `multipathfinder`, `schrodinger_follmer` | today in BlackJAX 1.5; not in the backend |
| SG-MCMC | `blackjax.sgld`, `sghmc`, `sgnht`, `csgld` with `blackjax.sgmcmc.gradients` | today in BlackJAX 1.5 (M10); `sgld` and `sghmc` planned in the backend |
| Minibatch VI | `blackjax.vi.meanfield_vi.step`, `fullrank_vi.step`, `blackjax.svgd` | today in BlackJAX 1.5 (M11); not in the backend |

The gaps, each with its owner:

- **The three contracts, `LoaderSpec`, `make_loader` and the generic loaders.** Owner: pipekit-train, in `pipekit_train.data` (steps 1 and 2).
- **`SplitDataModule` and `TrainingLoop(data=…)`.** Owner: pipekit-train (step 3).
- **The Equinox and Keras backends on the loaders.** Owner: pipekit-train (steps 4 and 5).
- **The NumPyro and BlackJAX backends on `DataModule.full_batch`.** Owner: pipekit-train (step 6).
- **The rest of BlackJAX, and minibatch SVI**, each a later issue in pipekit-train that reads the contracts: the full-batch samplers, SMC and Pathfinder through `full_batch`, and SG-MCMC, minibatch VI and minibatch SVI through `train_loader` (§10).
- **`XarrayWindowDataset.loader(spec)`**, in place of `build_batch_iter`, with the shard and the local batch taken from the spec (F3). Owner: geotoolz, geotoolz-patcher (step 8).
- **`CatalogDataset`** as an `IndexableDataset` in geotoolz, by the owner's decision of 2 Dec 2026. #186 moves to geotoolz, and `datasets.md` points there. Owner: geotoolz (step 8).

What stays local to each backend: turning NumPy batches into its own arrays and placing them on devices (Equinox), the read-ahead `Feed` (Keras), and padding the last evaluation batch for a task with an `eval_fn` (Equinox, D16).

## 7. Decisions

Four choices had real alternatives. Each is a record in [`decisions.md`](decisions.md); this is the summary.

- **D22: the contracts are Protocols, and `TrainingDataset` stays the base class.** The alternative is to keep only the base class and add `DataLoader` and `DataModule` base classes beside it. A Protocol lets a library describe and test its dataset without inheriting, and lets `TrainingLoop` accept any object that has the methods. `TrainingDataset` keeps its `Operator` semantics (D2) and remains the way every built-in dataset, and geotoolz's datasets, implement the contract.
- **D23: one loader factory, configured by a `LoaderSpec`, that yields NumPy batches.** Training and evaluation are two modes of one loader, not two readers (F1). A dataset brings its own reader through `loader(spec)`, which receives the whole spec, the shard and the transforms included, and must honour every field or return `None` (F3, F4). The alternative was to keep `build_batch_iter` and add arguments to it one at a time. All Grain code lives in the loader, so `pipekit_train.data` can be used without JAX, and a new `[grain]` extra lets geotoolz depend on it without the Equinox stack.
- **D24: a `DataModule` holds the splits, the batch sizes and the transforms, and `TrainingLoop` takes it as `data=`.** The `dataset=`, `val_dataset=` and `batch_size=` arguments stay as a shorthand that builds a `SplitDataModule`, so the vardax, kernellib and geonnax notebooks moved on 1 and 2 Dec keep working. The alternative, a data module only and no shorthand, makes the simplest run longer for no gain. `TrainingArtifact.dataset_hash` becomes the module's hash, which covers every split and every transform (F5); the hashes of saved artifacts change once, as they did for D17. Every backend reads the module: Equinox, Keras and the minibatch Bayesian algorithms through its loaders, and the full-batch Bayesian algorithms through `full_batch`, so one data module serves Equinox, NUTS, SMC, SG-MCMC and SVI alike.
- **D25: per-sample transforms are pipekit operators, and random ones run only in training.** A transform is a `pipekit_ops.Operator` wrapped in `MapSample(op, on=…, random=…)`. A random one is called as `op(value, seed=k)` with k derived per sample as in §3, which is exactly how `geoops.augment` operators take a one-off draw. The alternative was callables of the backend's own kind (a Grain `MapTransform`, a Keras preprocessing layer). Those would tie the data to one backend, and their configuration could not go into the content hash.

## 8. API proposal

### 8.1 `Dataset` and `IndexableDataset` (D22)

```python
# Shapes: N_s samples in split s; each sample is (x, y), pytrees of arrays

# today (pipekit-train)
Split = Literal["train", "val", "test"]
# proposed (D22)
Sample = tuple[Any, Any]


# proposed (D22)
@runtime_checkable
class Dataset(Protocol):
    seed: int
    split: Split

    # 𝒟_s = {(xₙ, yₙ)}, in order; may be unbounded
    def __iter__(self) -> Iterator[Sample]: ...

    # sha256 over everything that decides the samples, not their order
    def content_hash(self) -> str: ...

    # the same source restricted to another split, with no overlap
    def with_split(self, split: Split) -> Dataset: ...

    def get_config(self) -> dict[str, Any]: ...


# proposed (D22)
@runtime_checkable
class IndexableDataset(Dataset, Protocol):
    # N_s
    def __len__(self) -> int: ...

    # (xₙ, yₙ); also makes the dataset a Grain random-access source
    def __getitem__(self, index: int) -> Sample: ...
```

`TrainingDataset` implements `Dataset` and is unchanged; `ArrayDataset`, `SimulationDataset` and `CachedDataset` are `IndexableDataset`s. `TrainingLoop` and `ValidationStep` check `isinstance(dataset, Dataset)` in place of `isinstance(dataset, TrainingDataset)`.

### 8.2 `LoaderSpec`, `Shard` and `DataLoader` (D23)

```python
# Shapes: B global batch size; P processes; B_P = B / P local batch size

# proposed (D23)
@dataclass(frozen=True)
class Shard:
    index: int = 0
    count: int = 1


# proposed (D23)
@dataclass(frozen=True)
class LoaderSpec:
    # B, the global batch
    batch_size: int
    # σ, the shuffle and transform seed
    seed: int = 0
    # "train": shuffled, repeated, remainder dropped; "eval": one ordered pass
    mode: Literal["train", "eval"] = "train"
    shard: Shard = Shard()
    transforms: tuple[MapSample, ...] = ()
    # Grain worker processes; 0 reads in the calling process
    workers: int = 0


# proposed (D23)
@runtime_checkable
class DataLoader(Protocol):
    spec: LoaderSpec
    # ⌈N_s / B⌉ in eval mode when N_s is known; None in train mode
    num_batches: int | None

    # (X, Y) with leaves (B_P, ...); in eval mode the last batch may be shorter
    def __iter__(self) -> Iterator[Sample]: ...

    # JSON-safe position, saved with each checkpoint
    def get_state(self) -> dict[str, Any]: ...

    def set_state(self, state: dict[str, Any]) -> None: ...
```

A batch is a pair of NumPy pytrees on the host. The loader does not know about devices.

### 8.3 `make_loader` and the generic loaders (D23)

```python
# proposed (D23)
def make_loader(dataset: Dataset, spec: LoaderSpec) -> DataLoader:
    # a dataset's own reader first; it honours the whole spec or declines
    own = getattr(dataset, "loader", None)
    custom = own(spec) if own is not None else None
    if custom is not None:
        return custom
    if isinstance(dataset, IndexableDataset):
        return GrainLoader(dataset, spec)
    return StreamLoader(dataset, spec)
```

`GrainLoader` holds every Grain call in the package, imported lazily. Its train mode is the chain of today with the shard, the transforms and the workers added:

```python
# Shapes: N samples; B global batch; P processes; B_P = B / P

# proposed (D23), inside GrainLoader
# today (grain)
# (x, y) of index n
chain = grain.MapDataset.source(dataset)
# today (grain)
# indices n ≡ p (mod P)
chain = chain[spec.shard.index :: spec.shard.count]
# today (grain)
# π_σ,e, every epoch reshuffled
chain = chain.shuffle(seed=spec.seed).repeat(num_epochs=None)
for transform in spec.transforms:
    # proposed (D25): chain.map, or chain.random_map(…, seed=σ) when random
    # x̃ₙ = T(xₙ; k_e,n), with k drawn from Grain's per-sample generator
    chain = transform.apply_to(chain, seed=spec.seed)
# proposed (D23): B_P = B / P
batch_rows = local_batch_size(spec)
# today (grain)
# → leaves (B_P, ...), remainder dropped
chain = chain.batch(batch_rows, drop_remainder=True)
# proposed (D23): .mp_prefetch(MultiprocessingOptions(num_workers=…)) when workers > 0
batches = with_workers(chain.to_iter_dataset(), spec.workers)
# today (grain)
iterator = iter(batches)
```

In eval mode the shuffle and the repeat are left out, random transforms are skipped, and the batch keeps its remainder. `StreamLoader` iterates a `Dataset` without random access on one process and stacks samples leaf by leaf. Its state is the number of batches read in the current pass and the pass number; `set_state` reads and discards that many batches, so a deterministic stream resumes where it stopped (F2). `ArrayDataset.loader(spec)` replaces `ArrayDataset.build_batch_iter`: it keeps the one-fancy-index batches of M5, and serves both modes and shards.

`build_batch_iter` and `BatchSource` are removed, without a deprecation window. Their two users are `ArrayDataset` and geopatcher's `XarrayWindowDataset`.

### 8.4 `MapSample`, the per-sample transform (D25)

```python
# proposed (D25)
class MapSample(Operator):
    """Apply an operator to one leaf of each sample, or to both.

    Args:
        op: A pipekit operator. A random one takes a ``seed=`` keyword.
        on: ``"input"``, ``"target"`` or ``"both"``.
        random: True for an augmentation: it runs in train mode only, and
            each sample gets the seed k = h(σ, e, n); with ``on="both"`` the
            input and the target get the same k.
    """
```

Its `get_config()` records the operator's config, so a transform is part of the data module's hash. The last transform of a chain must return arrays or pytrees of arrays. A `GeoArray` is already one for batching, since it implements `__array__`.

### 8.5 `DataModule` and `SplitDataModule` (D24)

```python
# proposed (D24)
@runtime_checkable
class DataModule(Protocol):
    train: Dataset
    val: Dataset | None
    test: Dataset | None

    # one-off work before any loader is built (download, fill a cache); idempotent
    def prepare(self) -> None: ...

    def train_loader(self, *, seed: int, shard: Shard = Shard()) -> DataLoader: ...

    # None when the split is absent
    def eval_loader(
        self, split: Split = "val", *, shard: Shard = Shard()
    ) -> DataLoader | None: ...

    # (X, Y) of the whole split, leaves (N_s, ...): one eval pass, concatenated
    def full_batch(self, split: Split = "train") -> Sample: ...

    # sha256 over each split's content_hash, the transforms and the batch sizes
    def content_hash(self) -> str: ...
```

```python
# proposed (D24)
class SplitDataModule(Operator):
    def __init__(
        self,
        train: Dataset,
        val: Dataset | None = None,
        test: Dataset | None = None,
        *,
        batch_size: int = 32,
        eval_batch_size: int | None = None,
        transforms: tuple[MapSample, ...] = (),
        workers: int = 0,
    ) -> None: ...

    @classmethod
    def from_splits(cls, dataset: Dataset, **kwargs: Any) -> SplitDataModule:
        """``train``, ``val`` and ``test`` from ``dataset.with_split``."""
```

The loaders are built by `make_loader`. `eval_batch_size` defaults to `batch_size`. `full_batch` reads one evaluation pass of the split and concatenates its batches, so a full-batch fit gets the module's deterministic transforms and never its random ones, and a stream of unknown length works too. `SplitDataModule` is an `Operator` that is iterated through its loaders and never called, as `TrainingDataset` is.

### 8.6 `TrainingLoop` and the backends (D24)

`TrainingLoop` gains `data: DataModule | None`. When it is `None`, the loop builds `SplitDataModule(dataset, val_dataset, batch_size=batch_size)`. Passing `data` together with `dataset`, `val_dataset` or `batch_size` raises `ValueError`. `loop.data` is always set, and the backends read only it. `TrainingArtifact.dataset_hash` and `get_config()["dataset_hash"]` become `loop.data.content_hash()`.

The Equinox backend before and after:

```python
# Today:
# today (pipekit-train)
train_iter = _BatchSource(loop.dataset, loop.batch_size, loop.seed, sharding=sharding)
# today (pipekit-train)
metrics = _evaluate(model, loop.val_dataset, loop.batch_size, task, eval_key)
# After:
# proposed (D23)
shard = Shard(jax.process_index(), jax.process_count()) if sharding else Shard()
# proposed (D24)
loader = loop.data.train_loader(seed=loop.seed, shard=shard)
# proposed (D23), the conversion and placement that _BatchSource does today
batch = to_device(next(batches), sharding)
# proposed (D24)
metrics = _evaluate(model, loop.data.eval_loader("val"), task, eval_key)
```

`_evaluate` keeps its size weighting and its padding for an `eval_fn` (D16); `_eval_pass` is removed. The Keras backend passes `loop.data.train_loader(seed=loop.seed)` to its `Feed`. For validation it passes a generator that iterates `loop.data.eval_loader("val")` again at each validation, with `validation_steps=num_batches`; `_validation_batches` is removed. Both backends save `loader.get_state()` with each checkpoint and restore it with `set_state`, as they do with the Grain state today. The NumPyro and BlackJAX backends call `loop.data.full_batch("train")` and `full_batch("val")` in place of `_bayes.materialize`; `model_args` keeps its split between supervised and unsupervised models. That covers NUTS, any kernel given through `kernel_factory` (`HMCECS` among them, which subsamples inside the model from the full array), full-batch SVI, and every full-batch BlackJAX algorithm of F6. A minibatch algorithm reads `loop.data.train_loader(seed=loop.seed)` instead, as the Equinox backend does, and takes N from the length of the training split (§10). Which of the two an algorithm reads is fixed in the backend by the algorithm, not chosen by the user; a control-variate estimator reads both.

## 9. Example API usage

### 9.1 Arrays in memory

```python
import numpy as np
import pipekit_train as pt

# Shapes: N = 512 training rows; N_val = 128 validation rows; D_x = 3; D_y = 1

# user
# (N, D_x), (N, D_y), (N_val, D_x), (N_val, D_y)
inputs, targets, val_inputs, val_targets = simulate_pairs(seed=0)

# proposed (D24)
data = pt.SplitDataModule(
    # today (pipekit-train)
    pt.ArrayDataset(inputs, targets),
    # today (pipekit-train)
    val=pt.ArrayDataset(val_inputs, val_targets, split="val"),
    batch_size=32,
    eval_batch_size=128,
)

# today* (pipekit-train), with data= proposed (D24)
loop = pt.TrainingLoop(
    model_op, data=data, loss=pt.MSE(), max_steps=2_000, eval_every_n_steps=200
)
# today (pipekit-train)
trained_model_op, artifact = loop()
```

The shorthand `pt.TrainingLoop(model_op, dataset=…, val_dataset=…, batch_size=32, …)` builds the same module, except that the validation batch size is 32.

### 9.2 Windows of a Zarr store, with geoops transforms

```python
import geoops as gz
import pipekit_train as pt
import xarray as xr
from geopatcher.integrations.train import XarrayWindowDataset

# Shapes: N_C = 4 input bands; H = W = 256 pixels; B = 16 windows per batch

# not pinned (xarray)
scene_store = xr.open_zarr("scenes.zarr", chunks=None)
# today* (geopatcher), with loader(spec) proposed (step 8)
windows = XarrayWindowDataset(
    {"input": scene_store[["b2", "b3", "b4", "b8"]], "target": scene_store[["mask"]]},
    stencils=window_stencils,
    store_version=scene_store.attrs["version"],
)

# proposed (D25)
transforms = (
    # today* (geoops)
    # x̃ = (x − μ_c) / s_c per band c
    pt.MapSample(gz.normalize.StandardScaler(mean=band_mean, std=band_std), on="input"),
    # today (geoops)
    # the same flip of image and mask: one k_e,n for both leaves
    pt.MapSample(gz.augment.RandomFlip(p_horizontal=0.5, p_vertical=0.5), on="both", random=True),
)

# proposed (D24)
data = pt.SplitDataModule.from_splits(windows, batch_size=16, transforms=transforms, workers=4)
```

The data module's hash covers the store version, the stencils, the scaler's statistics and the flip's probabilities, and the flips are the same in every run with the same seed. The window dataset's block reader receives the transforms in its spec and applies them in its own Grain chain.

### 9.3 A dataset that brings its own reader

```python
# Shapes: N rows; B global batch; P processes

# user
class ShardedFiles(pt.TrainingDataset):
    def loader(self, spec: pt.LoaderSpec) -> pt.DataLoader | None:
        # proposed (D23): honour the whole spec or decline
        if spec.transforms:
            return None
        # user
        # files f with f ≡ p (mod P), B / P samples each step
        return FileBlockLoader(self.files, spec)
```

Declining is always correct: `make_loader` then falls back to Grain or to the stream reader.

## 10. Plan

Eight steps. Steps 1 to 7 are pipekit-train PRs, stacked in this order, under a new epic in pipekit. Step 8 is in geotoolz and needs the pipekit-train release that contains steps 1 to 6.

1. **feat(train): the data contracts and `LoaderSpec`.** `Dataset`, `IndexableDataset`, `DataLoader`, `Shard`, `LoaderSpec`, `MapSample` and `make_loader` in `pipekit_train.data`. Test: every built-in dataset passes `isinstance(…, Dataset)`, and `make_loader` picks the dataset's own reader, Grain or the stream reader.
2. **feat(train): `GrainLoader` and `StreamLoader`, and a `[grain]` extra.** Train and eval modes, shards, transforms and workers; the stream reader's position. Test: the facts of §5 (exact resume with transforms and with workers, ragged eval batches, pytree samples), and a stream that resumes at the next batch.
3. **feat(train): `SplitDataModule` and `TrainingLoop(data=…)`.** The shorthand, the conflict check, and `dataset_hash` from the module. Test: the shorthand and an explicit module train to the same weights, and the hash changes when a transform or the validation set changes.
4. **refactor(train): the Equinox backend reads the data module.** Training and validation through the loaders; `_BatchSource` shrinks to the device placement, and `_eval_pass` goes. Test: the Equinox tests pass with their expected values unchanged, sharded ones included.
5. **refactor(train): the Keras backend reads the data module.** `Feed` over the training loader, validation over the evaluation loader; `_validation_batches` goes. Test: the Keras tests pass with their expected values unchanged, resume included.
6. **refactor(train): the NumPyro and BlackJAX backends read `full_batch`.** `_bayes.materialize` goes; `model_args` reads the data module. Test: the NumPyro and BlackJAX tests pass with their expected values unchanged, a transform in the module reaches the model, and `HMCECS` with a Taylor proxy runs through `kernel_factory` (M9).
7. **docs(train): the data contracts.** `datasets.md`, `api/adapters.md`, the README, the quickstart and one notebook move to `data=`; the `CatalogDataset` section of `datasets.md` points at geotoolz; `ArrayDataset.build_batch_iter` and `BatchSource` are gone from the docs.
8. **geotoolz: the window dataset on the contracts.** `XarrayWindowDataset.loader(spec)` replaces `build_batch_iter`; the block reader takes its shard and its local batch from the spec, which fixes F3, and applies the spec's transforms. The `[train]` extra depends on `pipekit-train[grain]`. #186 moves to geotoolz as `CatalogDataset`, an `IndexableDataset` whose `preprocess` stays the inference operator.

Downstream users of `TrainingLoop(dataset=…)` (vardax, kernellib, geonnax, plumax, the geostack notebooks) need no change, because the shorthand stays.

Later, each an issue once the eight land, and each a reader of the contracts rather than a new data path:

- **Minibatch SVI.** `numpyro-svi` with a model whose likelihood sits in a subsample plate reads `train_loader` and runs one SVI step per batch; M7 shows the plate scales an outside batch correctly. It replaces the follow-on in [`numpyro_adapter.md`](numpyro_adapter.md).
- **BlackJAX full-batch samplers.** The kernels of F6 beyond `nuts` (`hmc`, `dynamic_hmc`, `ghmc`, `mala`, `barker`, `mclmc`, `adjusted_mclmc`, `elliptical_slice`, `mgrad_gaussian`, the random walks) and their tuners, all on `full_batch`. They differ from NUTS only in the kernel and the tuner, so one issue adds them behind the existing `sampler=` argument and replaces the `NotImplementedError` for `hmc` and `mclmc`.
- **BlackJAX SMC.** `tempered`, `adaptive_tempered`, `persistent_sampling` and `waste_free` read `full_batch`. `partial_posteriors_path` reads it too and moves its mask over the rows, so it needs no loader either.
- **BlackJAX Pathfinder.** `pathfinder` and `multipathfinder` read `full_batch`, as an approximation of their own and as the initialiser that `pathfinder_adaptation` uses.
- **SG-MCMC.** `sgld`, `sghmc`, `sgnht` and `csgld` in the BlackJAX backend read `train_loader` and take one sampler step per batch, with the estimator given N from the module (M10). `control_variates` also reads `full_batch` once, for the full gradient at its centring point. It replaces the `NotImplementedError` for `sgld` and `sghmc`.
- **Minibatch VI.** `meanfield_vi` and `fullrank_vi`, given each batch's log density scaled by N/B through their module-level `step`, and `svgd`, given the batch through `step(state, minibatch=…)`, read `train_loader` (M11).
- **`HMCECS` documentation.** A worked example of `kernel_factory` with the Taylor proxy, since without it the posterior is six times too wide (M8).

## 11. Resolved questions

The owner agreed with each recommendation on 2 Dec 2026, and asked for question 3 to cover batched Bayesian inference.

1. **`ValidationStep`.** It scores a model operator sample by sample (F1), and #154 asks whether it should exist at all. Resolved: it stays on `Dataset` iteration until #154 is settled.
2. **The stream reader's resume.** Reading and discarding n batches is exact only for a stream that yields the same samples in the same order on every pass, and it costs a re-read. Resolved: `StreamLoader` resumes by re-reading, and its docstring states the condition.
3. **The Bayesian backends.** Resolved: they read the data module too, in two ways (F6, F7), and the owner asked for both of BlackJAX's families to be covered, not SMC alone. Algorithms that need every row in memory (NUTS and the other BlackJAX MCMC kernels, `HMCECS`, full-batch SVI, SMC, Pathfinder) call `full_batch`; step 6 moves today's NUTS and NumPyro paths onto it. Algorithms that take a minibatch each step (minibatch SVI, SG-MCMC, minibatch Gaussian VI, SVGD) read `train_loader`. Each of the rest is a later issue (§10).
4. **Where the seed lives.** Resolved: the shuffle seed stays on `TrainingLoop` (`loop.seed`) and is passed to `train_loader`, so that `HyperSweep` can vary it per trial, and it stays out of `dataset_hash`.
5. **Test split.** Resolved: `TrainingLoop` never reads `test`. It is in the module so that an evaluation recipe in pipekit-evaluate reads the same split, with the same transforms, as the run that trained the model.

## 12. References

**Grain.**

- Dataset API (`MapDataset`, `IterDataset`, `random_map`, `mp_prefetch`): <https://google-grain.readthedocs.io/en/latest/tutorials/dataset_basic_tutorial.html>
- `DataLoader` guide, the older API that D8 named: <https://google-grain.readthedocs.io/en/latest/tutorials/data_loader_tutorial.html>
- Source, for `DatasetIterator.get_state` and `set_state`: <https://github.com/google/grain>

**NumPyro and BlackJAX.**

- NumPyro MCMC kernels, `HMCECS` among them: <https://num.pyro.ai/en/stable/mcmc.html>
- NumPyro primitives, `plate` with `subsample_size` and `subsample`: <https://num.pyro.ai/en/stable/primitives.html>
- Dang, Quiroz, Kohn, Tran and Villani (2019), Hamiltonian Monte Carlo with energy conserving subsampling, the method of `HMCECS`; cited in its docstring.
- BlackJAX, the `mcmc`, `adaptation`, `smc`, `sgmcmc` and `vi` modules: <https://github.com/blackjax-devs/blackjax>

**Prior art for the data-module shape.**

- PyTorch Lightning `LightningDataModule` (`prepare_data`, `setup`, `train_dataloader`, `val_dataloader`): <https://lightning.ai/docs/pytorch/stable/data/datamodule.html>

**pipekit.**

- [`api/datasets.md`](api/datasets.md): the datasets of Layer 0.
- [`keras_adapter.md`](keras_adapter.md): the shared batch pipeline (§6) and the read-ahead `Feed`.
- [`numpyro_adapter.md`](numpyro_adapter.md) and [`blackjax_adapter.md`](blackjax_adapter.md): the full-batch v1 backends and their planned minibatch follow-ons.
- [`decisions.md`](decisions.md): D2 (datasets are operators), D8 (Grain, Orbax, Optax), D10 (per-step), D12 (sharding), D16 (padded evaluation), D17 (areas), and D22 to D25 (this page).
- geotoolz `packages/geotoolz-patcher/src/geopatcher/integrations/train.py`: `XarrayWindowDataset` and its block reader.
- geotoolz `packages/geotoolz-ops/src/geoops/augment/_src/operators.py`: the per-call `seed=` convention that `MapSample(random=True)` relies on.

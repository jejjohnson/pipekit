---
status: proposed
version: 0.2.0
---

# Design: what pipekit-train reads (batches from any iterable)

pipekit-train reads its data in three private ways today, and two of its backend extras install Grain to do it. This page proposes that the training loop read batches from any iterable, that pipekit-train ship one small batcher of its own for the datasets it defines, and that Grain leave the package's dependencies for its docs and examples. It adds no dataset, loader or data-module protocol, because Grain already provides those for anyone who wants them, and a Grain pipeline is an iterable of batches like any other. It also fixes five defects that the survey found (F1 to F5), each filed as its own issue.

The first version of this page (0.1.0) proposed `Dataset`, `DataLoader` and `DataModule` protocols, a `LoaderSpec` and a Grain loader behind them. In review the owner judged that this re-describes Grain, and that Grain should be a dependency of the docs and examples only (2 Dec 2026). D22 to D24 in [`decisions.md`](decisions.md) record the replacement.

## 1. Motivation

The loop turns a dataset into batches in three places:

- `BatchSource` (`backends/_batches.py`) reads training batches for the Equinox and Keras backends. It tries the dataset's own `build_batch_iter`, then a Grain chain for an indexable dataset, then plain iteration for a stream.
- `_eval_pass` (Equinox) and `_validation_batches` (Keras) each batch the validation set themselves.
- `_bayes.materialize` reads the whole dataset for the NumPyro and BlackJAX backends.

Grain appears only in the second step of `BatchSource`: shuffle, repeat, batch and shard an indexable dataset. pipekit-train already has a batcher that does the same without Grain, `_ArrayBatches`, which `ArrayDataset` uses for speed. So Grain is a dependency of the `[equinox]` and `[keras]` extras for one function, and a user who builds a Grain pipeline of their own cannot pass it to the loop, because the loop accepts only a `TrainingDataset`.

## 2. User stories

- **The emulator builder.** A researcher with simulated fields in memory wants shuffled minibatches for training, ordered batches for validation, and the same batches after a restart, with `pip install pipekit-train[equinox]` and nothing else.
- **The Grain user.** Someone already has a Grain pipeline with worker processes and per-sample augmentations from `geoops.augment`. They want to pass it to `TrainingLoop` as it is, and have the loop save and restore its position in the checkpoint.
- **The window-dataset user.** Someone trains on windows of a Zarr store through geopatcher's block reader on several hosts. They want each host to read its own shard and a global batch of the size they asked for.
- **The Bayesian modeller.** Someone fits a NumPyro model with NUTS, or with minibatch SVI, on the same data as an Equinox run, with the same validation set and the same content hash.

## 3. Background maths

**The built-in batcher.** For a dataset of N rows, batch size B and P processes, epoch e uses the permutation $\pi_ e$ drawn from the seed and e. Process p reads the rows $\pi_ e(p), \pi_ e(p + P), \ldots$, and its batch b is the next $B/P$ of them, so the P local batches assemble into a global batch of B. An epoch has $\lfloor N/B \rfloor$ batches; the remainder is dropped so every batch has the same shape. The position is the pair (e, b), which is plain JSON. This is `_ArrayBatches` today, with the process shard added.

**Evaluation.** Validation reads the rows in order, in batches of B, with a smaller last batch, and weights each batch's mean metric by its size, so the result is the mean over the whole split.

**Minibatch posteriors.** A Bayesian method that reads a minibatch each step replaces the log-likelihood of all N rows with an unbiased estimate from the B rows of the batch, scaled by N/B:

```math
\log p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \log p(\boldsymbol{\theta}) + \frac{N}{B} \sum_ {n \in \mathcal{B}} \log p(\mathbf{y}_ n \mid \mathbf{x}_ n, \boldsymbol{\theta}) + \text{const}
```

Methods that take this estimate, or its gradient, at each step read training batches: SVI with a subsample plate, the stochastic-gradient samplers (SGLD, SGHMC, SGNHT, CSGLD), Gaussian VI fitted by stochastic gradients, and SVGD. Methods built on the exact log density or its exact gradient read the whole split: the HMC family, NUTS, MALA, MCLMC and the other MCMC kernels, `HMCECS` (which proposes its subsample indices itself), SMC and Pathfinder. A control-variate gradient estimator reads both.

## 4. What was measured and what was read

Scripts run with Grain 0.2.16, NumPyro 0.21.0, BlackJAX 1.5 and NumPy in the repo's `.venv` on CPU, on toy data of at most 100,000 rows.

| Check | Result |
|---|---|
| M1. A 4,096-row batch of a 100,000 × 64 float32 array, median of 7 | one fancy index 0.29 ms; `ArrayDataset` read row by row and stacked, without Grain, 11.9 ms; Grain reading row by row 66 ms; Grain over shuffled indices with one fancy index per batch 61 ms; a Grain dataset whose element is a whole batch 0.53 ms |
| M2. That last Grain dataset, one batch read, state saved, restored into a fresh iterator | the next batch is identical; the state is `{'next_index': 1}` |
| M3. What Grain 0.2.16 offers | `RandomAccessDataSource`; `MapDataset` with `shuffle`, `random_map`, `batch`, `filter`, `slice`; sharding by slicing (`ds[1::3]` gives 1, 4, 7); `grain.checkpoint` (`CheckpointHandler`, `CheckpointSave`, `CheckpointRestore`) for Orbax |
| M4. A NumPyro model with `numpyro.plate("N", 10_000, subsample_size=100)` fed a 100-row batch from outside | plate scale 100.0 (N/B); log density at μ = 0 matches the hand computation to float32 rounding |
| M5. `HMCECS(NUTS(model), num_blocks=10)` through `backend="numpyro-mcmc"` with `kernel_factory`, on 10,000 draws of 𝒩(1, 1) | runs; posterior sd of μ 0.0636 without a proxy and 0.0102 with `taylor_proxy`, against the exact 0.0100 |
| M6. `sgld`, `sghmc` and `sgnht` on the data of M5, fed 100-row batches from an outside loader, 6,000 steps | sd 0.0101 for `sgld` with `control_variates`, 0.012 to 0.024 without; `sghmc` and `sgnht` need a step size near 10⁻³ where `sgld` takes 10⁻⁵ |
| M7. `meanfield_vi.step` given each batch's log density, and `svgd` (200 particles) given the batch | VI sd 0.0104; SVGD sd 0.0190 |

M1 and M2 are why the built-in batcher reads a batch with one index when the dataset can (`rows(indices)`), and why a Grain user gets the same speed by making each element a batch. M4 to M7 show that the Bayesian methods that read minibatches take batches from an outside iterable as they stand.

Five defects come from reading the code on `main` (pipekit-train 0.3.3), each now an issue:

- **F1. Three evaluation readers** ([#365](https://github.com/jejjohnson/pipekit/issues/365)). `_eval_pass` (Equinox, `backends/equinox/_evaluation.py`), `_validation_batches` (Keras, `backends/keras/_run.py`) and `ValidationStep` each read the validation set their own way.
- **F2. Streams do not resume** ([#366](https://github.com/jejjohnson/pipekit/issues/366)). `BatchSource.get_state()` returns `None` for a streaming dataset, so after a restart the loop reads the stream again from its first sample.
- **F3. geopatcher's block reader takes its shard from JAX** ([geotoolz#848](https://github.com/jejjohnson/geotoolz/issues/848)). `XarrayWindowDataset.build_batch_iter` shards by `jax.process_index()` and `jax.process_count()` even when the run has no `ShardingSpec`, and batches B samples on every host, so its global batch is B × P where `BatchSource` gives B.
- **F4. The `build_batch_iter` hook carries too little** ([#367](https://github.com/jejjohnson/pipekit/issues/367)). It receives a batch size and a seed, but no shard and no mode, which is how F3 happens, and why a dataset's own reader cannot serve validation.
- **F5. The artifact's hash misses the validation set** ([#368](https://github.com/jejjohnson/pipekit/issues/368)). `TrainingArtifact.dataset_hash` is `loop.dataset.content_hash()` (`loop/_loop.py`).

## 5. What it builds on

| Need | Upstream name | State on `main` |
|---|---|---|
| A dataset with config, hash and splits | `TrainingDataset`, `Split`, `hash_config` | today |
| Seeded epochs and a JSON position, without Grain | `_ArrayBatches` (`data/_datasets.py`) | today, for `ArrayDataset` only |
| A batch read with one index | `ArrayDataset.rows(indices)` | today |
| A position saved with each checkpoint | `get_state` / `set_state` on the iterator, written by each backend | today, for `BatchSource` |
| Device placement and padding of the last evaluation batch | `_place_batch`, `ShardingSpec`, `_pad_batch` (Equinox) | today |
| Pipelines with workers, per-sample randomness and Orbax checkpoints | Grain 0.2.16 (M3) | not a dependency after D23; used in the docs |
| The whole dataset for a full-batch fit | `_bayes.materialize` | today; reads the training set only |

## 6. Decisions

- **D22: the loop reads iterables of batches, and pipekit-train defines no data protocol.** `dataset=` and `val_dataset=` take a `TrainingDataset`, which pipekit-train batches, or any iterable of `(X, Y)` batches, which it reads as given. An iterator with `get_state()` and `set_state()` is saved and restored with the checkpoint, as Grain's iterators are; one without them is resumed by reading it again from the start and skipping the batches already trained on (F2). `build_batch_iter` is removed (F4): a dataset with a reader of its own passes that reader as its iterable. The rejected alternative is version 0.1.0 of this page.
- **D23: Grain is not a dependency of pipekit-train.** It leaves the `[equinox]` and `[keras]` extras and joins the docs dependency group. `_ArrayBatches` becomes the batcher for every indexable `TrainingDataset`, with the process shard of §3 added. It reads a batch through the dataset's `rows(indices)` when the dataset has one and row by row otherwise. A library whose own feature is built on Grain, such as geopatcher's block reader, lists it in the extra of that feature.
- **D24: every backend reads through one internal reader.** It has training batches, evaluation batches (in order, last batch smaller) and the whole split (one evaluation pass, concatenated). Equinox and Keras use the first two (F1). The NumPyro and BlackJAX backends use the whole split for their full-batch algorithms and the training batches for their minibatch ones (§3). `TrainingArtifact.dataset_hash` covers the training and validation sets (F5).

## 7. API proposal

The public surface changes in one place: what `dataset=` and `val_dataset=` accept.

```python
# today
TrainingLoop(model, ArrayDataset(x, y), val_dataset=ArrayDataset(xv, yv), loss=loss, batch_size=64)

# proposed (D22): any iterable of (X, Y) batches; batch_size is not used
TrainingLoop(model, train_batches, val_dataset=val_batches, loss=loss)
```

The training iterable must yield batches without end (a Grain pipeline with `.repeat()`), and the validation iterable must start again at each `iter()`, as a Grain dataset does and a generator does not. The loop takes the content hash from the iterable's `content_hash()` when it has one, and records none otherwise. The internal reader, in `backends/_batches.py`:

```python
# Shapes: N rows; B global batch; P processes; X (B/P, ...) per process

# proposed (D23): _ArrayBatches generalised; state {"epoch", "batch"}
def train_batches(dataset, batch_size: int, seed: int, shard: tuple[int, int]) -> Iterator[Batch]: ...

# proposed (D24): rows in order, last batch smaller
def eval_batches(dataset, batch_size: int) -> Iterator[Batch]: ...

# proposed (D24): one eval pass, concatenated; leaves (N, ...)
def whole_split(dataset) -> Batch: ...
```

## 8. Example API usage

### 8.1 Arrays in memory, without Grain

```python
import pipekit_train as pt

# today; reads through the built-in batcher (D23), one index per batch
data = pt.ArrayDataset(x, y)
val_data = pt.ArrayDataset(x_val, y_val)
loop = pt.TrainingLoop(model, data, val_dataset=val_data, loss=loss, batch_size=64, max_steps=2_000)
```

### 8.2 A Grain pipeline with geoops augmentations (docs)

```python
import geoops as gz
import grain
import numpy as np
import pipekit_train as pt

flip = gz.augment.RandomFlip(p_horizontal=0.5, p_vertical=0.5)

def augment(sample, rng: np.random.Generator):
    x, y = sample
    k = int(rng.integers(2**31))
    # the same flip of image and mask: one seed for both
    return flip(x, seed=k), flip(y, seed=k)

train = (
    grain.MapDataset.source(scenes)          # any RandomAccessDataSource
    .shuffle(seed=0)
    .repeat()
    .random_map(augment, seed=0)
    .batch(16, drop_remainder=True)
    .to_iter_dataset()
    .mp_prefetch()
)
val = grain.MapDataset.source(val_scenes).batch(16).to_iter_dataset()

loop = pt.TrainingLoop(model, train, val_dataset=val, loss=loss, max_steps=10_000)
```

### 8.3 geopatcher's block reader on several hosts

```python
import jax
import pipekit_train as pt
from geopatcher.integrations.train import XarrayWindowDataset

windows = XarrayWindowDataset({"input": inputs, "target": targets}, stencils, store_version=version, block_reader=True)
# proposed (F3): the shard is an argument; batch_size is global, B/P per host
batches = windows.block_batches(batch_size=64, seed=0, shard=(jax.process_index(), jax.process_count()))
loop = pt.TrainingLoop(model, batches, val_dataset=windows.with_split("val"), loss=loss, max_steps=50_000)
```

## 9. Plan

Each step is one PR against pipekit-train, except step 6.

1. **refactor(train): the built-in batcher, and Grain out of the extras (D23).** `_ArrayBatches` generalised to every indexable dataset with the process shard; `BatchSource`'s Grain chain and the Grain state helpers go; Grain moves to the docs group. Test: a dataset read on two processes gives disjoint local batches of B/2 that cover each epoch once, and a run resumed from its checkpoint matches an uninterrupted one. The expected values of tests that depend on Grain's shuffle order change once.
2. **feat(train): iterables of batches for `dataset=` and `val_dataset=` (D22).** Resume through `get_state` and `set_state`, or by skipping; `build_batch_iter` removed. Closes #366 and #367. Test: a Grain pipeline and a plain generator train, and both resume to the uninterrupted run's weights.
3. **refactor(train): one evaluation reader for Equinox and Keras (D24).** `_eval_pass` and `_validation_batches` go. Closes #365. Test: both backends give the size-weighted validation mean on 70 rows in batches of 32.
4. **refactor(train): the Bayesian backends read the whole split, and the hash covers validation (D24).** `_bayes.materialize` goes. Closes #368. Test: the NumPyro and BlackJAX tests pass unchanged, and the hash changes when only the validation set changes.
5. **docs(train): Grain recipes.** Workers, per-sample augmentations with geoops, sharding by slicing, and one element per batch for arrays (M1), in the docs, with Grain in the docs group.
6. **geotoolz: the block reader takes its shard (F3).** `block_batches(batch_size, seed, shard)` with a global batch, in place of `build_batch_iter`; geopatcher's `[train]` extra lists Grain itself. Tracked in [geotoolz#848](https://github.com/jejjohnson/geotoolz/issues/848).

Later, each a reader of the same internal reader: minibatch SVI (M4); the BlackJAX full-batch samplers beyond NUTS, SMC and Pathfinder on the whole split; SG-MCMC (M6) and minibatch VI (M7) on training batches; an `HMCECS` example with the Taylor proxy (M5).

## 10. Resolved questions

1. **New protocols.** None (owner, 2 Dec 2026). Grain provides datasets and loaders for those who want them.
2. **Grain as a dependency.** The docs and examples only (owner, 2 Dec 2026). A package depends on Grain only when its own code builds Grain pipelines, and then in the extra of that feature.
3. **`ValidationStep`.** It stays on dataset iteration until #154 is settled.
4. **A stream's resume.** Skipping n batches is exact only for an iterable that yields the same batches in the same order on every pass; the docstring says so, and an iterator with `get_state` avoids the re-read.
5. **The Bayesian backends.** They read the same internal reader in two ways (§3): the whole split for full-batch algorithms, training batches for minibatch ones, covering both of BlackJAX's families (owner, 2 Dec 2026).
6. **Where the seed lives.** On `TrainingLoop`, out of the hash, so that `HyperSweep` can vary it per trial.

## 11. References

**Grain.**

- Dataset API (`MapDataset`, `IterDataset`, `random_map`, `mp_prefetch`): <https://google-grain.readthedocs.io/en/latest/tutorials/dataset_basic_tutorial.html>
- Source, for `DatasetIterator.get_state`, `set_state` and `grain.checkpoint`: <https://github.com/google/grain>

**NumPyro and BlackJAX.**

- NumPyro MCMC kernels, `HMCECS` among them: <https://num.pyro.ai/en/stable/mcmc.html>
- NumPyro primitives, `plate` with `subsample_size`: <https://num.pyro.ai/en/stable/primitives.html>
- Dang, Quiroz, Kohn, Tran and Villani (2019), Hamiltonian Monte Carlo with energy conserving subsampling, the method of `HMCECS`; cited in its docstring.
- BlackJAX, the `mcmc`, `adaptation`, `smc`, `sgmcmc` and `vi` modules: <https://github.com/blackjax-devs/blackjax>

**Related pages.**

- [`numpyro_adapter.md`](numpyro_adapter.md) and [`blackjax_adapter.md`](blackjax_adapter.md): the full-batch v1 backends and their planned minibatch follow-ons.
- [`keras_adapter.md`](keras_adapter.md): the Keras backend's `Feed`, which reads the training batches.

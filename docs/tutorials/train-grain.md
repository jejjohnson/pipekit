# Tutorial — Feed pipekit-train from a Grain pipeline

`TrainingLoop` reads a `TrainingDataset`, which it shuffles and batches itself, or any iterable of `(input, target)` batches, which it reads as given. A [Grain](https://github.com/google/grain) pipeline is such an iterable, so everything Grain does (worker processes, per-sample random augmentations, filtering, mixing sources) is available without pipekit-train depending on Grain. This page shows the patterns, on toy data that trains on a CPU in seconds.

**Prerequisites:** Grain is not installed by any pipekit-train extra; add it yourself.

```bash
uv add 'pipekit-train[equinox]' grain
```

## Setup

```python
import tempfile

import equinox as eqx
import grain
import jax
import numpy as np
from pipekit_train import MSE, ArrayDataset, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

rng = np.random.default_rng(0)
x = rng.uniform(-1.0, 1.0, size=(2_048, 1)).astype(np.float32)  # (N, 1) float32
y = (2.0 * x + 1.0).astype(np.float32)  # (N, 1) float32
samples = list(zip(x, y, strict=True))  # N pairs of ((1,), (1,))


def fit(dataset, *, max_steps=300, checkpoint_dir=None):
    """Train a small MLP on `dataset` with batches of 64."""
    return TrainingLoop(
        model_op=EquinoxModelOp(eqx.nn.MLP(1, 1, 32, 2, key=jax.random.key(0))),
        dataset=dataset,
        loss=MSE(),
        optimizer_config={"name": "adam", "lr": 1e-2},
        batch_size=64,
        max_steps=max_steps,
        checkpoint_dir=checkpoint_dir,
        backend="equinox",
    ).run()
```

## 1. When you need Grain, and when you don't

Arrays already in memory need no Grain. An `ArrayDataset` is read by pipekit-train's own batcher: each epoch it draws a permutation from the seed, reads each batch with one fancy index per array, and saves its position as `{"epoch", "batch"}` in the checkpoint.

```python
trained, artifact = fit(ArrayDataset(x, y))
print(artifact.backend_info["final_metrics"])
# {'mse': 3e-05} (rounded)
```

Reach for Grain when the data needs work per sample that the batcher does not do: random augmentations, decoding in worker processes, filtering, or interleaving several sources.

## 2. A pipeline as the dataset, and resuming it

Build the pipeline, make it repeat without end (the loop stops at `max_steps`), batch it, and pass the `IterDataset` itself, not an iterator of it: the loop calls `iter()` on it when it starts and again when it resumes.

```python
def pipeline(seed=0):
    return (
        grain.MapDataset.source(samples)  # any sequence, or a RandomAccessDataSource
        .shuffle(seed=seed)
        .repeat()  # without end; the loop stops at max_steps
        .batch(64, drop_remainder=True)  # stacks each leaf: ((64, 1), (64, 1))
        .to_iter_dataset()
    )


trained, artifact = fit(pipeline())
print(artifact.backend_info["final_metrics"])
# {'mse': 2e-05} (rounded)
```

A Grain iterator has `get_state()` and `set_state()`, so the loop saves its position with each checkpoint and restores it on resume. A run stopped at step 150 and resumed ends with the same weights as one that ran 300 steps straight:

```python
def weights(trained):
    return jax.tree.leaves(eqx.filter(trained.module, eqx.is_array))


with tempfile.TemporaryDirectory() as directory:
    straight, _ = fit(pipeline(), max_steps=300)
    fit(pipeline(), max_steps=150, checkpoint_dir=directory)  # stops at step 150
    resumed, _ = fit(pipeline(), max_steps=300, checkpoint_dir=directory)  # 150 more

print(all(np.array_equal(a, b) for a, b in zip(weights(straight), weights(resumed))))
# True
```

The batch size is the pipeline's: `TrainingLoop(batch_size=…)` is not used for an iterable of batches. Pass a validation pipeline as `val_dataset=` the same way, without `.repeat()`, so each evaluation is one pass.

## 3. Per-sample augmentations with geoops

`random_map` gives each sample its own random generator, derived from the pipeline's seed and the sample's position, so augmentations are reproducible and resume with the pipeline. With geoops' `RandomFlip`, one seed drawn per sample flips an image and its mask the same way:

```python
import geoops as gz

flip = gz.augment.RandomFlip(p_horizontal=0.5, p_vertical=0.5)
images = rng.normal(size=(32, 3, 16, 16)).astype(np.float32)  # (N, C, H, W)
masks = (images[:, :1] > 0).astype(np.float32)  # (N, 1, H, W)
scenes = list(zip(images, masks, strict=True))


def augment(sample, rng: np.random.Generator):
    image, mask = sample
    k = int(rng.integers(2**31))
    # one seed for both: the image and its mask flip the same way
    return flip(image, seed=k), flip(mask, seed=k)


train = (
    grain.MapDataset.source(scenes)
    .shuffle(seed=0)
    .repeat()
    .random_map(augment, seed=0)
    .batch(8, drop_remainder=True)  # ((8, 3, 16, 16), (8, 1, 16, 16))
    .to_iter_dataset()
)
image_batch, mask_batch = next(iter(train))
print(np.array_equal(mask_batch, (image_batch[:, :1] > 0).astype(np.float32)))
# True: every mask still matches its flipped image
```

geoops comes from [geotoolz](https://github.com/jejjohnson/geotoolz) (`geotoolz-ops`); any function of `(sample, rng)` works in its place.

## 4. Arrays without a row-by-row read

`.batch()` collects B samples one call at a time. For arrays in memory, make each element of the pipeline a whole batch instead, read with one fancy index, and let Grain shuffle the order of the batches:

```python
class ShuffledBatches:
    """Batch b of one shuffle of the rows: one fancy index per batch."""

    def __init__(self, x, y, batch_size, seed=0):
        self.x, self.y, self.batch_size = x, y, batch_size
        self.order = np.random.default_rng(seed).permutation(len(x))

    def __len__(self):
        return len(self.x) // self.batch_size

    def __getitem__(self, b):
        rows = self.order[b * self.batch_size : (b + 1) * self.batch_size]
        return self.x[rows], self.y[rows]  # ((64, 1), (64, 1))


batches = (
    grain.MapDataset.source(ShuffledBatches(x, y, 64))
    .shuffle(seed=0)  # the order of the batches, new each epoch
    .repeat()
    .to_iter_dataset()
)
it = iter(batches)
next(it)
print(it.get_state())
# {'next_index': 1}
```

The rows that share a batch stay together across epochs; only the order of the batches changes. If that matters, an `ArrayDataset` draws a new permutation of the rows every epoch and is simpler still. Use this pattern when the batches go on through further Grain steps.

## 5. Several processes

Give each process a disjoint slice of the source and batch B/P samples on each, so the P local batches make a global batch of B, as pipekit-train's own batcher does:

```python
index, count = jax.process_index(), jax.process_count()  # (0, 1) on one process
local = (
    grain.MapDataset.source(samples)[index::count]  # this process's rows
    .shuffle(seed=0)
    .repeat()
    .batch(64 // count, drop_remainder=True)  # B/P each: a global batch of B
    .to_iter_dataset()
)
print([leaf.shape for leaf in next(iter(local))])
# [(64, 1), (64, 1)]
```

Slicing with a step splits the rows evenly: `MapDataset.source(range(10))[p::2]` gives `0, 2, 4, 6, 8` to process 0 and `1, 3, 5, 7, 9` to process 1.

The local batches become one global batch only when the loop knows the device mesh. Pass a data-parallel `ShardingSpec`: the Equinox backend then assembles each step's global batch from the processes' local ones and keeps one model, replicated on every device. Without it, each process trains its own model on its own rows.

```python
from jax.sharding import Mesh, PartitionSpec
from pipekit_train.backends.equinox import ShardingSpec

spec = ShardingSpec(
    mesh=Mesh(np.array(jax.devices()), axis_names=("data",)),  # every device, all processes
    model_pspec=PartitionSpec(),  # the model is replicated
    data_pspec=PartitionSpec("data"),  # the global batch is split along its leading axis
)
trained, artifact = TrainingLoop(
    model_op=EquinoxModelOp(eqx.nn.MLP(1, 1, 32, 2, key=jax.random.key(0))),
    dataset=local,
    loss=MSE(),
    optimizer_config={"name": "adam", "lr": 1e-2},
    max_steps=300,
    sharding=spec,
    backend="equinox",
).run()
print(artifact.backend_info["final_metrics"])
# {'mse': 2e-05} (rounded)
```

Run the same script on every process, after `jax.distributed.initialize()`.

## 6. Worker processes

`mp_prefetch` runs the pipeline's per-sample work in worker processes and keeps batches ready ahead of the training step:

```python
if __name__ == "__main__":
    prefetched = pipeline().mp_prefetch(grain.MultiprocessingOptions(num_workers=2))
    trained, artifact = fit(prefetched)
    print(artifact.backend_info["final_metrics"])
    # {'mse': 2e-05} (rounded)
```

The workers start by importing the main module again, so in a script put the training under `if __name__ == "__main__":`, as above, and keep the pipeline's functions at module level, where the workers can find them.

If the work before the batch is SciPy or NumPy code that you already have as pipekit operators, you can run it ahead of the training without Grain: see [Prepare batches with SciPy](../notebooks/pipekit_train_scipy_batches.ipynb).

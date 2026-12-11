"""The datasets a training run reads.

`TrainingDataset` is the base, `IterableDataset` streams, `SimulationDataset` draws from
a simulator, `CachedDataset` keeps what another dataset produced and `MixtureDataset`
draws from several indexable datasets with fixed probabilities. `Split` names a
split, and `hash_config` is the content hash of a dataset's configuration.
"""

from __future__ import annotations

from pipekit_train.data._datasets import (
    ArrayDataset,
    CachedDataset,
    IterableDataset,
    MixtureDataset,
    SimulationDataset,
    Split,
    TrainingDataset,
    hash_config,
)


__all__ = [
    "ArrayDataset",
    "CachedDataset",
    "IterableDataset",
    "MixtureDataset",
    "SimulationDataset",
    "Split",
    "TrainingDataset",
    "hash_config",
]

"""pipekit-experiment — experiment tracking and content-addressed model registry.

The boundary between pipekit pipelines and external orchestration
tools (DVC, Hydra, Metaflow, …). Two pieces:

- **Protocols** (`protocols`): `ExperimentTracker`, `MetricWriter`,
  `ModelRegistry`, `TagStore` — runtime-checkable seams that tool
  integrations satisfy structurally.
- **Run records** (`run`): `Run`, `RunMetrics`, `RunArtifacts`.
- **Model registry** (`registry`): `LocalModelRegistry` (always
  available); `S3ModelRegistry` (behind ``[s3]`` extra, fsspec-backed);
  `FileTagStore`, their default `TagStore`; `HashMismatchError` when
  stored content no longer matches its hash.
- **Artifacts** (`artifacts`): `TrainingArtifact`, `InferenceArtifact`.
- **Provenance** (`provenance`): `provenance`, the package versions and git commit
  of a run.
- **Writers** (`writers`): `JSONLWriter` and `FanoutWriter`, `MetricWriter`
  implementations.
- **Steps** (`steps`): `StepStore`, numbered checkpoints that a crash cannot corrupt.

Bridges to other tools live under `pipekit_experiment.bridges.<tool>`,
as in pipekit-array, and are gated behind their tool's optional extra:

- `bridges.dvc.DVCDatasetVersioning` — ``[dvc]``.
- `bridges.hydra.HydraConfigLoader` — ``[hydra]``.
- `bridges.metaflow.MetaflowStepAdapter` — ``[metaflow]``.
- `bridges.mlflow.MLflowTracker` — ``[mlflow]``.

See master plan Report 12.
"""

from pipekit_experiment.artifacts import InferenceArtifact, TrainingArtifact
from pipekit_experiment.protocols import (
    ExperimentTracker,
    MetricWriter,
    ModelRegistry,
    TagStore,
)
from pipekit_experiment.provenance import provenance
from pipekit_experiment.registry import (
    FileTagStore,
    HashMismatchError,
    LocalModelRegistry,
    S3ModelRegistry,
)
from pipekit_experiment.run import Run, RunArtifacts, RunMetrics
from pipekit_experiment.steps import StepStore
from pipekit_experiment.writers import FanoutWriter, JSONLWriter


__all__ = [
    "ExperimentTracker",
    "FanoutWriter",
    "FileTagStore",
    "HashMismatchError",
    "InferenceArtifact",
    "JSONLWriter",
    "LocalModelRegistry",
    "MetricWriter",
    "ModelRegistry",
    "Run",
    "RunArtifacts",
    "RunMetrics",
    "S3ModelRegistry",
    "StepStore",
    "TagStore",
    "TrainingArtifact",
    "provenance",
]

__version__ = "0.2.4"  # x-release-please-version

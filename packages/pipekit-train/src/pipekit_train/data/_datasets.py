"""Layer 0 — training datasets.

Carrier-agnostic dataset operators that yield ``(input, target)``
pairs and provide a stable content hash.

Classes in this module:

- `TrainingDataset` — abstract `Operator` base. Defines the
  ``__iter__`` + ``content_hash`` + ``with_split`` contract.
- `IterableDataset` — generic escape hatch wrapping any iterable
  with an explicit content hash. Streaming, no random access.
- `SimulationDataset` — wraps a ``pipekit_cycle.ForwardModel`` + a
  prior operator to generate ``(params, simulator_output)`` pairs.
  Supports both single-step emulation and trajectory rollouts.
- `CachedDataset` — disk/fsspec-backed cache (zarr in v0.1).
- `MixtureDataset` — an indexable draw from several datasets with fixed
  probabilities, whose content hash names the parts, the weights and the seed.

See ``docs/design/api/datasets.md``.
"""

from __future__ import annotations

import copy
import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, ClassVar, Literal, cast

from pipekit_ops import CarryState, Operator
from pipekit_ops.saving import sha256_hex, stable_json, stable_repr

from pipekit_train._signatures import accepts_keyword


Split = Literal["train", "val", "test"]


def hash_config(*parts: Any) -> str:
    """sha256 over ``parts``, each stable-JSON-encoded and NUL-terminated.

    The shared content-hash framing for `TrainingDataset.content_hash`
    implementations (used by `SimulationDataset`, `CachedDataset`, and
    geotoolz-patcher's `geopatcher.integrations.train.XarrayWindowDataset`).
    """
    chunks: list[bytes | str] = []
    for p in parts:
        chunks += [stable_json(p), b"\x00"]
    return sha256_hex(*chunks)


def _component_identity(component: Any) -> dict[str, Any] | None:
    """Return the class and config that identify a simulation component.

    Args:
        component: A forward model, cycle or observation operator, or ``None``.

    Returns:
        ``None`` for no component. Otherwise its class name and its
        ``get_config()``, with a config of ``None`` if it has no such method.
    """
    if component is None:
        return None
    get_config = getattr(component, "get_config", None)
    return {
        "class": type(component).__qualname__,
        "config": _content_key(get_config()) if callable(get_config) else None,
    }


def _content_key(value: Any) -> Any:
    """Return a JSON-safe key that covers all of ``value``'s content.

    ``repr`` truncates large arrays and rounds floats, so two different states
    could share a hash and then a cache. Arrays are keyed by their bytes instead.

    Args:
        value: A carry state, or any value held in one.

    Returns:
        Nested dicts and lists, with a digest for each array and ``stable_repr``
        for anything else.
    """
    if isinstance(value, CarryState):
        fields = _content_key(value.to_dict())
        return {"class": type(value).__qualname__, "fields": fields}
    if isinstance(value, dict):
        return {str(key): _content_key(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_content_key(item) for item in value]
    is_array = hasattr(value, "shape") and hasattr(value, "dtype")
    if is_array and callable(getattr(value, "tobytes", None)):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": sha256_hex(value.tobytes()),
        }
    return stable_repr(value)


class TrainingDataset(Operator):
    """Abstract base — yields ``(input, target)`` pairs.

    Subclasses implement ``__iter__`` and ``content_hash``. The base
    provides:

    - `pipekit_ops.Operator` semantics — get_config / dumps / loads.
    - `with_split` for deterministic train/val/test split derivation.
    - A default ``content_hash`` over ``(type, get_config())`` that
      subclasses can extend or override.

    The training surface is the **iterator**, not ``_apply``. Calling
    a `TrainingDataset` like ``dataset()`` is undefined and raises
    ``TypeError`` — datasets compose into `TrainingLoop` via the
    ``dataset=`` constructor argument, not via `Sequential`.

    Attributes:
        seed: PRNG seed used by sampling subclasses. Default ``0``.
        split: ``"train"`` (default), ``"val"``, or ``"test"``.
    """

    # Datasets serialise their config but the data source typically
    # references external state (catalog URI, forward model with closures).
    # Mark the class so YAML loaders can decide policy per subclass.
    forbid_in_yaml: ClassVar[bool] = False

    def __init__(self, seed: int = 0, split: Split = "train") -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(
                f"split must be one of 'train', 'val', 'test'; got {split!r}."
            )
        self.seed = int(seed)
        self.split = split

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        raise NotImplementedError(
            f"{type(self).__name__} must implement __iter__ to yield "
            "(input, target) pairs."
        )

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{type(self).__name__} is iterated, not called. Use "
            "`for x, y in dataset:` or pass it to `TrainingLoop(dataset=...)`."
        )

    def content_hash(self) -> str:
        """Stable identifier for this dataset's contents.

        Default folds ``(type, get_config())`` into a sha256. Subclasses
        with external state (catalog URIs, forward-model signatures)
        override to fold those in as well.
        """
        return hash_config(type(self).__qualname__, self.get_config())

    def with_split(self, split: Split) -> TrainingDataset:
        """Return a shallow clone of this dataset with a different split.

        Same ``seed``; only the split label changes. Subclasses that
        carry mutable state should override.
        """
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone.split = split
        return clone


class IterableDataset(TrainingDataset):
    """Generic escape hatch — wrap any iterable as a `TrainingDataset`.

    Useful when the data source doesn't fit the catalog / simulation
    patterns: an existing PyTorch dataset, a generator over remote
    files, a user-built sequence of synthetic batches.

    Args:
        source: Either an iterable of ``(input, target)`` pairs, or a
            zero-arg callable returning such an iterable (callable form
            is required when the iterable is single-pass — the trainer
            needs to iterate multiple epochs).
        content_hash: User-supplied content hash. Required, because we
            can't introspect ``source`` deterministically.
        seed: PRNG seed (unused by the base wrapper; surfaced for
            consistency with sampling subclasses).
        split: ``"train"`` (default), ``"val"``, or ``"test"``. The
            base wrapper does NOT partition; it's the user's
            responsibility to pass a split-specific source.

    Because the source is an opaque user closure, this class sets
    ``forbid_in_yaml = True`` — the YAML round-trip is debug-only.

    Training note: an IterableDataset is not indexable, so the training
    loop reads it in order and batches it as it goes, instead of shuffling
    it with the built-in batcher.
    """

    forbid_in_yaml: ClassVar[bool] = True
    __config_mixin_auto__ = False

    def __init__(
        self,
        source: Iterable[tuple[Any, Any]] | Callable[[], Iterable[tuple[Any, Any]]],
        content_hash: str,
        seed: int = 0,
        split: Split = "train",
    ) -> None:
        super().__init__(seed=seed, split=split)
        if not (callable(source) or hasattr(source, "__iter__")):
            raise TypeError(
                "IterableDataset.source must be an iterable or a zero-arg "
                f"callable returning one; got {type(source).__name__}."
            )
        if not isinstance(content_hash, str) or not content_hash:
            raise ValueError(
                "IterableDataset.content_hash must be a non-empty string — "
                "the framework can't derive a hash for opaque iterables."
            )
        self.source = source
        self._content_hash = content_hash

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        # ty can't narrow the union; cast both branches via Any.
        raw_source = cast(Any, self.source)
        source = raw_source() if callable(raw_source) else raw_source
        yield from source

    def content_hash(self) -> str:
        return hash_config(
            "IterableDataset",
            {"hash": self._content_hash, "seed": self.seed, "split": self.split},
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "content_hash": self._content_hash,
            "seed": self.seed,
            "split": self.split,
        }


def _leaves(tree: Any) -> list[Any]:
    """The array leaves of ``tree``: itself when it is an array, else its leaves."""
    if hasattr(tree, "shape"):
        return [tree]
    import jax  # a pytree of arrays that is not one array means JAX is installed

    return jax.tree.leaves(tree)


def _take(tree: Any, index: int) -> Any:
    """Row ``index`` of every leaf of ``tree``."""
    if hasattr(tree, "shape"):
        return tree[index]
    import jax

    return jax.tree.map(lambda leaf: leaf[index], tree)


class ArrayDataset(TrainingDataset):
    """In-memory samples as a dataset: row n of ``inputs`` and of ``targets``.

        D = {(xₙ, yₙ)}ₙ₌₁ᴺ,   xₙ = inputs[n],   yₙ = targets[n]

    The dataset for arrays already in memory: a table of features, a set of
    simulated fields, or one trajectory (N = 1) for a full-batch parameter fit.
    Each of ``inputs`` and ``targets`` is an array or any pytree of arrays (a
    tuple, a dict, an ``eqx.Module``) whose leaves share the leading axis N.
    The training loop draws its shuffled batches with one index per array
    (through `rows`), not one Python call per row, and its content hash
    is taken from the array bytes.

    Args:
        inputs: The inputs, leaves of shape ``(N, ...)``.
        targets: The targets, leaves of shape ``(N, ...)``.
        seed: PRNG seed (kept for the common dataset interface).
        split: ``"train"`` (default), ``"val"`` or ``"test"``. The dataset does
            not partition; pass the rows of one split.

    Raises:
        ValueError: If ``inputs`` and ``targets`` have no leaves, or their leaves
            disagree on N.

    Examples:
        >>> import numpy as np
        >>> from pipekit_train import ArrayDataset
        >>> ds = ArrayDataset(np.arange(6.0).reshape(3, 2), np.arange(3.0))
        >>> len(ds), ds[1]
        (3, (array([2., 3.]), np.float64(1.0)))
        >>> same = ArrayDataset(np.arange(6.0).reshape(3, 2), np.arange(3.0))
        >>> ds.content_hash() == same.content_hash()
        True
    """

    forbid_in_yaml: ClassVar[bool] = True
    __config_mixin_auto__ = False

    def __init__(
        self,
        inputs: Any,
        targets: Any,
        seed: int = 0,
        split: Split = "train",
    ) -> None:
        super().__init__(seed=seed, split=split)
        leaves = _leaves(inputs) + _leaves(targets)
        if not leaves:
            raise ValueError(
                "ArrayDataset needs at least one array in inputs or targets."
            )
        sizes = {int(leaf.shape[0]) for leaf in leaves}
        if len(sizes) != 1:
            raise ValueError(
                "ArrayDataset: every leaf of inputs and targets must share the "
                f"leading axis N; got sizes {sorted(sizes)}."
            )
        self.inputs = inputs
        self.targets = targets
        self._n = sizes.pop()

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        return _take(self.inputs, index), _take(self.targets, index)

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        for index in range(self._n):
            yield self[index]

    def rows(self, indices: Any) -> tuple[Any, Any]:
        """The rows at ``indices`` of the inputs and of the targets, as one batch."""
        return _take(self.inputs, indices), _take(self.targets, indices)

    def content_hash(self) -> str:
        import numpy as np

        def digest(tree: Any) -> list[str]:
            return [
                f"{leaf.shape}|{leaf.dtype}|"
                + sha256_hex(np.ascontiguousarray(np.asarray(leaf)).tobytes())
                for leaf in _leaves(tree)
            ]

        return hash_config(
            "ArrayDataset",
            {
                "inputs": digest(self.inputs),
                "targets": digest(self.targets),
                "seed": self.seed,
                "split": self.split,
            },
        )

    def get_config(self) -> dict[str, Any]:
        return {"n_samples": self._n, "seed": self.seed, "split": self.split}


class MixtureDataset(TrainingDataset):
    """An indexable mixture: each item comes from one of several datasets.

        cᵢ ~ Categorical(w),   jᵢ ~ U{0, …, |D_cᵢ| - 1},   item i = D_cᵢ[jᵢ]

    Item ``i`` is a pure function of ``(seed, split, i)``: both draws come from
    ``numpy.random.Generator(PCG64(SeedSequence([seed, split_id, i])))``, so the
    same index gives the same item in every process and after a restart. The
    training loop's batcher therefore shuffles, shards and resumes a mixture
    exactly as it does an `ArrayDataset`, and `content_hash` names the parts,
    the weights, the length and the seed, so the run's artifact records what it
    trained on. For streaming sources use a Grain pipeline instead.

    Args:
        parts: The datasets D₁, …, D_K. Each needs ``len``, ``getitem``,
            ``content_hash()`` and ``with_split``.
        weights: One weight per part, finite and non-negative with a positive
            sum. They are normalised once. A zero weight keeps a part in the
            record and never draws from it.
        n_samples: The length N of the mixture, chosen by the caller.
        seed: Non-negative seed k₀ of the draws.
        split: ``"train"`` (default), ``"val"`` or ``"test"``. It enters the
            draws and the hash; `with_split` also moves every part.

    Raises:
        TypeError: If a part has no ``content_hash()``.
        ValueError: If ``parts`` is empty, ``weights`` do not match it or are
            not finite, non-negative and positive in sum, ``n_samples`` is
            negative, ``seed`` is negative, or a part with positive weight is
            empty.

    Examples:
        >>> import numpy as np
        >>> from pipekit_train import ArrayDataset, MixtureDataset
        >>> a = ArrayDataset(np.zeros(4), np.zeros(4))
        >>> b = ArrayDataset(np.ones(4), np.ones(4))
        >>> mix = MixtureDataset([a, b], weights=[0.5, 0.5], n_samples=10, seed=1)
        >>> len(mix), mix.source_of(0) == mix.source_of(0)
        (10, True)
    """

    forbid_in_yaml: ClassVar[bool] = True
    __config_mixin_auto__ = False
    _SPLIT_IDS: ClassVar[dict[str, int]] = {"train": 0, "val": 1, "test": 2}

    def __init__(
        self,
        parts: Sequence[TrainingDataset],
        weights: Sequence[float],
        n_samples: int,
        seed: int = 0,
        split: Split = "train",
    ) -> None:
        super().__init__(seed=seed, split=split)
        import numpy as np

        parts = tuple(parts)
        if not parts:
            raise ValueError("MixtureDataset needs at least one part.")
        for k, part in enumerate(parts):
            if not callable(getattr(part, "content_hash", None)):
                raise TypeError(
                    f"MixtureDataset part {k} ({type(part).__name__}) has no "
                    "content_hash(), so the mixture could not claim a hash."
                )
        w = np.asarray(list(weights), dtype=np.float64)
        if w.shape != (len(parts),):
            raise ValueError(
                f"MixtureDataset: got {w.size} weights for {len(parts)} parts."
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0) or not w.max() > 0:
            raise ValueError(
                "MixtureDataset weights must be finite and non-negative with a "
                f"positive sum; got {list(map(float, w))}."
            )
        if int(n_samples) < 0:
            raise ValueError(f"n_samples must be non-negative; got {n_samples}.")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative; got {seed}.")
        for k, part in enumerate(parts):
            if w[k] > 0 and len(cast(Any, part)) == 0:
                raise ValueError(
                    f"MixtureDataset part {k} ({type(part).__name__}) is empty "
                    "but has a positive weight."
                )
        # Scale by the maximum first so a sum of huge finite weights cannot overflow.
        w = w / w.max()
        self.parts = parts
        self.weights = tuple(float(x) for x in w / w.sum())
        self.n_samples = int(n_samples)
        self._cum = np.cumsum(np.asarray(self.weights))
        self._last = int(np.flatnonzero(w > 0)[-1])

    def __len__(self) -> int:
        return self.n_samples

    def source_of(self, i: int) -> tuple[int, int]:
        """The part and the index within it that item ``i`` is drawn from.

        Args:
            i: An item index in ``[-N, N)``.

        Returns:
            ``(part index, index within the part)``.

        Raises:
            IndexError: If ``i`` is out of range.
        """
        import numpy as np

        i = int(i)
        if i < 0:
            i += self.n_samples
        if not 0 <= i < self.n_samples:
            raise IndexError(i)
        seq = np.random.SeedSequence([self.seed, self._SPLIT_IDS[self.split], i])
        rng = np.random.Generator(np.random.PCG64(seq))
        k = min(int(np.searchsorted(self._cum, rng.random(), side="right")), self._last)
        j = int(rng.integers(len(cast(Any, self.parts[k]))))
        return k, j

    def __getitem__(self, i: int) -> tuple[Any, Any]:
        k, j = self.source_of(i)
        return cast(Any, self.parts[k])[j]

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        for i in range(self.n_samples):
            yield self[i]

    def content_hash(self) -> str:
        """Hash of the parts' hashes, the weights, ``n_samples``, seed and split."""
        return hash_config(
            "MixtureDataset",
            [part.content_hash() for part in self.parts],
            list(self.weights),
            self.n_samples,
            self.seed,
            self.split,
        )

    def with_split(self, split: Split) -> MixtureDataset:
        """The mixture of each part's ``with_split(split)``, with the same weights."""
        return MixtureDataset(
            [part.with_split(split) for part in self.parts],
            self.weights,
            self.n_samples,
            seed=self.seed,
            split=split,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "n_samples": self.n_samples,
            "seed": self.seed,
            "split": self.split,
        }


class SimulationDataset(TrainingDataset):
    """Yields ``(parameters, simulator_output)`` pairs.

    Used for emulator training and amortized inference. The dataset
    samples a prior, evaluates the forward model (single step or
    trajectory), and optionally pushes the output through an
    observation operator (for SBI where the network learns to invert
    *observations*, not raw model states).

    Args:
        forward_model: Anything satisfying
            ``pipekit_cycle.ForwardModel`` — exposes ``step(state, dt)``
            and ``dt``. Workspace-internal package; resolves through the
            ``[cycle]`` extra at runtime.
        prior: `Operator` returning a parameter sample. It is called with
            ``seed=`` if its signature accepts that, and with no arguments
            otherwise; the choice is made once, at construction. Observation
            noise drawn inside the prior is seeded by this call.
        n_samples: Total samples per epoch.
        cycle: Optional ``pipekit_cycle.Cycle`` for trajectory rollouts.
            When ``None``, the dataset emits single-step pairs. A stateful
            cycle is called as ``cycle(params, state)``, and the dataset
            keeps the carrier it returns; any other operator as
            ``cycle(params)``.
        obs_op: Optional ``pipekit_cycle.ObservationOperator``. When
            set, the output is passed through it before yielding
            (used for SBI training where the target is observed-space
            outputs rather than latent state).
        seed: PRNG seed for the prior. Each sample uses
            ``seed + split_offset + i`` so splits don't overlap.
        split: ``"train"``, ``"val"``, or ``"test"``. Partitions the
            seed space (80/10/10 by default).
        cycle_state: Initial carry state for a stateful ``cycle``, such as a
            ``pipekit_cycle.DAState``. Defaults to a new ``CarryState``. Each
            item gets its own deep copy, so samples don't depend on the order
            they're read in. Part of the content hash when set.
        simulator_version: Label for the simulator's behaviour, such as
            ``"qg-v2"``. Change it whenever the simulator changes in a way its
            config can't show, because a Python function can't be hashed
            reliably.
        invert: ``False`` yields ``(params, output)``, for training an emulator.
            ``True`` yields ``(output, params)``, for training an amortized
            posterior that maps an observation to parameters. Part of the
            content hash when set, because the two orders must not share a cache.

    The content hash covers the class and ``get_config()`` of the forward
    model, cycle and observation operator, the forward model's
    ``state_signature`` and ``dt``, the prior config, ``n_samples``, ``seed``,
    ``split``, ``cycle_state`` and ``simulator_version``. Code changes that
    none of these show aren't detected. `content_hash` warns once per dataset
    when the forward model is a wrapped function or has no ``get_config``, and
    no ``simulator_version`` is set.
    """

    forbid_in_yaml: ClassVar[bool] = True  # forward_model often carries closures
    __config_mixin_auto__ = False

    # Split → (numerator_start, numerator_end) over a 10ths denominator
    # so the integer split sizes are exact (80 / 10 / 10).
    _SPLIT_TENTHS: ClassVar[dict[Split, tuple[int, int]]] = {
        "train": (0, 8),
        "val": (8, 9),
        "test": (9, 10),
    }

    def __init__(
        self,
        forward_model: Any,
        prior: Operator,
        n_samples: int,
        cycle: Operator | None = None,
        obs_op: Any | None = None,
        seed: int = 0,
        split: Split = "train",
        *,
        cycle_state: CarryState | None = None,
        simulator_version: str | None = None,
        invert: bool = False,
    ) -> None:
        super().__init__(seed=seed, split=split)
        for name in ("step", "dt"):
            if not hasattr(forward_model, name):
                raise TypeError(
                    f"SimulationDataset.forward_model must satisfy "
                    f"pipekit_cycle.ForwardModel (missing `{name}`). Got "
                    f"{type(forward_model).__name__}."
                )
        if not isinstance(prior, Operator):
            raise TypeError(
                "SimulationDataset.prior must be a pipekit_ops.Operator; got "
                f"{type(prior).__name__}."
            )
        if n_samples <= 0:
            raise ValueError(
                f"SimulationDataset.n_samples must be positive; got {n_samples}."
            )
        self.forward_model = forward_model
        self.prior = prior
        self._prior_accepts_seed = accepts_keyword(prior, "seed")
        self.n_samples = int(n_samples)
        self.cycle = cycle
        self.cycle_state = cycle_state
        self.simulator_version = simulator_version
        self.invert = invert
        self._warned_unidentified = False
        self.obs_op = obs_op

    # --- iteration / indexing -------------------------------------------

    def __len__(self) -> int:
        start_t, end_t = self._SPLIT_TENTHS[cast(Split, self.split)]
        end = self.n_samples * end_t // 10
        start = self.n_samples * start_t // 10
        return end - start

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        n = len(self)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(idx)
        # Per-sample deterministic seed so splits don't overlap.
        sample_seed = self.seed + self._split_offset() + idx
        if self._prior_accepts_seed:
            params = self.prior(seed=sample_seed)
        else:
            params = self.prior()
        if self.cycle is not None:
            output = self._roll_out(self.cycle, params)
        else:
            output = self.forward_model.step(params, self.forward_model.dt)
        if self.obs_op is not None:
            output = self.obs_op(output)
        return (output, params) if self.invert else (params, output)

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        for i in range(len(self)):
            yield self[i]

    def _roll_out(self, cycle: Operator, params: Any) -> Any:
        """Run ``cycle`` from ``params`` and return the final carrier."""
        if not getattr(cycle, "_is_stateful", False):
            return cycle(params)
        if self.cycle_state is None:
            state = CarryState()
        else:
            state = copy.deepcopy(self.cycle_state)
        output, _ = cycle(params, state)
        return output

    def _split_offset(self) -> int:
        """Stable per-split offset into the seed space."""
        start_t, _ = self._SPLIT_TENTHS[cast(Split, self.split)]
        return self.n_samples * start_t // 10

    # --- hashing / config ----------------------------------------------

    def _warn_if_simulator_unidentified(self) -> None:
        """Warn once if the hash can't tell this simulator from another."""
        if self._warned_unidentified or self.simulator_version is not None:
            return
        wraps_function = callable(getattr(self.forward_model, "fn", None))
        has_config = callable(getattr(self.forward_model, "get_config", None))
        if has_config and not wraps_function:
            return
        self._warned_unidentified = True
        warnings.warn(
            f"SimulationDataset can't tell this {type(self.forward_model).__name__} "
            "from another of the same class, so a cache may serve stale outputs "
            "after the simulator changes. Pass simulator_version= to identify it.",
            UserWarning,
            stacklevel=3,
        )

    def content_hash(self) -> str:
        self._warn_if_simulator_unidentified()
        fm_sig = getattr(self.forward_model, "state_signature", None)
        fm_dt = getattr(self.forward_model, "dt", None)
        recipe: dict[str, Any] = {
            "forward_model": {
                **cast(dict[str, Any], _component_identity(self.forward_model)),
                "state_signature": repr(fm_sig),
                "dt": fm_dt,
                "version": self.simulator_version,
            },
            "prior": {
                "class": type(self.prior).__qualname__,
                "config": self.prior.get_config(),
            },
            "n_samples": self.n_samples,
            "cycle": _component_identity(self.cycle),
            "obs_op": _component_identity(self.obs_op),
            "seed": self.seed,
            "split": self.split,
        }
        if self.cycle_state is not None:
            recipe["cycle_state"] = _content_key(self.cycle_state)
        # Only when set, so that the default keeps its hash.
        if self.invert:
            recipe["invert"] = True
        return hash_config("SimulationDataset", recipe)

    def get_config(self) -> dict[str, Any]:
        return {
            "forward_model": type(self.forward_model).__qualname__,
            "prior": type(self.prior).__qualname__,
            "n_samples": self.n_samples,
            "cycle": (
                type(self.cycle).__qualname__ if self.cycle is not None else None
            ),
            "obs_op": (
                type(self.obs_op).__qualname__ if self.obs_op is not None else None
            ),
            "cycle_state": (
                stable_repr(self.cycle_state) if self.cycle_state is not None else None
            ),
            "simulator_version": self.simulator_version,
            "invert": self.invert,
            "seed": self.seed,
            "split": self.split,
        }


class CachedDataset(TrainingDataset):
    """Disk- or cloud-backed cache around any `TrainingDataset`.

    First epoch hits the source and writes to ``cache_dir``. Subsequent
    epochs read from the cache. Cache is keyed on ``source.content_hash()``
    so cache files are reused across runs (and across machines when
    ``cache_dir`` is an fsspec URI) as long as the source's config and
    seed haven't changed.

    Args:
        source: The wrapped `TrainingDataset`. Must be indexable
            (provide ``__len__`` + ``__getitem__``) — the cache writes
            into a fixed-shape zarr store, which requires up-front
            knowledge of the dataset length. `IterableDataset` is not
            cacheable.
        cache_dir: Either a local filesystem directory **or** an
            fsspec URI (``s3://bucket/prefix``, ``gcs://...``,
            ``memory://...``, etc.). fsspec backends require the
            optional ``[s3]`` extra (which pulls in ``fsspec`` and
            ``s3fs``); other backends need their own fsspec drivers
            (``gcsfs``, ``adlfs``, …). Created on first write.
        format: Storage format. v0.2 ships ``"zarr"`` only;
            ``"parquet"`` and ``"tfrecord"`` raise NotImplementedError
            and are scheduled for v0.3.
        in_memory: Load the whole cache into NumPy arrays on first read
            and serve items from them. A zarr read costs about 1 ms per
            array, so turn this on when the cache fits in memory and the
            dataset is read item by item, as in training.

    Raises:
        TypeError: if ``source`` doesn't provide ``__len__`` + ``__getitem__``.
        NotImplementedError: if ``format`` is not ``"zarr"``.
        ImportError: lazily, if ``zarr`` is not installed when the
            cache is first read or written. fsspec backends also raise
            ImportError lazily if their driver isn't installed.

    Notes:
        - The cache writes raw NumPy-compatible arrays. Non-array
          carriers (objects, ragged structures) must be converted
          upfront — `CachedDataset` is for array-shaped pairs.
        - The cache is content-addressed, not split-addressed. Calling
          ``cached.with_split("val")`` returns a `CachedDataset`
          wrapping ``source.with_split("val")``; the cache for that
          split lives at a different path because its content hash
          differs.
        - To force re-cache, delete the cache directory or change a
          source-config field.
        - The store is opened once per instance and process, and reopened
          after `invalidate` or a change of content hash. Delete the cache
          through `invalidate`: an instance holding the arrays does not see
          a directory removed behind its back.
    """

    forbid_in_yaml: ClassVar[bool] = True
    __config_mixin_auto__ = False

    def __init__(
        self,
        source: TrainingDataset,
        cache_dir: str | os.PathLike[str],
        format: Literal["zarr", "parquet", "tfrecord"] = "zarr",
        in_memory: bool = False,
    ) -> None:
        if not isinstance(source, TrainingDataset):
            raise TypeError(
                "CachedDataset.source must be a TrainingDataset; got "
                f"{type(source).__name__}."
            )
        if not (hasattr(source, "__len__") and hasattr(source, "__getitem__")):
            raise TypeError(
                "CachedDataset.source must be indexable (provide __len__ + "
                f"__getitem__); got {type(source).__name__}. Wrap streaming "
                "sources differently or materialise them first."
            )
        if format != "zarr":
            raise NotImplementedError(
                f"CachedDataset format={format!r} is scheduled for v0.3. "
                "Use format='zarr'; see docs/design/api/datasets.md."
            )
        super().__init__(seed=source.seed, split=cast(Split, source.split))
        self.source = source
        self.cache_dir = str(cache_dir)
        self.format: Literal["zarr", "parquet", "tfrecord"] = format
        self.in_memory = in_memory
        self._arrays: tuple[str, Any, Any] | None = None

    def with_split(self, split: Split) -> CachedDataset:
        return CachedDataset(
            source=self.source.with_split(split),
            cache_dir=self.cache_dir,
            format=self.format,
            in_memory=self.in_memory,
        )

    def __getstate__(self) -> dict[str, Any]:
        # Each worker process opens the store for itself.
        return {**self.__dict__, "_arrays": None}

    def content_hash(self) -> str:
        # Inherits source.content_hash() — the cache is a materialisation
        # of the same logical contents.
        return self.source.content_hash()

    # --- cache layout --------------------------------------------------

    @staticmethod
    def _is_fsspec_uri(cache_dir: str) -> bool:
        """Detect an fsspec URI (anything with a ``<scheme>://`` prefix).

        Local paths return False even when prefixed with ``file://``
        (we still route those through the local-store path; zarr's
        LocalStore handles both shapes).
        """
        # ``re`` is in the stdlib; safer than parsing manually.
        import re

        match = re.match(r"^([a-zA-Z][a-zA-Z0-9+\-.]*)://", cache_dir)
        if match is None:
            return False
        scheme = match.group(1)
        return scheme != "file"

    def _cache_path(self) -> str:
        """Cache path for the current content hash.

        Returns a string suitable for either ``os.path``-style local
        operations OR fsspec URI routing — the latter case never
        touches `os.path.join` (which would mangle the scheme).
        """
        h = self.content_hash()
        if self._is_fsspec_uri(self.cache_dir):
            # fsspec URIs use '/' separators universally regardless of OS.
            base = self.cache_dir.rstrip("/")
            return f"{base}/{h}"
        return os.path.join(self.cache_dir, h)

    def _open_zarr_root(self, mode: Literal["r", "w"]) -> Any:
        """Open the zarr root for the cache, picking the right store.

        Local paths use zarr's default open (which auto-picks
        `LocalStore`). fsspec URIs route through `zarr.storage.FsspecStore.from_url`,
        which requires the relevant fsspec driver (`fsspec` for memory,
        `s3fs` for s3, etc.) to be importable. ImportError is raised
        lazily by zarr/fsspec if the driver isn't installed.
        """
        import zarr  # ty: ignore[unresolved-import]
        import zarr.storage  # ty: ignore[unresolved-import]

        path = self._cache_path()
        if self._is_fsspec_uri(self.cache_dir):
            store = zarr.storage.FsspecStore.from_url(path, read_only=(mode == "r"))
            return cast(Any, zarr.open(store, mode=mode))
        return cast(Any, zarr.open(path, mode=mode))

    def _materialised(self) -> bool:
        """Check whether the cache has already been written to the end."""
        try:
            import zarr  # noqa: F401  # ty: ignore[unresolved-import]
        except ImportError:
            return False
        try:
            root = self._open_zarr_root(mode="r")
        except (FileNotFoundError, KeyError, ValueError):
            return False
        # set last by `_materialise`: a build that stopped halfway leaves full-size
        # arrays with zeros in the unwritten rows
        return bool(root.attrs.get("complete", False))

    def _materialise(self) -> None:
        """Write the source into the zarr cache (first epoch).

        Works for both local paths and fsspec URIs — the zarr store
        backend is chosen in `_open_zarr_root`.
        """
        import numpy as np

        # `self.source` is typed as TrainingDataset; the indexability
        # guard in __init__ means it also implements __len__/__getitem__.
        # ty can't combine the runtime guard with the static type, so
        # we cast at the boundary.
        source = cast(Any, self.source)
        n = len(source)
        if n == 0:
            raise ValueError(
                "CachedDataset cannot materialise an empty source — "
                "we need at least one sample to infer the array "
                "shapes / dtypes for the zarr store. Check the source "
                "dataset's split sizes or content_hash."
            )
        first_x, first_y = source[0]
        first_x = np.asarray(first_x)
        first_y = np.asarray(first_y)

        # Local paths need the directory created on disk; fsspec
        # backends create implicit "directories" on key write.
        if not self._is_fsspec_uri(self.cache_dir):
            os.makedirs(self._cache_path(), exist_ok=True)

        root = self._open_zarr_root(mode="w")
        x_arr = root.create_array("x", shape=(n, *first_x.shape), dtype=first_x.dtype)
        y_arr = root.create_array("y", shape=(n, *first_y.shape), dtype=first_y.dtype)
        x_arr[0] = first_x
        y_arr[0] = first_y
        for i in range(1, n):
            xi, yi = source[i]
            x_arr[i] = np.asarray(xi)
            y_arr[i] = np.asarray(yi)
        root.attrs["complete"] = True

    def _open_cache(self) -> tuple[Any, Any]:
        root = self._open_zarr_root(mode="r")
        return root["x"], root["y"]

    # --- iteration / indexing -----------------------------------------

    def __len__(self) -> int:
        return len(cast(Any, self.source))

    def _cached_arrays(self) -> tuple[Any, Any]:
        """The ``x`` and ``y`` arrays, opening the store at most once per hash."""
        path = self._cache_path()
        if self._arrays is None or self._arrays[0] != path:
            if not self._materialised():
                self._materialise()
            x_arr, y_arr = self._open_cache()
            if self.in_memory:
                x_arr, y_arr = x_arr[:], y_arr[:]
            self._arrays = (path, x_arr, y_arr)
        return self._arrays[1], self._arrays[2]

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        x_arr, y_arr = self._cached_arrays()
        return x_arr[idx], y_arr[idx]

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        x_arr, y_arr = self._cached_arrays()
        n = x_arr.shape[0]
        for i in range(n):
            yield x_arr[i], y_arr[i]

    # --- explicit invalidation ----------------------------------------

    def invalidate(self) -> None:
        """Delete the cache for the current content hash.

        After calling this, the next iteration re-materialises from
        the source. Useful when the cache becomes corrupt or when
        you want to force a re-bake without changing source config.
        Works for both local paths and fsspec URIs.
        """
        self._arrays = None
        path = self._cache_path()
        if self._is_fsspec_uri(self.cache_dir):
            import fsspec

            fs, fs_path = fsspec.core.url_to_fs(path)
            if fs.exists(fs_path):
                fs.rm(fs_path, recursive=True)
        else:
            import shutil

            if os.path.exists(path):
                shutil.rmtree(path)

    def get_config(self) -> dict[str, Any]:
        return {
            "source": type(self.source).__qualname__,
            "source_hash": self.source.content_hash(),
            "cache_dir": self.cache_dir,
            "format": self.format,
            "in_memory": self.in_memory,
        }

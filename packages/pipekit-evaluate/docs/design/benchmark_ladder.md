# Design — The Benchmark Ladder

> **Status — draft v0.1 (design only, no code).** The *orchestration*
> layer of `pipekit-evaluate`: how we turn the staggered
> simulation-based-inference (SBI) workflow into a reproducible,
> cross-domain benchmark. This document is **domain-independent** — it
> does **not** change the planned `Unit × Lens × Stage` scorer taxonomy in
> the package README (it sits on top of it), and it does not hard-code any
> single domain. Concrete per-domain instances live in the pilot docs:
> [`plume_pilot.md`](plume_pilot.md), [`ocean_pilot.md`](ocean_pilot.md),
> [`land_extremes_pilot.md`](land_extremes_pilot.md), and
> [`fusion_pilot.md`](fusion_pilot.md).

---

## 1. Motivation

Across our favourite problems — methane plumes, ocean state, atmosphere,
land extremes — we keep re-deriving the same staircase. We have a
generative story, an expensive-but-exact way to invert it, and a desire to
replace that expensive inversion with something fast (an emulator, then a
direct predictor). Each rung is only trustworthy if it reproduces the rung
below it.

That staircase is the benchmark. The framework's job is to make *"rung
N's output is the ground truth for rung N+1"* a first-class, reproducible,
domain-agnostic object — and to score each rung with the right critique
(point error is not enough; we care about calibrated posteriors and
physical consistency).

The differentiator here is **not** any single model. It is the
**validation protocol and the framework** that make the comparison fair,
reproducible, and probabilistically honest.

---

## 2. Three axes that already exist in the ecosystem

### 2.1 The L0–L4 data hierarchy (the *vertical* axis)

```
L0  Unstructured obs      raw instrument output
L1  Structured obs        calibrated, georeferenced swaths
L2  Gap-filled obs        per-pixel geophysical retrievals (gaps allowed)
L3  Analysis              regular grid, gap-filled ("world right now")
L4  Reanalysis / forecast dynamical model output
```

This maps onto packages we already have: discovery/index at L0–L1
(`geocatalog`), locality at L1–L2 (`geopatcher`), gridded operators
(`xrtoolz`), DA cycles at L3–L4 (`pipekit-cycle`).

### 2.2 The inference ladder (the *staged* axis)

```
(1) Simple model            generative story; physics you can simulate
(2) Model-based inference    slow but exact; classical DA / inversion   <- ORACLE
(3) Model emulator           neural surrogate trained on (1)
(4) Emulator-based inference  (2) again, seconds not hours
(5) Amortized predictor       direct map observations -> posterior params
(6) Improve                   upgrade any rung, previous rung as truth
```

### 2.3 The complexity axis (the *per-rung depth* axis)

The inference ladder above is not a chain of single methods — **each rung
is itself a ladder** of increasing sophistication. "Model → … → amortized
predictor" describes the *stages*; orthogonal to it, every stage can be
made richer without changing its role. The forward model can climb a
fidelity ladder (analytical → stochastic-ODE → PDE → coupled
multi-physics); the inference kernel can climb from a point estimate to a
full posterior; the emulator can climb in capacity; the amortized
predictor can climb from a point map to a density. The benchmark question
*"does the fast/rich thing reproduce the slow/simple thing?"* applies
along **this** axis as much as along the staged one.

```
            COMPLEXITY  →  (richer model / sharper posterior / higher capacity, per rung)
            ┌──────────────────────────────────────────────────────────────────────────┐
 (1) model  │ analytical  →  stochastic-ODE  →  PDE          →  coupled multi-physics    │
 (2) model- │ MLE         →  MAP / Laplace   →  MCMC (NUTS)  →  SMC / gradient 4D-Var    │
     -based │                                                                            │
 (3) emul.  │ linear/POD  →  CNN             →  FNO          →  wavelet / transformer NO  │
 (4) emul.- │ (the rung-2 ladder again, now driven by the surrogate forward)             │
     -based │                                                                            │
 (5) amort. │ point regressor → mixture-density net → normalizing flow → diffusion post. │
            └──────────────────────────────────────────────────────────────────────────┘
 STAGE ↓     (6) improve = one step along EITHER axis — a higher rung, or a deeper
 (§2.2)          rung-internal method — with the simpler choice as its ground truth.
```

Each cell of that grid is a concrete method choice. Climbing *down* the
left margin is the staged ladder of §2.2; climbing *right* within a row is
the complexity axis. A domain instantiates the grid with its own methods —
the plume pilot fills row (1) with the `plumax` tier ladder (Gaussian →
puff/Lagrangian → Eulerian FV → coupled RTM) and row (2) with
MAP → Laplace-around-4D-Var → NUTS; see [`plume_pilot.md`](plume_pilot.md).

### 2.4 The benchmark is the product of the three

A benchmark *cell* is a `(data level, inference rung, complexity step)`
triple. A **benchmark run** fills cells and scores each against its
designated reference. This `level × rung × complexity` cube is the single
mental model that generalises across every domain — the earlier
`level × rung` matrix is one face of it, read at a fixed complexity step.

---

## 3. Relationship to the existing scorer taxonomy

`pipekit-evaluate` already declares three orthogonal scoring axes (see
the package README):

- **Unit** — Field / Statistic / Trajectory / Event / Budget
- **Lens** — Point-wise / Probabilistic / Spectral / Structural /
  Detection / Physical-constraint
- **Stage** — Training / Validation / Final / Monitoring

That taxonomy answers *"how do I score one prediction against one
reference?"*. The benchmark ladder is a **separate, higher layer** that
answers *"which predictions, against which references, across which
cells, reproducibly?"*. It **invokes** scorers; it does not replace them.

```
Benchmark (this doc)         orchestration: tasks, rungs, references, runs
   └── selects Scorers       Unit × Lens × Stage  (existing taxonomy)
          └── formulas       diagnostix.skill (arrays), xrops.metrics (xarray)
```

Concretely: the ladder's "score rung 4 against the oracle's posterior"
is implemented as a **Probabilistic Lens** over a **Statistic Unit**;
"check a conservation law holds" is a **Physical-constraint Lens** over a
**Budget Unit**. The ladder picks *which* `(Unit, Lens)` pairs are
mandatory for each cell; the pilot docs say which apply per domain.

---

## 4. Core protocols (proposed)

All runtime-checkable `Protocol`s, carrier-agnostic, in
`pipekit_evaluate.benchmark`. They deliberately mirror the style of
`pipekit_cycle.protocols` and reuse its symbols rather than redefining
them.

### 4.1 Reused from `pipekit-cycle` (do not redefine)

- `ForwardModel` — the rung-1 generative simulator (θ → state).
- `ObservationOperator` — state → observations (the L3/L4 → L1/L2 map).
- `AnalysisStep` — the inversion kernel that rung-2 oracles wrap
  (`filterx` / `vardax` / `plumax` adapters).

A `Task`'s simulator and observation operator are *exactly* these
protocols, so a benchmark task is assembled from the same parts a
`DACycle` is built from. No parallel hierarchy.

### 4.2 New in `pipekit-evaluate`

```python
@runtime_checkable
class Task(Protocol):
    """One scenario: prior + simulator + obs operator + reference data."""

    name: str
    domain: str  # "plume" | "ocean" | "land" | "fusion" | ...

    def prior(self) -> Distribution: ...
    def simulator(self) -> ForwardModel: ...  # rung 1 (pipekit-cycle)
    def observation_operator(self) -> ObservationOperator: ...
    def datasets(self) -> Mapping[str, Any]: ...  # L0..L4 products by key


@runtime_checkable
class Estimator(Protocol):
    """Any rung that maps observations -> estimate/posterior."""

    rung: int  # 2 | 4 | 5

    def fit(self, task: Task) -> "Estimator": ...  # no-op for rung 2
    def __call__(self, obs: Any) -> "Estimate": ...


class Estimate(Protocol):
    """A point and/or a posterior. Scorers branch on what's present."""

    def point(self) -> Any: ...
    def sample(self, n: int, *, key=None) -> Any: ...  # None if point-only
    def log_prob(self, theta: Any) -> Any: ...  # optional


@runtime_checkable
class Oracle(Protocol):
    """The designated reference Estimator for a task (usually rung 2)."""

    def reference_for(self, task: Task) -> Estimator: ...


@dataclass
class Benchmark:
    """Runs the level × rung × complexity cube and scores each cell vs its reference."""

    task: Task
    estimators: Sequence[Estimator]
    scorers: Sequence["Scorer"]  # from the Unit × Lens taxonomy
    reference: Estimator  # default: task oracle

    # -> writes a pipekit_experiment.Run per cell
    def run(self) -> "BenchmarkReport": ...
```

### 4.3 The "simpler thing is ground truth" rule

The single invariant that makes this a benchmark and not five scripts.
It runs along **both** axes of §2.

*Along the staged axis (§2.2) — the previous rung is the reference:*

| Rung being scored | Reference (ground truth)                         |
|-------------------|--------------------------------------------------|
| (2) oracle        | known θ from the simulator (synthetic-truth)     |
| (3) emulator      | rung-1 simulator outputs                         |
| (4) emu-inference | **rung-2 oracle posterior**                      |
| (5) amortized     | **rung-2 oracle posterior** (and known θ)        |
| (6) improve       | the best validated rung below it                 |

*Along the complexity axis (§2.3) — the adjacent (simpler) step is the
reference:*

| Complexity step being scored | Reference (ground truth)                |
|------------------------------|-----------------------------------------|
| richer forward model         | the lower-fidelity model on shared cases (and known θ where it exists) |
| sharper inference kernel      | the simpler kernel's posterior (e.g. NUTS validates Laplace, which validates MAP) |
| higher-capacity emulator      | the lower-capacity emulator + the rung-1 simulator |
| richer amortized head         | the rung-2 oracle posterior (the point map's calibrated upgrade) |

The intuition is symmetric: a step is trustworthy only if it *reproduces*
the simpler thing it claims to improve on, then *beats* it where the
simpler thing is known to be wrong (the higher-fidelity model becomes the
new reference on the cases where it is the better physics).

Both tables are data, not code branches — they live on the `Task` so each
domain can override them (e.g. a domain with no tractable oracle falls
back to known-θ coverage only; see `land_extremes_pilot.md` and
`fusion_pilot.md`).

---

## 5. Scoring: where the moat is

The ladder mandates three scorer families per cell. Each is one entry in
the existing **Lens** axis; we are specifying *which* are non-optional.

1. **Probabilistic / calibration (Probabilistic Lens).** The headline
   metric for rungs 4 and 5. Not "is the mean close?" but "is the
   posterior right?":
   - Simulation-based calibration (SBC) rank histograms; expected
     coverage vs nominal; PIT histograms.
   - Proper scores: CRPS, energy score and threshold-weighted CRPS from `diagnostix.skill`.
   - **Posterior-distance to the oracle**: C2ST, MMD, sliced-Wasserstein
     (MMD from kernellib; the home of the other two is open, see decisions.md E2)
     between the rung-4/5 posterior and the rung-2 oracle posterior.
     This is the metric that says "the fast thing reproduces the slow
     thing", and almost nobody reports it.

2. **Physical consistency (Physical-constraint Lens over Budget Unit).**
   Check conservation/balance laws where the operators exist: mass/flux
   budgets, geostrophic/hydrostatic balance (`xrtoolz.ocn`), column
   averaging kernels (`xrtoolz.atm.gas.ch4`). A prediction that fits the
   data but violates a physical law should score badly — most ML
   benchmarks never check this. Each pilot doc lists its constraints.

3. **Point + spectral (Point-wise / Spectral Lens).** RMSE/bias plus
   power-spectral and structural metrics (`xrtoolz.geo` spectral/metrics)
   to catch over-smoothing — the classic failure mode of L3 gap-filling.

Every formula here lives in `diagnostix.skill`, with its xarray operator in `xrops.metrics`; pipekit-evaluate only tags and reports them ([decisions.md](decisions.md) E2). Coverage, the rank histogram and the proper scores ship there today, the SBC ranks are diagnostix#74, the MMD and the energy distance of the posterior distances come from kernellib, and the home of sliced Wasserstein and C2ST is still open.

---

## 6. Where code lives

| Concern                                   | Home                                            |
|-------------------------------------------|-------------------------------------------------|
| Protocols (`Task`/`Estimator`/`Oracle`/`Benchmark`) | `pipekit-evaluate` (`benchmark/`)     |
| Scorer tags (Unit × Lens × Stage), `MetricScorer` | `pipekit-evaluate` (`scoring/`)          |
| Score formulas                            | `diagnostix.skill`; xarray operators in `xrops.metrics` |
| Simulator / obs / analysis protocols      | `pipekit-cycle` (reused, not duplicated)        |
| Runs, registry, reproducibility artifacts | `pipekit-experiment` (`Run`, `LocalModelRegistry`) |
| Domain physics + per-domain `Task` impls  | `xrtoolz` (`ocn`/`atm`/`rs`) + project packages |
| Per-domain `Task` + run driver            | `research_notebook/projects/*` (Hydra + DVC) — see the pilot docs |

Rationale: the framework stays carrier-agnostic and reusable; physics and
runnable experiments stay in their existing homes. A domain joins the
benchmark by shipping one `Task` implementation — nothing in
`pipekit-evaluate` changes.

---

## 7. Build order (vertical slice first)

Per `AGENTS.md` (Simplicity First, Goal-Driven): build **one** pilot
vertical slice end-to-end, then *extract* the abstraction. Do not design
the protocols in the abstract first.

```
1. Protocol stubs + one pilot Task wrapping an existing forward + oracle
   -> verify: Benchmark.run() executes rung 2 vs known-θ on a toy scene
2. Probabilistic scorers (SBC ranks, coverage, CRPS from diagnostix.skill)
   -> verify: SBC on the oracle is ~uniform on a well-specified toy
3. Posterior-distance scorers (C2ST / MMD / sliced-Wasserstein)
   -> verify: identical posteriors score ~0; shifted posteriors score >0
4. Emulator rung (3) + emulator-inference rung (4)
   -> verify: rung-4 posterior-distance to oracle below a set threshold
5. Domain physical-constraint scorer
   -> verify: a deliberately constraint-violating field is flagged
6. Amortized rung (5) + the level × rung × complexity BenchmarkReport + DVC wiring
   -> verify: reproducible report regenerates byte-stable metrics
```

Fix the complexity step (§2.3) at its *simplest* setting for this first
slice — the cheapest forward model, a point/MAP kernel, a low-capacity
emulator. Climbing the complexity axis (a higher-fidelity model, a NUTS
kernel, an FNO emulator) is a **separate, later pass** that reuses the same
`Task` and is scored against the simpler step it replaces (§4.3). Walk one
axis at a time; never co-vary stage and complexity in the same comparison.

The recommended first slice is the **plume** pilot (every rung already
exists). Each pilot doc carries its own domain-specific build order —
[`plume_pilot.md`](plume_pilot.md), [`ocean_pilot.md`](ocean_pilot.md),
[`land_extremes_pilot.md`](land_extremes_pilot.md),
[`fusion_pilot.md`](fusion_pilot.md). Only once a slice works end-to-end
do we add the next domain — the only new code per domain should be its
`Task`.

---

## 8. Open questions / decisions for review

1. **Posterior representation.** Standardise on samples (works for NUTS
   + most amortized nets) and treat density-returning estimators as
   optional? Proposed: yes — `Estimate.sample()` is the required surface,
   `log_prob()` optional.
2. **Where does `Distribution` (the prior type) come from?** Numic vs a
   thin protocol vs reuse NumPyro/`distrax`. Proposed: a minimal local
   `Prior` protocol (`sample`, optional `log_prob`) to avoid a hard SBI
   dependency in `pipekit-evaluate` core.
3. **Oracle-less domains.** Some domains may have no tractable oracle.
   The reference table (§4.3) already allows a known-θ-only fallback —
   confirm that is acceptable, or do we require a designated oracle per
   domain?
4. **Where the reductions live.** Settled by [decisions.md](decisions.md) E2: every formula, SBC and coverage included, lives in `diagnostix.skill` or in a lower library that already names it (the MMD and the energy distance are kernellib's), and none in pipekit-evaluate; the home of sliced Wasserstein and C2ST is still open.
5. **`pipekit-array` dependency timing.** Scorer reductions ideally use
   `pipekit-array` (currently scaffolded). Until it lands, use numpy +
   the Array API directly and swap later.

---

## 9. References

- Package taxonomy: `packages/pipekit-evaluate/README.md`
  (Unit × Lens × Stage).
- Reused protocols: `packages/pipekit-cycle/README.md`
  (`ForwardModel`, `ObservationOperator`, `AnalysisStep`).
- Registry / runs: `packages/pipekit-experiment/README.md`.
- Per-domain pilots: [`plume_pilot.md`](plume_pilot.md),
  [`ocean_pilot.md`](ocean_pilot.md),
  [`land_extremes_pilot.md`](land_extremes_pilot.md),
  [`fusion_pilot.md`](fusion_pilot.md).
- Master plan: Report 11 — pipekit-evaluate.

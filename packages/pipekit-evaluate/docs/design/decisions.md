# Decisions

Each record states the decision, the alternatives it was weighed against, and why it wins.
[benchmark_ladder.md](benchmark_ladder.md) is the design these records refine.

## E1. Three areas, and the shared protocols at the bottom (#298)

**Decision (26 Nov 2026):** the package is `scoring`, `reports` and `benchmark`, and an area imports only from the ones before it.
`Estimate`, `CovarianceEstimate`, `Scorer` and `ReferenceSource` (with `as_sources`) move from the benchmark into `scoring`, because the scorers and the report use them as much as the benchmark does.
A name is imported from the package or from its one area.

**Alternatives considered:**

- **Keep `benchmark` as a subpackage and the rest as flat modules.** Rejected: `report` and `scorers` imported those four names from inside `benchmark`, and `benchmark.run` imported `report`, so the two halves of the package imported each other.
- **Re-export the moved names from `benchmark` too.** Rejected: a name with two homes is two names to keep in step; `from pipekit_evaluate import Estimate` keeps working.

**Rationale:** the scorer taxonomy is the base the benchmark builds on, as [benchmark_ladder.md](benchmark_ladder.md) §4 says; the layout now says it too.
The package defines no operator, so no saved state or `pipeline_hash` changes.
pipekit-ops (O17), pipekit-array (A30) and pipekit-train (D17) are areas too.

## E2. Formulas live in diagnostix, tags and reports here (#343)

**Decision (1 Dec 2026):** if it has a formula, it does not belong in pipekit-evaluate.
diagnostix computes a score on arrays (`diagnostix.skill`), `xrops.metrics` maps xarray dims onto diagnostix's axes and tags its operators with `unit` and `lens`, and pipekit-evaluate tags, reports and benchmarks.
A score a pilot needs and the stack lacks is filed in diagnostix, with an `xrops.metrics` wrapper in geotoolz if it needs one.

| Score | Home | State |
|---|---|---|
| RMSE, bias, correlation, R² | `diagnostix.skill` | Shipped |
| CRPS, energy score, spread–skill, coverage, rank histogram, reliability | `diagnostix.skill` | Shipped |
| Threshold-weighted CRPS | `diagnostix.skill` | [diagnostix#81](https://github.com/jejjohnson/diagnostix/issues/81) |
| PSD score, resolved scale, band RMSE | `diagnostix.skill` | Shipped |
| Geostrophic imbalance, divergence, density inversion | `diagnostix.skill` | Shipped |
| SBC ranks and their KS statistic | `diagnostix.skill` | [diagnostix#74](https://github.com/jejjohnson/diagnostix/issues/74) |
| Posterior distance to the oracle (C2ST, MMD, sliced Wasserstein) | `diagnostix.skill`, by this rule | Not filed |
| Triple collocation, change of support, effective resolution | `diagnostix.skill`, by this rule | Not filed |
| Transfer to another pilot | The pilot's own `Task` | Not a formula |

**Alternatives considered:**

- **A `metrics/` area in pipekit-evaluate**, as [benchmark_ladder.md](benchmark_ladder.md) first planned. Rejected: diagnostix already holds the same scores on any array library, tested against reference libraries, and two homes for CRPS would drift.
- **Metric libraries as extras of this package.** Rejected: no module imported the two it declared, and #344 removed them; diagnostix uses such libraries as test oracles instead.

**Rationale:** the scorer taxonomy is bookkeeping about a score, not the score itself, so pipekit-evaluate stays free of numerics and of any array library, and a metric is written, tested and differentiated once.

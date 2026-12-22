# AGENTS.md

Standing instructions for every coding agent working in this repository (Claude Code, Copilot, Codex, …). `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

`pipekit` is a uv workspace of seven Python packages, plus a code-free
`pipekit` umbrella that installs them all. Together they
provide a carrier-agnostic operator-graph framework for composable
scientific pipelines. Built with Python 3.12+, uv, pytest, mystmd and Zensical.

The packages, in dependency order:

| Package              | Status        | Purpose                                                                       |
|----------------------|---------------|-------------------------------------------------------------------------------|
| `pipekit-ops`        | implemented   | Carrier-agnostic core (`pipekit_ops`): `Operator`, `Sequential`, `Graph`, control, flow limits, dict and iterable operators, `Map`, stores and `Cache`, observe, QC. |
| `pipekit-array`      | partial       | Array-API dispatch, `MeanScalar`, `StackAlong` / `ConcatenateAlong`, `DimArray`, the dim functions and their operators, windows, `quantile` / `dot`, `KernelOp`, `Estimator`, `ApplyAlong`, `BatchAlong` (the array-shaped batched map), einx and xarray bridges; `StackAlong` and `ConcatenateAlong` take `dim=`. Pending from the v0.1 catalogue: the array QC asserts (`AssertClose`, `AssertValueRange`, `AssertNoNaN`, `AssertValidFraction`), the array `Histogram`, `ModelOp`. `Subsample` was retired in favour of `isel` with a stepped slice. |
| `pipekit-cycle`      | implemented   | Time-stepping, DA cycles, BFN, adjoint specs, observation/forward protocols.  |
| `pipekit-experiment` | implemented   | Content-addressed model registry, tracker protocols, DVC/Hydra/Metaflow/MLflow bridges. |
| `pipekit-evaluate`   | partial       | Benchmark ladder (cube, protocols, reference rule), scorer taxonomy, `MetricScorer`, `EvaluationReport`. |
| `pipekit-train`      | implemented   | Training pipelines + Equinox, NumPyro, BlackJAX and Keras 3 adapters. Design at `packages/pipekit-train/docs/design/`. |
| `pipekit-jax`        | implemented   | `JaxOperator`, `JaxModelOp` (weight round-trip through `ModelRegistry`), `ScanCycle`, `Rollout`. The diffrax forward model and the adjoint maths are in integrix. |

The master plan lives in
[`research_journal_v2/notes/geotoolz/master_plan/`](https://github.com/jejjohnson/research_journal_v2/tree/main/notes/geotoolz/master_plan):
report 2 covers pipekit core, 10 covers pipekit-cycle, 11 covers
pipekit-train, 12 covers pipekit-experiment.

### Dependency rules

- `pipekit-ops` has no internal deps; pure Python, no third-party.
- `pipekit` (the umbrella) depends on every package and holds no code;
  no package may depend on it.
- `pipekit-array` depends on `pipekit-ops` only; backends and bridges
  are optional extras (`[numpy]`, `[jax]`, `[torch]`, `[cupy]`,
  `[dask]`, `[compat]`, `[xarray]`, `[sklearn]`, `[einx]`).
- `pipekit-cycle` depends on `pipekit-ops` only; `[array]` adds
  `pipekit-array`.
- `pipekit-experiment` depends on `pipekit-ops` only; tool integrations
  are gated behind optional extras (`[dvc]`, `[hydra]`, `[metaflow]`,
  `[mlflow]`, `[s3]`, plus `[wandb]`, which pins the library but
  ships no adapter yet).
- `pipekit-evaluate` depends on `pipekit-ops` and NumPy; `[cycle]` is
  optional.
- `pipekit-train` depends on `pipekit-ops` only; backend tools
  (Equinox+Optax, NumPyro, BlackJAX, Keras 3), pipekit-cycle,
  pipekit-experiment and the zarr caches are gated behind optional
  extras (`[equinox]`, `[numpyro]`, `[blackjax]`, `[keras]`,
  `[cycle]`, `[experiment]`, `[cache]`, `[s3]`, `[gcs]`).
- `pipekit-jax` depends on `pipekit-ops`, `pipekit-cycle`, JAX,
  Equinox and jaxtyping; `[array]` is optional. No package depends on
  diffrax, or on a library of the stack above pipekit (integrix, functax).
- Algorithm libraries (filterx, vardax, plumax, …) are *not* internal
  deps; they plug in by satisfying the runtime-checkable Protocols
  defined in `pipekit_cycle.protocols` and `pipekit_experiment.protocols`.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Workspace layout, Coding conventions |
| `packages/*/tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | Test tiers, The pipekit-train adapter tests |
| `docs/**`, `packages/*/docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation, Notebooks |

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install          # uv sync --all-groups except train-extras, then pre-commit hooks
uv run poe test             # the unit tier (no coverage)
uv run poe test-docs        # the tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check on every package's src dir
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe typecheck-extras # the same with the train extras (sync --group typecheck --group train-extras first)
```

Run part of the suite with plain pytest:

```bash
uv run pytest packages/pipekit-ops/tests/test_observe.py::test_tap_passes_through -v
uv run --script .github/scripts/ci.py run unit packages/pipekit-ops/tests -k name   # part of one tier
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures. Run the slow and integration tests of what you touched too.
2. `uv run --group lint ruff check .`: the entire repo. Never lint a subdirectory: that misses errors in `tests/` and `scripts/` that CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck`.
5. After changing docs or docstrings: `uv run poe docs`.
6. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject; CI checks PR titles. Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- release-please cuts the releases and bumps the version; don't bump it by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing one first, and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues.

# Changelog

## [0.4.0](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.3.1...pipekit-evaluate-v0.4.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **evaluate:** pipekit-evaluate[xskill] and pipekit-evaluate[proper] no longer exist; install xskillscore or properscoring directly if a scorer of yours wraps them.
* **evaluate:** pipekit-evaluate[xskill] and pipekit-evaluate[proper] no longer exist; install xskillscore or properscoring directly if a scorer of yours wraps them.
* **evaluate:** pipekit-evaluate[xskill] and pipekit-evaluate[proper] no longer exist; install xskillscore or properscoring directly if a scorer of yours wraps them.
* **evaluate:** pipekit-evaluate[xskill] and pipekit-evaluate[proper] no longer exist; install xskillscore or properscoring directly if a scorer of yours wraps them.

### Features

* **evaluate:** a MetricScorer takes its default tags from the metric ([#351](https://github.com/jejjohnson/pipekit/issues/351)) ([95190de](https://github.com/jejjohnson/pipekit/commit/95190dec902017e8eb02397794fb745613ee78e6)), closes [#345](https://github.com/jejjohnson/pipekit/issues/345)
* **evaluate:** an Estimate's draws are on the leading axis, the member axis of an ensemble score ([#352](https://github.com/jejjohnson/pipekit/issues/352)) ([1969d53](https://github.com/jejjohnson/pipekit/commit/1969d536bb0da024cecb00f9af00bc52e50fc81a))


### Documentation

* **evaluate:** the design pages send formulas to diagnostix and xrops, and a decision records the rule ([#350](https://github.com/jejjohnson/pipekit/issues/350)) ([5814668](https://github.com/jejjohnson/pipekit/commit/581466883ae565a36f0905b1115848ee6266558c)), closes [#343](https://github.com/jejjohnson/pipekit/issues/343)


### Miscellaneous

* **evaluate:** drop the unused scipy dependency and the xskill and proper extras ([#349](https://github.com/jejjohnson/pipekit/issues/349)) ([0210e42](https://github.com/jejjohnson/pipekit/commit/0210e42cac51080b622e2c5c6b3d2384f471b4f6)), closes [#344](https://github.com/jejjohnson/pipekit/issues/344)

## [0.3.1](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.3.0...pipekit-evaluate-v0.3.1) (2026-11-26)


### Bug Fixes

* **deps:** each pipekit package asks for the releases whose areas it imports ([#306](https://github.com/jejjohnson/pipekit/issues/306)) ([e0a1384](https://github.com/jejjohnson/pipekit/commit/e0a1384186ce8523ba23ed4b9d0faf2f7732c730))

## [0.3.0](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.2.0...pipekit-evaluate-v0.3.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* **evaluate:** pipekit-evaluate is three areas, with the shared protocols at the bottom ([#298](https://github.com/jejjohnson/pipekit/issues/298))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295))

### Code Refactoring

* **evaluate:** pipekit-evaluate is three areas, with the shared protocols at the bottom ([#298](https://github.com/jejjohnson/pipekit/issues/298)) ([461e068](https://github.com/jejjohnson/pipekit/commit/461e068ff276d595f556c07e03c74200b20dc931))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295)) ([780fd27](https://github.com/jejjohnson/pipekit/commit/780fd27da51dbfe452da13fbb4268ab76cad6b26))

## [0.2.0](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.1.1...pipekit-evaluate-v0.2.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* `from pipekit import X` no longer works; use `from pipekit_ops import X`. The pipekit distribution now holds no code and installs the whole workspace, JAX included, so libraries should depend on pipekit-ops. pipeline_hash changes for every pipeline, because the hash covers each operator's module.

### Features

* pipekit-ops is the core package, pipekit becomes the umbrella ([#199](https://github.com/jejjohnson/pipekit/issues/199)) ([903b0c3](https://github.com/jejjohnson/pipekit/commit/903b0c38202173418cd7594ba42fe3c622876574))

## [0.1.1](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.1.0...pipekit-evaluate-v0.1.1) (2026-10-17)


### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#90](https://github.com/jejjohnson/pipekit/issues/90)) ([5671c46](https://github.com/jejjohnson/pipekit/commit/5671c46e933d7770bd930b93591c621b135cc8ff))

## [0.1.0](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.0.2...pipekit-evaluate-v0.1.0) (2026-10-17)


### ⚠ BREAKING CHANGES

* **evaluate:** BenchmarkReport.to_dict() returns {"task", "domain", "axis", "cells"}, where each cell maps to its rung_name, primary reference, scores by reference source and note, instead of {cell label: {metric: value}}.

### Features

* **evaluate:** add CovarianceEstimate for second-moment scorers ([#63](https://github.com/jejjohnson/pipekit/issues/63)) ([020f528](https://github.com/jejjohnson/pipekit/commit/020f528788e69d0ab9509d2f6e3940f04421faa9))
* **evaluate:** add EvaluationReport and evaluate() ([#59](https://github.com/jejjohnson/pipekit/issues/59)) ([811a7ac](https://github.com/jejjohnson/pipekit/commit/811a7ac80fd04e50ad102ce4f7879fd82a3ee6dc))
* **evaluate:** convert a benchmark run into an EvaluationReport ([#62](https://github.com/jejjohnson/pipekit/issues/62)) ([6289867](https://github.com/jejjohnson/pipekit/commit/62898671a4f31e0b9288206c46c5ad1727d43704))
* **evaluate:** score a ladder cell against several references ([#61](https://github.com/jejjohnson/pipekit/issues/61)) ([db64d3a](https://github.com/jejjohnson/pipekit/commit/db64d3af1e30b762b699722d7a163456258c707b))
* **evaluate:** tag scorers with unit, lens and stage; add MetricScorer ([#58](https://github.com/jejjohnson/pipekit/issues/58)) ([a0204e7](https://github.com/jejjohnson/pipekit/commit/a0204e74c50d2ce05f8b08c635162da4216e939a))

## [0.0.2](https://github.com/jejjohnson/pipekit/compare/pipekit-evaluate-v0.0.1...pipekit-evaluate-v0.0.2) (2026-07-11)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))
* **evaluate:** implement the benchmark ladder orchestration layer ([#31](https://github.com/jejjohnson/pipekit/issues/31)) ([e0c739e](https://github.com/jejjohnson/pipekit/commit/e0c739e252db25b55e0fa5d810cec098e8fe96e5))


### Bug Fixes

* workspace cleanup — registry hardening, correctness fixes, API consistency, docs, tests ([#49](https://github.com/jejjohnson/pipekit/issues/49)) ([9e8daac](https://github.com/jejjohnson/pipekit/commit/9e8daac1ced6d8428693ff0c981f41401b950955))

## 0.0.1 (2026-05-22)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))

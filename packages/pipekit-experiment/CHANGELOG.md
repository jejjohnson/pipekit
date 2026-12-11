# Changelog

## [0.2.4](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.2.3...pipekit-experiment-v0.2.4) (2026-12-11)


### Features

* **experiment:** a registry's tag names can live in a TagStore of the application's choosing ([#434](https://github.com/jejjohnson/pipekit/issues/434)) ([d8f0026](https://github.com/jejjohnson/pipekit/commit/d8f0026b82b99ded7c61574c3c2eefc90204df85)), closes [#431](https://github.com/jejjohnson/pipekit/issues/431)
* **experiment:** add MLflowTracker, which logs runs to MLflow tagged with the pipeline hash ([#435](https://github.com/jejjohnson/pipekit/issues/435)) ([9b00d54](https://github.com/jejjohnson/pipekit/commit/9b00d5483af8adf6875cc5df24f3568017121105)), closes [#430](https://github.com/jejjohnson/pipekit/issues/430)
* **ops:** pipeline_hash sees the arrays, models and keys an operator keeps out of its config ([#433](https://github.com/jejjohnson/pipekit/issues/433)) ([b5cb1fb](https://github.com/jejjohnson/pipekit/commit/b5cb1fbe4956930cccc725fc8b5e1ae653ffefaf)), closes [#432](https://github.com/jejjohnson/pipekit/issues/432)

## [0.2.3](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.2.2...pipekit-experiment-v0.2.3) (2026-12-04)


### Features

* **experiment:** numbered checkpoints that a crash cannot corrupt, in StepStore ([#396](https://github.com/jejjohnson/pipekit/issues/396)) ([2785112](https://github.com/jejjohnson/pipekit/commit/278511277d753d6f4b7aa1e6940d9c131792e85c))
* **experiment:** one JSONLWriter and a FanoutWriter, in pipekit-experiment ([#397](https://github.com/jejjohnson/pipekit/issues/397)) ([2f834b2](https://github.com/jejjohnson/pipekit/commit/2f834b22993d103ecccf6727fab614fd797e5131))
* **experiment:** provenance() records the package versions and git commit of a run ([#398](https://github.com/jejjohnson/pipekit/issues/398)) ([60c7f0d](https://github.com/jejjohnson/pipekit/commit/60c7f0d059922be236190f762aaca1bf27a74b5f))


### Bug Fixes

* **train:** dataset_hash covers the validation set ([#401](https://github.com/jejjohnson/pipekit/issues/401)) ([25d8ea4](https://github.com/jejjohnson/pipekit/commit/25d8ea44d57bcb81e767271da59cef3d3b4689a7)), closes [#368](https://github.com/jejjohnson/pipekit/issues/368)

## [0.2.2](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.2.1...pipekit-experiment-v0.2.2) (2026-12-02)


### Features

* **pipekit-experiment:** one MetricWriter protocol for pipekit-train and sesmax-experiment ([#369](https://github.com/jejjohnson/pipekit/issues/369)) ([26b9307](https://github.com/jejjohnson/pipekit/commit/26b9307217888bf64e812daa3c1cf241b61a71ba))

## [0.2.1](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.2.0...pipekit-experiment-v0.2.1) (2026-11-26)


### Bug Fixes

* **deps:** each pipekit package asks for the releases whose areas it imports ([#306](https://github.com/jejjohnson/pipekit/issues/306)) ([e0a1384](https://github.com/jejjohnson/pipekit/commit/e0a1384186ce8523ba23ed4b9d0faf2f7732c730))

## [0.2.0](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.1.0...pipekit-experiment-v0.2.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* **experiment:** the tool integrations of pipekit-experiment are bridges ([#304](https://github.com/jejjohnson/pipekit/issues/304))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295))

### Code Refactoring

* **experiment:** the tool integrations of pipekit-experiment are bridges ([#304](https://github.com/jejjohnson/pipekit/issues/304)) ([6d1251a](https://github.com/jejjohnson/pipekit/commit/6d1251a840453a579b38f2c6f02d62802fa97c93))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295)) ([780fd27](https://github.com/jejjohnson/pipekit/commit/780fd27da51dbfe452da13fbb4268ab76cad6b26))

## [0.1.0](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.0.5...pipekit-experiment-v0.1.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* `from pipekit import X` no longer works; use `from pipekit_ops import X`. The pipekit distribution now holds no code and installs the whole workspace, JAX included, so libraries should depend on pipekit-ops. pipeline_hash changes for every pipeline, because the hash covers each operator's module.

### Features

* pipekit-ops is the core package, pipekit becomes the umbrella ([#199](https://github.com/jejjohnson/pipekit/issues/199)) ([903b0c3](https://github.com/jejjohnson/pipekit/commit/903b0c38202173418cd7594ba42fe3c622876574))

## [0.0.5](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.0.4...pipekit-experiment-v0.0.5) (2026-10-24)


### Bug Fixes

* **experiment:** verify the content hash when loading from a registry ([#93](https://github.com/jejjohnson/pipekit/issues/93)) ([3374a57](https://github.com/jejjohnson/pipekit/commit/3374a570cfb7b3a72a21bb71f73647ac09ea9d0e))

## [0.0.4](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.0.3...pipekit-experiment-v0.0.4) (2026-10-17)


### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#90](https://github.com/jejjohnson/pipekit/issues/90)) ([5671c46](https://github.com/jejjohnson/pipekit/commit/5671c46e933d7770bd930b93591c621b135cc8ff))

## [0.0.3](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.0.2...pipekit-experiment-v0.0.3) (2026-10-17)


### Features

* **experiment:** load untrusted _target_ YAML through the allowlist ([#76](https://github.com/jejjohnson/pipekit/issues/76)) ([0fdbce3](https://github.com/jejjohnson/pipekit/commit/0fdbce374b7d95873dedb08ac615aa408ee95357))
* **experiment:** to_yaml writes nested pipelines as _target_ YAML ([#77](https://github.com/jejjohnson/pipekit/issues/77)) ([1c15cfe](https://github.com/jejjohnson/pipekit/commit/1c15cfed8be9b56b82fbc95e68997a636829600d))

## [0.0.2](https://github.com/jejjohnson/pipekit/compare/pipekit-experiment-v0.0.1...pipekit-experiment-v0.0.2) (2026-07-11)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))
* cross-library protocols, shared hashing utils, docs + CI hardening ([#43](https://github.com/jejjohnson/pipekit/issues/43)) ([6405dcf](https://github.com/jejjohnson/pipekit/commit/6405dcfc5ca6d7e3ec13b843b2a9211f86f360e8))


### Bug Fixes

* workspace cleanup — registry hardening, correctness fixes, API consistency, docs, tests ([#49](https://github.com/jejjohnson/pipekit/issues/49)) ([9e8daac](https://github.com/jejjohnson/pipekit/commit/9e8daac1ced6d8428693ff0c981f41401b950955))

## 0.0.1 (2026-05-22)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))

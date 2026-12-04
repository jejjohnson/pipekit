# Changelog

## [0.3.2](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.3.1...pipekit-cycle-v0.3.2) (2026-12-04)


### Features

* **cycle:** Cycle and Recurrence return early on Stop with the last finished state ([#414](https://github.com/jejjohnson/pipekit/issues/414)) ([7d81c2e](https://github.com/jejjohnson/pipekit/commit/7d81c2e3458be98ea2814cfaa581655cedd5ed3c)), closes [#383](https://github.com/jejjohnson/pipekit/issues/383)

## [0.3.1](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.3.0...pipekit-cycle-v0.3.1) (2026-11-26)


### Bug Fixes

* **deps:** each pipekit package asks for the releases whose areas it imports ([#306](https://github.com/jejjohnson/pipekit/issues/306)) ([e0a1384](https://github.com/jejjohnson/pipekit/commit/e0a1384186ce8523ba23ed4b9d0faf2f7732c730))

## [0.3.0](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.2.0...pipekit-cycle-v0.3.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* **cycle:** pipekit-cycle is four areas, with the protocols where they were ([#303](https://github.com/jejjohnson/pipekit/issues/303))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295))

### Code Refactoring

* **cycle:** pipekit-cycle is four areas, with the protocols where they were ([#303](https://github.com/jejjohnson/pipekit/issues/303)) ([7268963](https://github.com/jejjohnson/pipekit/commit/7268963ddfe3efdd69b6804dc1426a754de46ee5))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295)) ([780fd27](https://github.com/jejjohnson/pipekit/commit/780fd27da51dbfe452da13fbb4268ab76cad6b26))

## [0.2.0](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.1.0...pipekit-cycle-v0.2.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* **pipekit-jax:** pipekit-jax no longer depends on diffrax and integrix ([#289](https://github.com/jejjohnson/pipekit/issues/289))

### Code Refactoring

* **pipekit-jax:** pipekit-jax no longer depends on diffrax and integrix ([#289](https://github.com/jejjohnson/pipekit/issues/289)) ([e600b8c](https://github.com/jejjohnson/pipekit/commit/e600b8ce9555f35bc345a88af3903b7785693884))

## [0.1.0](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.0.4...pipekit-cycle-v0.1.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* `from pipekit import X` no longer works; use `from pipekit_ops import X`. The pipekit distribution now holds no code and installs the whole workspace, JAX included, so libraries should depend on pipekit-ops. pipeline_hash changes for every pipeline, because the hash covers each operator's module.

### Features

* pipekit-ops is the core package, pipekit becomes the umbrella ([#199](https://github.com/jejjohnson/pipekit/issues/199)) ([903b0c3](https://github.com/jejjohnson/pipekit/commit/903b0c38202173418cd7594ba42fe3c622876574))

## [0.0.4](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.0.3...pipekit-cycle-v0.0.4) (2026-11-04)


### Features

* **cycle:** add obs_err_source for a per-step observation-error covariance ([#185](https://github.com/jejjohnson/pipekit/issues/185)) ([2c78c79](https://github.com/jejjohnson/pipekit/commit/2c78c79e0386145fc26c65807f7721e205386d2e)), closes [#164](https://github.com/jejjohnson/pipekit/issues/164)


### Bug Fixes

* **cycle:** accept a stateful Sequential as a cycle step ([#183](https://github.com/jejjohnson/pipekit/issues/183)) ([8b1620f](https://github.com/jejjohnson/pipekit/commit/8b1620f1b80548888e1f0d65c6ac5d9ab6ceaa46)), closes [#162](https://github.com/jejjohnson/pipekit/issues/162)
* **cycle:** let a resumed DA cycle read the next observations ([#184](https://github.com/jejjohnson/pipekit/issues/184)) ([7778186](https://github.com/jejjohnson/pipekit/commit/777818634caed05bd9598e4ace72dd6634c70244)), closes [#163](https://github.com/jejjohnson/pipekit/issues/163)

## [0.0.3](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.0.2...pipekit-cycle-v0.0.3) (2026-10-17)


### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#90](https://github.com/jejjohnson/pipekit/issues/90)) ([5671c46](https://github.com/jejjohnson/pipekit/commit/5671c46e933d7770bd930b93591c621b135cc8ff))

## [0.0.2](https://github.com/jejjohnson/pipekit/compare/pipekit-cycle-v0.0.1...pipekit-cycle-v0.0.2) (2026-07-11)


### Features

* **adjoints:** shared adjoint-strategy specs and diffrax adapters ([#46](https://github.com/jejjohnson/pipekit/issues/46)) ([c88c6f9](https://github.com/jejjohnson/pipekit/commit/c88c6f97c18da1bce7735cd4ee322bcba2828591))
* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))
* cross-library protocols, shared hashing utils, docs + CI hardening ([#43](https://github.com/jejjohnson/pipekit/issues/43)) ([6405dcf](https://github.com/jejjohnson/pipekit/commit/6405dcfc5ca6d7e3ec13b843b2a9211f86f360e8))
* **cycle:** add ReducedBasis protocol + BFNCycle (adjoint-free DA) ([#41](https://github.com/jejjohnson/pipekit/issues/41)) ([de68dba](https://github.com/jejjohnson/pipekit/commit/de68dbaf2f06ab87ccc115fcb489ce2d8b94aace))


### Bug Fixes

* workspace cleanup — registry hardening, correctness fixes, API consistency, docs, tests ([#49](https://github.com/jejjohnson/pipekit/issues/49)) ([9e8daac](https://github.com/jejjohnson/pipekit/commit/9e8daac1ced6d8428693ff0c981f41401b950955))

## 0.0.1 (2026-05-22)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))

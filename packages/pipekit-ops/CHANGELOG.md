# Changelog

## [0.4.5](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.4.4...pipekit-ops-v0.4.5) (2026-12-24)


### Bug Fixes

* **ops:** refuse arguments to an operator without a constructor ([#487](https://github.com/jejjohnson/pipekit/issues/487)) ([21d9e4c](https://github.com/jejjohnson/pipekit/commit/21d9e4cfe5332acd18ae0bf2151a818e3a1208da))

## [0.4.4](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.4.3...pipekit-ops-v0.4.4) (2026-12-22)


### Features

* **ops:** a Keras-style summary() for any operator ([#467](https://github.com/jejjohnson/pipekit/issues/467)) ([c96b32e](https://github.com/jejjohnson/pipekit/commit/c96b32eec83b10e56c1d1eab4634c334af0240ad))
* **ops:** an HTML notebook view for operators (_repr_html_) ([#469](https://github.com/jejjohnson/pipekit/issues/469)) ([e998891](https://github.com/jejjohnson/pipekit/commit/e998891ffcdc5f9bb23c8ad9ecbab60138c5a73c))
* **ops:** changed-only repr, _repr_pretty_ and card() ([#468](https://github.com/jejjohnson/pipekit/issues/468)) ([223d704](https://github.com/jejjohnson/pipekit/commit/223d704ded86ecf5c5399bd6d160fe371a2d87d3))
* **ops:** fitted_state(), the learned attributes of an operator ([#464](https://github.com/jejjohnson/pipekit/issues/464)) ([e7db949](https://github.com/jejjohnson/pipekit/commit/e7db9492dda750fac4e195fdc98f6e48038d5995))
* **ops:** inspect(op, signature), a JSON-able record of an operator tree ([#466](https://github.com/jejjohnson/pipekit/issues/466)) ([d2c82ad](https://github.com/jejjohnson/pipekit/commit/d2c82ad3bb451055ce2b6f1156cb00394a9d55c0))
* **ops:** operators take an optional name, and containers name their children ([#463](https://github.com/jejjohnson/pipekit/issues/463)) ([b42d1ff](https://github.com/jejjohnson/pipekit/commit/b42d1ffa859d7a2eab7b845cc3e8933c747ed376))
* **ops:** plot(), a diagram from the inspection record ([#470](https://github.com/jejjohnson/pipekit/issues/470)) ([ebf8115](https://github.com/jejjohnson/pipekit/commit/ebf811544c558539f2d21a911a92013e64e85bbc))
* **ops:** signature carries the carrier kind and display extras ([#465](https://github.com/jejjohnson/pipekit/issues/465)) ([dcc529d](https://github.com/jejjohnson/pipekit/commit/dcc529df8a0832d3623a126a7a53f4c7de98698f))


### Bug Fixes

* **ops:** key arrays inside containers by content in Cache ([#475](https://github.com/jejjohnson/pipekit/issues/475)) ([a075400](https://github.com/jejjohnson/pipekit/commit/a075400ae5f32a285504a99dedc059b5acc3cdcf)), refs [#441](https://github.com/jejjohnson/pipekit/issues/441)

## [0.4.3](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.4.2...pipekit-ops-v0.4.3) (2026-12-11)


### Features

* **ops:** pipeline_hash sees the arrays, models and keys an operator keeps out of its config ([#433](https://github.com/jejjohnson/pipekit/issues/433)) ([b5cb1fb](https://github.com/jejjohnson/pipekit/commit/b5cb1fbe4956930cccc725fc8b5e1ae653ffefaf)), closes [#432](https://github.com/jejjohnson/pipekit/issues/432)

## [0.4.2](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.4.1...pipekit-ops-v0.4.2) (2026-12-04)


### Features

* **cycle:** Cycle and Recurrence return early on Stop with the last finished state ([#414](https://github.com/jejjohnson/pipekit/issues/414)) ([7d81c2e](https://github.com/jejjohnson/pipekit/commit/7d81c2e3458be98ea2814cfaa581655cedd5ed3c)), closes [#383](https://github.com/jejjohnson/pipekit/issues/383)

## [0.4.1](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.4.0...pipekit-ops-v0.4.1) (2026-12-04)


### Features

* **ops:** a Stop exception ends the loop around it and carries where it got to ([#400](https://github.com/jejjohnson/pipekit/issues/400)) ([df79f9d](https://github.com/jejjohnson/pipekit/commit/df79f9d96a357442b3899cf088cf5dc179202297))
* **ops:** open(), close(ok) and opened(op), setup and teardown around a run ([#412](https://github.com/jejjohnson/pipekit/issues/412)) ([16494c2](https://github.com/jejjohnson/pipekit/commit/16494c2db4f1cbe4403cc83fdb831bc520983730)), closes [#384](https://github.com/jejjohnson/pipekit/issues/384)
* **ops:** run guards Deadline and StopOnSignal end a run cleanly at the next step ([#413](https://github.com/jejjohnson/pipekit/issues/413)) ([6ac3beb](https://github.com/jejjohnson/pipekit/commit/6ac3beb835b31d7d4a3ae3363c68b7963f9eb38a)), closes [#385](https://github.com/jejjohnson/pipekit/issues/385)
* **ops:** schedule operators EveryN, EveryWallSeconds and EveryInterval, with AnyOf, AllOf and When ([#399](https://github.com/jejjohnson/pipekit/issues/399)) ([43d6da1](https://github.com/jejjohnson/pipekit/commit/43d6da131e3e0ecef4bd4786524b8f912921d797))


### Bug Fixes

* **ops:** typing.get_type_hints resolves operator annotations ([#393](https://github.com/jejjohnson/pipekit/issues/393)) ([400e896](https://github.com/jejjohnson/pipekit/commit/400e8961272b938b36a78ea9f63524653fee1cd4))

## [0.4.0](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.3.0...pipekit-ops-v0.4.0) (2026-11-26)


### ⚠ BREAKING CHANGES

* **cycle:** pipekit-cycle is four areas, with the protocols where they were ([#303](https://github.com/jejjohnson/pipekit/issues/303))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295))

### Code Refactoring

* **cycle:** pipekit-cycle is four areas, with the protocols where they were ([#303](https://github.com/jejjohnson/pipekit/issues/303)) ([7268963](https://github.com/jejjohnson/pipekit/commit/7268963ddfe3efdd69b6804dc1426a754de46ee5))
* **ops:** pipekit-ops is seven areas, each with one job ([#295](https://github.com/jejjohnson/pipekit/issues/295)) ([780fd27](https://github.com/jejjohnson/pipekit/commit/780fd27da51dbfe452da13fbb4268ab76cad6b26))

## [0.3.0](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.2.4...pipekit-ops-v0.3.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* **array:** pipekit-array is six areas, each with one job ([#292](https://github.com/jejjohnson/pipekit/issues/292))

### Bug Fixes

* **ops:** import_optional names the extra behind a library's own error, and concrete copies CuPy arrays ([#293](https://github.com/jejjohnson/pipekit/issues/293)) ([d09db62](https://github.com/jejjohnson/pipekit/commit/d09db62524706a8c99b0ae5fb5cee3bc2e9bd3f3))


### Code Refactoring

* **array:** pipekit-array is six areas, each with one job ([#292](https://github.com/jejjohnson/pipekit/issues/292)) ([3aab7d8](https://github.com/jejjohnson/pipekit/commit/3aab7d85306ce667f96001b2e2331cacd6569d43))

## [0.2.4](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.2.3...pipekit-ops-v0.2.4) (2026-11-25)


### Features

* **ops:** is_traced, is_concrete and import_optional are public ([#284](https://github.com/jejjohnson/pipekit/issues/284)) ([4ba4eba](https://github.com/jejjohnson/pipekit/commit/4ba4eba44d4e4d1677e9633fbd8e5e60f5de6a69))

## [0.2.3](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.2.2...pipekit-ops-v0.2.3) (2026-11-24)


### Features

* **ops:** a NumPy-only operator takes JAX data and returns JAX ([#264](https://github.com/jejjohnson/pipekit/issues/264)) ([05812b7](https://github.com/jejjohnson/pipekit/commit/05812b7dc6cf9bae72c5ae6f8b5d9128ea895b48))
* **ops:** add guard, an opt-in report of data moving between NumPy and JAX ([#261](https://github.com/jejjohnson/pipekit/issues/261)) ([28ded27](https://github.com/jejjohnson/pipekit/commit/28ded27cc7a648a6c13a33858fc1fd9358025df1))
* **ops:** jit_report says which steps of a pipeline are jittable, and why the others are not ([#265](https://github.com/jejjohnson/pipekit/issues/265)) ([5a5901d](https://github.com/jejjohnson/pipekit/commit/5a5901d7a6023b931e89ac485b8661add03964d7))


### Bug Fixes

* **array:** elementwise keeps a carrier's missing elements missing ([#268](https://github.com/jejjohnson/pipekit/issues/268)) ([2543eef](https://github.com/jejjohnson/pipekit/commit/2543eef7b1287d56cb8a69b500674291073b4197))

## [0.2.2](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.2.1...pipekit-ops-v0.2.2) (2026-11-23)


### Features

* **array:** plain functions get one array backend, pipekit_array.functions ([#248](https://github.com/jejjohnson/pipekit/issues/248)) ([68532bd](https://github.com/jejjohnson/pipekit/commit/68532bde543f4cdb9caba08528c0668e76e59a1a)), closes [#245](https://github.com/jejjohnson/pipekit/issues/245)

## [0.2.1](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.2.0...pipekit-ops-v0.2.1) (2026-11-07)


### Features

* **pipekit-array:** dim-level functions, phase 1 (dims and relabel) ([#204](https://github.com/jejjohnson/pipekit/issues/204)) ([8f5eb32](https://github.com/jejjohnson/pipekit/commit/8f5eb3205e8185baaf74c3013c79cf6c02f30b15))
* **pipekit-ops:** dict plumbing and iterable operators (P1) ([#209](https://github.com/jejjohnson/pipekit/issues/209)) ([211cb4e](https://github.com/jejjohnson/pipekit/commit/211cb4e3186e43753f1144e7562af84886f1ac83))
* **pipekit-ops:** Log, Map progress, AssertThat and AssertSignature (P5) ([#217](https://github.com/jejjohnson/pipekit/issues/217)) ([d5279a4](https://github.com/jejjohnson/pipekit/commit/d5279a45bf9b4d9fa5ada219def5592fc0eb7813))
* **pipekit-ops:** Map execution engine, executor_scope, Prefetch and Fold (P2, part 1) ([#210](https://github.com/jejjohnson/pipekit/issues/210)) ([b6f4dff](https://github.com/jejjohnson/pipekit/commit/b6f4dff188051d7b79e3fd6ea38660f1a1874f91))
* **pipekit-ops:** Store, DirectoryStore and a disk-backed Cache (P4) ([#216](https://github.com/jejjohnson/pipekit/issues/216)) ([72a3796](https://github.com/jejjohnson/pipekit/commit/72a3796bd83d6f68c25ae9565c7a027f1169e3f7))
* **pipekit-ops:** Timeout, RateLimit and Until (P3) ([#215](https://github.com/jejjohnson/pipekit/issues/215)) ([e7f00a4](https://github.com/jejjohnson/pipekit/commit/e7f00a4968879c3a62e372b3edeb6fe72b782ca3))

## [0.2.0](https://github.com/jejjohnson/pipekit/compare/pipekit-ops-v0.1.5...pipekit-ops-v0.2.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* `from pipekit import X` no longer works; use `from pipekit_ops import X`. The pipekit distribution now holds no code and installs the whole workspace, JAX included, so libraries should depend on pipekit-ops. pipeline_hash changes for every pipeline, because the hash covers each operator's module.

### Features

* pipekit-ops is the core package, pipekit becomes the umbrella ([#199](https://github.com/jejjohnson/pipekit/issues/199)) ([903b0c3](https://github.com/jejjohnson/pipekit/commit/903b0c38202173418cd7594ba42fe3c622876574))

## [0.1.5](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.1.4...pipekit-v0.1.5) (2026-11-04)


### Bug Fixes

* **core:** raise or warn when observers and Cache see a JAX tracer ([#171](https://github.com/jejjohnson/pipekit/issues/171)) ([026313a](https://github.com/jejjohnson/pipekit/commit/026313a05c2018c01290641732ce5ec585ae68fc))
* **cycle:** accept a stateful Sequential as a cycle step ([#183](https://github.com/jejjohnson/pipekit/issues/183)) ([8b1620f](https://github.com/jejjohnson/pipekit/commit/8b1620f1b80548888e1f0d65c6ac5d9ab6ceaa46)), closes [#162](https://github.com/jejjohnson/pipekit/issues/162)

## [0.1.4](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.1.3...pipekit-v0.1.4) (2026-10-27)


### Features

* **pipekit:** operators declare the array backends they run on ([#126](https://github.com/jejjohnson/pipekit/issues/126)) ([040e7a0](https://github.com/jejjohnson/pipekit/commit/040e7a01dcd6889b5a51dfd0b19250af1f539da8))

## [0.1.3](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.1.2...pipekit-v0.1.3) (2026-10-25)


### Features

* **core:** on_import runs code when a module is imported; pipekit-array registers DimArray lazily ([#117](https://github.com/jejjohnson/pipekit/issues/117)) ([3446f13](https://github.com/jejjohnson/pipekit/commit/3446f13ef2a5feb70109aaf9df1954052b04f8f2))

## [0.1.2](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.1.1...pipekit-v0.1.2) (2026-10-24)


### Features

* **array:** dim-level functions over the adapter ([#110](https://github.com/jejjohnson/pipekit/issues/110)) ([18a2dff](https://github.com/jejjohnson/pipekit/commit/18a2dfffd754db211b3f9c481698fa13ff739c72))
* **array:** the [xarray] adapter and the apply_ufunc path ([#112](https://github.com/jejjohnson/pipekit/issues/112)) ([fa0e924](https://github.com/jejjohnson/pipekit/commit/fa0e924dbe55dd05513f1b0bd14ff3e696cab78f))
* **core:** add the NamedArrayAdapter protocol and register_adapter registry ([#108](https://github.com/jejjohnson/pipekit/issues/108)) ([242ba52](https://github.com/jejjohnson/pipekit/commit/242ba52f3170e8f6346aa86325ad06e865812e65))
* **core:** Signature.matches and Signature.from_pattern ([#107](https://github.com/jejjohnson/pipekit/issues/107)) ([ea6e4e3](https://github.com/jejjohnson/pipekit/commit/ea6e4e3cd0f4cff78a1021977288655fa54ec633)), closes [#99](https://github.com/jejjohnson/pipekit/issues/99)

## [0.1.1](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.1.0...pipekit-v0.1.1) (2026-10-17)


### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#90](https://github.com/jejjohnson/pipekit/issues/90)) ([5671c46](https://github.com/jejjohnson/pipekit/commit/5671c46e933d7770bd930b93591c621b135cc8ff))

## [0.1.0](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.0.2...pipekit-v0.1.0) (2026-10-17)


### ⚠ BREAKING CHANGES

* **train:** `from pipekit_train import XarrayWindowDataset` and `pipekit_train.xarray_window` are gone; use `from geopatcher.integrations.train import XarrayWindowDataset` with `geotoolz-patcher[train]`. The `pipekit-train[xreader]` extra is removed.

### Features

* **experiment:** load untrusted _target_ YAML through the allowlist ([#76](https://github.com/jejjohnson/pipekit/issues/76)) ([0fdbce3](https://github.com/jejjohnson/pipekit/commit/0fdbce374b7d95873dedb08ac615aa408ee95357))
* **graph:** thread carry state through a Graph's stateful nodes ([#83](https://github.com/jejjohnson/pipekit/issues/83)) ([e401adc](https://github.com/jejjohnson/pipekit/commit/e401adc8e414c96351f637361630412911cb544b))
* **signature:** Graph.summary, and containers report what they return ([#85](https://github.com/jejjohnson/pipekit/issues/85)) ([59cfa7d](https://github.com/jejjohnson/pipekit/commit/59cfa7da66d164a381f9d6c0ff349ad0b16f12f5))


### Bug Fixes

* **core:** AsyncMap in a running loop, ProcessMap logging, a ShapeTrace hook ([#86](https://github.com/jejjohnson/pipekit/issues/86)) ([132b53e](https://github.com/jejjohnson/pipekit/commit/132b53e51e55cc439269307f6e9d3d6c6b9ceafc))
* **graph:** record every node in Graph.state ([#73](https://github.com/jejjohnson/pipekit/issues/73)) ([d0285b4](https://github.com/jejjohnson/pipekit/commit/d0285b46dd9f5fb2bb797f1ce3a36dd49dcac0cd))
* **state:** make CarryState unhashable ([#84](https://github.com/jejjohnson/pipekit/issues/84)) ([1d93a3a](https://github.com/jejjohnson/pipekit/commit/1d93a3ad63173718df93a59e6c7a7dcdc6d331b6))


### Code Refactoring

* **train:** move XarrayWindowDataset to geopatcher.integrations.train ([#57](https://github.com/jejjohnson/pipekit/issues/57)) ([96c8c6b](https://github.com/jejjohnson/pipekit/commit/96c8c6b9436f12ba9e3d2d2dc92a51afcb2512a1))

## [0.0.2](https://github.com/jejjohnson/pipekit/compare/pipekit-v0.0.1...pipekit-v0.0.2) (2026-07-11)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))
* cross-library protocols, shared hashing utils, docs + CI hardening ([#43](https://github.com/jejjohnson/pipekit/issues/43)) ([6405dcf](https://github.com/jejjohnson/pipekit/commit/6405dcfc5ca6d7e3ec13b843b2a9211f86f360e8))


### Bug Fixes

* workspace cleanup — registry hardening, correctness fixes, API consistency, docs, tests ([#49](https://github.com/jejjohnson/pipekit/issues/49)) ([9e8daac](https://github.com/jejjohnson/pipekit/commit/9e8daac1ced6d8428693ff0c981f41401b950955))

## 0.0.1 (2026-05-22)


### Features

* bootstrap pipekit monorepo with core, cycle, and experiment packages ([#6](https://github.com/jejjohnson/pipekit/issues/6)) ([9b992e6](https://github.com/jejjohnson/pipekit/commit/9b992e625cb076b9951329555420597429fc161e))

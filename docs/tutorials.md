---
title: Run it again
subtitle: "Simulations, analyses, reanalyses, training and learning as experiments that can be run again, with pipekit: 68 notebooks in nine parts"
short_title: Run it again
description: "The contents of the pipekit tutorial series on running experiments: 68 notebooks in 26 chapters and nine parts, from one operator and its hash to a reanalysis, an emulator and a learning loop that can each be rerun from one hash, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and its notebooks."
---

+++ {"part": "abstract"}

An experiment in the geosciences is rarely one script. It is a simulation run for years in pieces, an analysis of forty years of files, a reanalysis that cycles a model and observations window after window, a model trained on simulations, or a loop that learns from what it has run so far. Each of them should give the same answer when it is run again, say what it used, survive a crash and leave a record that someone else can check. This series teaches pipekit, the operators, loops and records that make that possible, on one running example: the sea-surface temperature of one ocean basin, simulated, analysed, reanalysed, emulated and learned from. Every step is a pipekit operator with a config and a hash, so a run can be cached, stored, compared and repeated. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 35 notebooks with a ★ are the core path, which goes from one operator to a whole experiment that can be rerun from one hash, and can be read alone and in order. If you already know operators and pipes, read [chapter 2](#ra-ch2) on the hash and then take the part for your kind of experiment: Part III for simulations, Part IV for analyses, Part V for reanalyses, Part VI for training and Part VII for learning loops. Part VIII, on keeping what a run made, is for everyone.

**Where this series starts.** It assumes Python, NumPy and a little JAX. It does not teach the models, the losses, the samplers or the scores that the experiments run: those belong to the library that writes them, and a notebook here uses a few lines of toy code in their place and links out. The ocean models are in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), assimilation in [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/), the networks in [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/), uncertainty in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/), the scores in [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/), and data from archives in [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/).

**Who does what.** pipekit is a workspace of seven packages. pipekit-ops holds the operator, the ways to put operators together, the hash, the cache and the runners that map an operator over many inputs. pipekit-array runs one array function on NumPy, JAX and xarray by dim name. pipekit-cycle holds the time-stepping loops, from a free run to an ensemble assimilation cycle, and the protocols a model library satisfies to plug into them. pipekit-train holds the training loop, its datasets, losses, callbacks, sweeps and backends. pipekit-evaluate turns a prediction and a reference into tagged scores and runs the benchmark ladder. pipekit-experiment stores models under their hash and records each run. pipekit-jax makes operators JAX pytrees, so a whole run compiles to one `jax.lax.scan`. Outside pipekit, [sesmax-experiment](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch11) runs a model for years in chunks on these pieces. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#ra-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *Exists* means the notebook or page is already in pipekit's docs and is linked; it moves into its chapter and is restyled when the chapter is written. *New* means it has not been written. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#ra-build-list) says what is missing. *Where it breaks* names one way the chapter's tool misleads or fails, which its notebooks will show.

(ra-levels-roles)=
## Levels and roles

The whole series is one sentence: **write each step of an experiment as an operator with a config, chain, repeat and cycle the steps, score the result, and keep it under a hash so that it can be run again.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the capstones of chapter 26 do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#ra-ch1), [10](#ra-ch10), [20](#ra-ch20), [24](#ra-ch24) | a step, an analysis graph, the record of a run |
| adjective | what is it like, and what does that allow? | [2](#ra-ch2), [3](#ra-ch3) | named by its config, labelled by dim |
| verb | what is done? | [4](#ra-ch4), [5](#ra-ch5), [11](#ra-ch11) to [13](#ra-ch13), [15](#ra-ch15), [16](#ra-ch16), [21](#ra-ch21) to [23](#ra-ch23) | repeat, stop and resume, score, fit, store |
| adverb | how, and what could you swap? | [7](#ra-ch7), [9](#ra-ch9), [17](#ra-ch17), [19](#ra-ch19), [25](#ra-ch25) | compiled, in chunks, with another trainer |
| noun phrase | what holds the answer? | [6](#ra-ch6), [8](#ra-ch8), [14](#ra-ch14), [18](#ra-ch18) | a simulation, a reanalysis, a posterior |
| sentence | what does the whole thing do? | [26](#ra-ch26) | a reanalysis, an emulator and a report, rerun from one hash |

The roles show where the step stays the same. Hasselmann's climate model is one noun, and chapters [6](#ra-ch6) to [9](#ra-ch9) run that same step in a loop, under one `jit`, over an ensemble and in chunks, so what changes is how it is run and never what it does.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [2.2](#ra-ch2) is an adverb (read the result instead of computing it) and so is what you call, `Cache`, whereas [22.2](#ra-ch22) is an adverb (until the answer stops changing) but what you call is `Recurrence`, an object that holds the loop. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as an operator, a graph or a dataset | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒) or puts together parts met before. Where a notebook uses several objects, the column gives the one that carries its idea.

(ra-contents)=
## Contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Run it again (68)        ★ = core path, ⚒ = needs new code

                              I · One step                                                  pipekit-ops, pipekit-array
L2    noun                      1  A step is an operator
L3  ✓ noun         structure       1.1 ★ An operator: a function with a config, a name and a record
L3  ◐ noun         structure       1.2 ★ Pipes, graphs and branches
L3  ○ verb         structure       1.3   Seeing inside a pipeline: summaries, diagrams, taps and timings
L2    adjective                 2  The same config, the same name
L3  ○ noun         primitive       2.1 ★ The record and its hash
L3  ○ adverb       strategy        2.2 ★ Cache by hash: a rerun reads instead of computing
L3  ○ verb         primitive       2.3   Loading a pipeline you did not write: the sandbox
L3  ○ verb         primitive       2.4   Your own operator: the round-trip and hash tests
L2    adjective                 3  Arrays by dim name
L3  ◐ adjective    structure       3.1 ★ Dims by name on NumPy, JAX and xarray
L3  ○ adjective    structure       3.2   One kernel on every carrier
L3  ◐ adverb       strategy        3.3   NumPy or JAX, and the guard that reports a move

                              II · Many runs                                                pipekit-ops
L2    verb                      4  One input, then a thousand
L3  ◐ verb         structure       4.1 ★ Map over regions with a bounded window
L3  ○ adverb       strategy        4.2 ★ Failures that do not stop the run
L3  ○ verb         structure       4.3   Fold and Prefetch: forty years of files in one pass
L2    verb                      5  Loops that stop and resume
L3  ○ verb         structure       5.1 ★ Until, Stop and a run that resumes
L3  ○ adverb       strategy        5.2   When a stage is due: schedules and their combinations
L3  ○ adverb       strategy        5.3   Deadlines and signals: a job that is killed and picks up

                              III · Simulation                                              pipekit-cycle, pipekit-jax, sesmax-experiment
L2    noun phrase               6  A simulation is a cycle
L3  ○ noun phrase  model           6.1 ★ A model step as a forward model, a run as a cycle
L3  ○ noun         model           6.2   Composite models and the history a run keeps
L2    adverb                    7  The whole run under one jit
L3  ○ adverb       model           7.1 ★ ScanCycle and Rollout: n steps in one scan
L3  ○ adverb       strategy        7.2 ★ Gradients through a rollout: store, checkpoint or truncate
L3  ○ noun         structure       7.3   JaxOperator and its contract check
L2    noun phrase               8  Ensembles and perturbed parameters
L3  ○ noun phrase  model           8.1 ★ An ensemble of initial states, looped and vmapped
L3  ○ noun phrase  structure       8.2 ★ A perturbed-parameter ensemble: a grid, a map and a cache
L2    adverb                    9  Long runs
L3  ○ adverb       algorithm       9.1 ★ Years in chunks: monitors, checkpoints and a restart
L3  ○ noun         structure       9.2   A scenario as a spec file, and the command line

                              IV · Analysis                                                 pipekit-ops, pipekit-array, pipekit-evaluate
L2    noun                      10 An analysis is a graph
L3  ◐ noun         structure       10.1 ★ Anomalies, a climatology and a trend as one pipeline
L3  ✓ adverb       structure       10.2   Patches in padded batches, and a scikit-learn model over named dims
L3  ✓ verb                         10.3   A trained model over a region, as a pipeline
L2    verb                      11 Scores you can diff
L3  ◐ verb         primitive       11.1 ★ Scorers, tags and the evaluation report
L3  ○ verb         structure       11.2 ★ Two runs compared: filter, diff, rank and the report's hash
L2    verb                      12 The benchmark ladder
L3  ○ noun         model           12.1 ★ Tasks, rungs and the oracle: the benchmark cube
L3  ○ noun         strategy        12.2   Which reference each rung is scored against

                              V · Reanalysis                                                pipekit-cycle
L2    verb                      13 Forecast, then analysis
L3  ◐ verb         model           13.1 ★ A DA cycle: forward model, observation operator, analysis step
L3  ◐ adverb       model           13.2 ★ Ensembles, with inflation and localisation as protocols
L3  ○ adverb       model           13.3   Windows: smoothers, sliding windows and back-and-forth nudging
L2    noun phrase               14 A reanalysis production run
L3  ○ noun phrase  model           14.1 ★ Thirty years in windows: cached, stored and restartable
L3  ○ noun         primitive       14.2   What was assimilated: the provenance of a reanalysis
L3  ○ verb         primitive       14.3   Two versions of a reanalysis: diff the pipelines, diff the scores
L2    verb                      15 Observing-system experiments
L3  ○ noun                         15.1 ★ A nature run, synthetic observations and a free run              ⚒
L3  ○ verb                         15.2   Irregular observations aligned to windows                        ⚒
L3  ○ verb                         15.3   Does a new buoy array help? The OSSE benchmark                   ⚒

                              VI · Training                                                 pipekit-train
L2    verb                      16 A fit is an operator
L3  ✓ verb         strategy        16.1 ★ The training loop: an MLP, an emulator and the artifact
L3  ○ noun         structure       16.2 ★ Datasets and their hashes: arrays, iterables, mixtures, a cache
L3  ○ noun                         16.3   Splits that do not leak, by year and by region                   ⚒
L3  ✓ adverb       strategy        16.4   Feeding the loop from Grain, and resuming mid-epoch
L2    adverb                    17 Losses, callbacks and sweeps
L3  ○ noun         structure       17.1 ★ Losses, callbacks and the run's history
L3  ◐ verb         strategy        17.2 ★ A sweep over the learning rate and the width
L2    noun phrase               18 Bayesian backends
L3  ✓ noun phrase  strategy        18.1 ★ SVI and NUTS through the loop, with NumPyro
L3  ✓ adverb       strategy        18.2   NUTS from BlackJAX on the same model
L2    adverb                    19 Other trainers, more devices
L3  ✓ adverb       strategy        19.1   One config on Keras
L3  ○ adverb       strategy        19.2   A batch over a mesh of devices

                              VII · Learning                                                pipekit-train, pipekit-cycle
L2    noun                      20 Simulate, train, swap in
L3  ◐ noun         model           20.1 ★ An emulator trained on simulations replaces the model in the cycle
L3  ◐ noun phrase  structure       20.2   The same simulations read backwards: an amortised posterior
L2    verb                      21 Learning from the cycle
L3  ○ verb         model           21.1 ★ The model's error, learned from thirty years of analysis increments
L3  ○ verb         structure       21.2   Retraining as new years arrive: a growing dataset and a moving tag
L2    verb                      22 The experiment that chooses its next run
L3  ○ verb         model           22.1 ★ Fit, choose, simulate, refit: a loop of experiments
L3  ○ adverb       model           22.2   Stopping when the answer stops changing

                              VIII · Keep it                                                pipekit-experiment, pipekit-jax
L2    verb                      23 Models stored under their hash
L3  ◐ verb         structure       23.1 ★ Store, tag and load: the registry
L3  ◐ noun         model           23.2 ★ Weights by hash, the skeleton in code
L3  ✓ verb         structure       23.3   Train, register, forecast
L2    noun                      24 The record of a run
L3  ○ noun         structure       24.1 ★ Run, metrics, artifacts and provenance
L3  ○ adverb       strategy        24.2   Writers and trackers: JSON lines, MLflow, a fan-out
L3  ○ adjective    structure       24.3   Steps a crash cannot corrupt
L2    adverb                    25 Outside orchestrators
L3  ○ adverb       strategy        25.1   Configs from Hydra, steps in Metaflow
L3  ○ noun         structure       25.2   Data versions with DVC, recorded in the run

                              IX · Capstones
L1    sentence                  26 Capstones
L1  ○ sentence     primitive       26.1 ★ The basin end to end: simulate, reanalyse, train, score, store, rerun from one hash
L1  ○ sentence     model           26.2   A gyre's perturbed-parameter ensemble, scored on the ladder
L1  ○ sentence     structure       26.3 ★ An emulator benchmark: three rungs, two reanalyses, one report
```

(ra-systems)=
## The systems

Every example is part of one experiment on one ocean basin, or a small model that people really run. Each one is small enough to run in a notebook, on a toy grid or a subsample.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Sea temperature of one basin | monthly sea-surface temperature anomalies on a coarse grid, warm and cold patches that come and go over months | the running example: simulated, analysed, reanalysed, emulated and learned from |
| Hasselmann's stochastic climate model | each patch of sea forgets its anomaly slowly while the weather kicks it at random | the simulation: one line of physics that makes realistic red noise |
| Buoys and a satellite | temperatures measured at a few hundred points, and a gappy daily map | the observations a reanalysis assimilates and an observing-system experiment invents |
| A wind-driven gyre | the circulation of a closed basin from a quasi-geostrophic model | the long, expensive run: chunks, monitors, restarts and perturbed parameters |
| A plume from one source | a concentration downwind of a chimney, from a one-line simulator | the emulator and the amortised posterior that pipekit's own tutorials already train |
| Regions of the basin | the subpolar gyre, the subtropical gyre, the shelf, the boundary current | a thousand inputs, maps over them, and scores by region |

(ra-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $x$ | any | a carrier: the value that flows through an operator (an array, a dict, a DataArray, a model) |
| $o$, $p$ | maps | an operator, and a pipeline made of operators |
| $s$ | a record | the carry state of a stateful operator: a step count, an optimiser state, a window index |
| $\theta$ | a record | the config of an operator: its class and its constructor arguments |
| $h(\cdot)$ | 64 hex digits | the SHA-256 content hash of a record |
| $T_t$ | $(H, W)$ | the sea-surface temperature anomaly of the basin at time $t$ |
| $\Delta t$, $n$ | a number, a count | the time step, and the number of steps of a run |
| $\vect{y}_t$, $\mathcal{H}$ | $(N_y,)$, a map | the observations at time $t$, and the operator that reads a field where they were taken |
| $T^f$, $T^a$ | $(H, W)$ | the forecast and the analysis of a cycle |
| $M$ | a count | the number of members of an ensemble |
| $\gvect{\phi}$ | $(P,)$ | the trainable parameters of a model |
| $\mathcal{D}$ | a set | a dataset of input–target pairs |
| $\mathcal{L}$ | a number | a loss |

$\mathbb{E}$ is an expectation, $\langle \cdot \rangle$ a mean over cases, $\Vert \cdot \Vert$ the Euclidean norm, and $\xi_t$ a draw of standard normal noise. A hash is written $h(\theta)$ for the record of a config and $h(p)$ for the record of a whole pipeline.

(ra-course)=
## The series

**What it is.** Part I builds one step of an experiment as an operator with a config, a record and a hash, and runs array code on any carrier by dim name. Part II runs a step over many inputs and builds loops that stop and resume. Part III runs a simulation as a cycle, under one `jit`, as an ensemble and for years in chunks. Part IV writes an analysis as a graph, scores it and climbs the benchmark ladder. Part V cycles a model with observations into a reanalysis and invents observations to test an observing system. Part VI trains a model inside a loop that records what it read. Part VII puts learning inside the experiment: an emulator swapped into the cycle, a model error learned from the analyses, and a loop that chooses its next run. Part VIII stores models and records runs, and Part IX runs the whole experiment twice and gets the same hash.

**The essence.** An experiment is a pipeline of operators, each with a config; the config's hash names the run, so the same config gives the same name, a cached result, a stored model and a score that point at each other, and running it again gives the same answer.

**Objectives.** By the end of the series you can:

- write a step of an experiment as an operator, save it, load it and name it by its hash;
- run a step over a thousand inputs without one failure stopping the run, and resume a run that was killed;
- run a simulation as a cycle, compile it to one scan, differentiate through it, and run an ensemble of it;
- write an analysis as a graph, score it with tagged scores and compare two runs by their reports;
- cycle a model with observations for decades, and test what a new observing system would add;
- train a model in a loop that records its data, sweeps its settings and stores the result;
- put learning inside an experiment, from an emulator in the cycle to a loop that picks the next run;
- store every model under its hash and leave a record that says what code, data and config a run used.

(ra-part-1)=
## Part I · One step

*What is one step of an experiment, and how do you know it is the same step next time?*

**What it is.** Chapter 1 writes a step as an operator, a function with a config and a name, and puts operators together into pipes, graphs and branches. Chapter 2 saves an operator as a record, hashes the record, and uses the hash to cache results and to check that a loaded pipeline is the one that was saved. Chapter 3 runs one array function on NumPy, JAX and xarray by the names of its dims, so the same step works on every carrier.

**The essence.** A step is its config: two operators with the same config are the same step, and the hash of the config is its name.

**Objectives.** By the end of the part you can:

- write, print, save and load an operator and a pipeline of them;
- name a pipeline by its hash, and cache a step by its input and its hash;
- write array code once and run it on any carrier by dim name.

(ra-ch1)=
### 1 · A step is an operator

**Level 2 · noun.** One step, and the pipeline it belongs to.

**ELI5.** A recipe card says what to do and how much of everything to use, so anyone can make the dish again. A step of an experiment is the same: "average over every summer, using these years" is the step, and the years are what it was set up with. If each step is a card, you can line the cards up, read the whole recipe, and swap one card without touching the others.

**What it is.** The first notebook writes a step as an operator: a callable whose constructor arguments are its config, which prints, compares and saves like any value. The second puts operators together, in a straight line with `Sequential`, as a graph with several inputs and outputs, and with branches that choose a step by the data. The third looks inside a running pipeline: a summary table, a diagram, a tap that fires a callback, a snapshot of each intermediate carrier and a timing of each step.

**The essence.** An operator is a function plus the record of how it was set up, so a pipeline is data: it can be printed, compared, saved and changed one step at a time.

**Objectives.** By the end of the chapter you can:

- write an operator whose config is derived from its constructor;
- chain operators with `Sequential`, wire a `Graph`, and branch with `Switch` and `When`;
- print a summary and a diagram of a pipeline, and capture what flows between its steps.

**Symbols.** $o_1, \dots, o_K$ are the steps of a pipeline and $x_k$ the carrier after step $k$.

**Key equations**

- A pipe, in pipeline order: $p = o_K \circ \dots \circ o_1$, so $p(x_0) = o_K(\dots o_1(x_0))$
- A fan-out over named branches: $p(x) = \{b: o_b(x)\}_{b \in \mathcal{B}}$
- A switch: $p(x) = o_{k(x)}(x)$, with $k(x)$ the case the data selects

**Under the hood.** [`Operator`](xref:api#pipekit_ops.Operator) and [`ConfigMixin`](xref:api#pipekit_ops.ConfigMixin) give every step its config; [`Lambda`](xref:api#pipekit_ops.Lambda) wraps a plain function. [`Sequential`](xref:api#pipekit_ops.Sequential), [`pipe`](xref:api#pipekit_ops.pipe), [`Graph`](xref:api#pipekit_ops.Graph) with [`Input`](xref:api#pipekit_ops.Input), [`Fanout`](xref:api#pipekit_ops.Fanout), [`Switch`](xref:api#pipekit_ops.Switch) and [`When`](xref:api#pipekit_ops.When) put them together. [`summary`](xref:api#pipekit_ops.summary), [`plot`](xref:api#pipekit_ops.plot), [`Tap`](xref:api#pipekit_ops.Tap), [`Snapshot`](xref:api#pipekit_ops.Snapshot) and [`Profile`](xref:api#pipekit_ops.Profile) look inside.

**Read more.** The [quickstart](quickstart/quickstart-ops.md) and the [tour of the core](core-tour.md); [patterns](patterns.md) for the common shapes of a pipeline.

**Where it breaks.** An operator's record holds only its constructor arguments. A step that reads a global, a file whose content changes, or the clock is not described by its record, so two runs of "the same" pipeline can differ while their records agree. Anything a step depends on must be one of its arguments.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | An operator: a function with a config, a name and a record | noun | `Operator` (structure) | sea temperature of one basin | `Operator`, `get_config`, `Lambda`, printing | exists, [quickstart](quickstart/quickstart-ops.md), [tour](core-tour.md) |
| 1.2 ★ | Pipes, graphs and branches | noun | `Graph` (structure) | sea temperature of one basin | `Sequential`, `Graph`, `Fanout`, `Switch`, `When` | rework, [a bigger graph](tutorials/anomaly-graph.md) |
| 1.3 | Seeing inside a pipeline | verb | `Profile` (structure) | sea temperature of one basin | `summary`, `plot`, `Tap`, `Snapshot`, `Profile`, `ShapeTrace` | new |

(ra-ch2)=
### 2 · The same config, the same name

**Level 2 · adjective.** Named by its config, so equal steps have equal names.

**ELI5.** If two cooks follow cards that say exactly the same thing, they made the same dish, and you need not taste both to know it. Give every card a fingerprint made from its words, and you can tell at a glance whether two cards match, find yesterday's dish on the shelf instead of cooking it again, and refuse a card that someone slipped in with a step you never allowed.

**What it is.** The first notebook saves a pipeline as a JSON record, loads it back, and hashes the record, so two pipelines share a hash exactly when they are configured the same. The second caches a step by its input and its hash, in memory or on disk, so a rerun reads what it computed before. The third loads a pipeline someone else wrote through the sandbox, which builds only classes on an allowlist. The fourth tests an operator of your own: that it survives the round trip, and that its hash changes when any argument does.

**The essence.** The hash of a sorted record of the config is the name of a step: equal names mean equal configs, so a cache, a registry and a run record can all key on it.

**Objectives.** By the end of the chapter you can:

- save, load and hash a pipeline, and say which change moves its hash;
- cache an expensive step on disk under a named store;
- load an untrusted pipeline through the allowlist;
- test that your own operator round-trips and that its hash sees every argument.

**Symbols.** $\theta_p$ is the record of pipeline $p$: the class and the config of every step, nested. $\mathrm{json}$ writes a record with sorted keys, and $\Vert$ joins byte strings.

**Key equations**

- The name of a pipeline: $h(p) = \mathrm{SHA256}(\mathrm{json}(\theta_p))$
- A cache key: $k = h(p_{\text{inner}}) \Vert h(x)$, so a hit needs the same step and the same input
- The digest of an array: $h(x) = \mathrm{SHA256}(\mathrm{dtype} \Vert \mathrm{shape} \Vert \mathrm{bytes})$

**Under the hood.** [`dumps`](xref:api#pipekit_ops.dumps), [`loads`](xref:api#pipekit_ops.loads) and [`pipeline_hash`](xref:api#pipekit_ops.pipeline_hash) save and name a pipeline, [`fingerprints`](xref:api#pipekit_ops.fingerprints) lists the hash of each nested step, and [`array_digest`](xref:api#pipekit_ops.array_digest) hashes an array. [`Cache`](xref:api#pipekit_ops.Cache) memoises a step in a [`MemoryStore`](xref:api#pipekit_ops.MemoryStore) or a [`DirectoryStore`](xref:api#pipekit_ops.DirectoryStore) bound by [`store_scope`](xref:api#pipekit_ops.store_scope). [`loads_sandboxed`](xref:api#pipekit_ops.loads_sandboxed) and [`register`](xref:api#pipekit_ops.register) keep the allowlist, and [`assert_round_trip`](xref:api#pipekit_ops.testing.assert_round_trip) and [`assert_hash_sees`](xref:api#pipekit_ops.testing.assert_hash_sees) test an operator.

**Read more.** [Peng (2011)](https://doi.org/10.1126/science.1213847) on reproducible computational research, and [Sandve et al. (2013)](https://doi.org/10.1371/journal.pcbi.1003285) on its ten simple rules.

**Where it breaks.** A hash sees only what is in the record. An operator that holds a trained model or a large array outside its config needs that state digested too, and when it is not, two different models share a hash; pipekit warns with `UnhashableStateWarning` when it can tell. The cache has a known hole of the same kind: today it keys a container of arrays by a shortened text form, so two different inputs can share an entry ([pipekit#441](https://github.com/jejjohnson/pipekit/issues/441)), and a notebook that caches dicts of arrays must key them itself until that is fixed.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | The record and its hash | noun | `pipeline_hash` (primitive) | sea temperature of one basin | `dumps`, `loads`, `pipeline_hash`, `fingerprints`, sorted JSON | new |
| 2.2 ★ | Cache by hash: a rerun reads instead of computing | adverb | `Cache` (strategy) | sea temperature of one basin | `Cache`, `DirectoryStore`, `store_scope`, hits and misses | new |
| 2.3 | Loading a pipeline you did not write: the sandbox | verb | `loads_sandboxed` (primitive) | sea temperature of one basin | `loads_sandboxed`, `register`, the allowlist | new |
| 2.4 | Your own operator: the round-trip and hash tests | verb | `assert_round_trip` (primitive) | sea temperature of one basin | `assert_round_trip`, `assert_hash_sees`, `model_digest` | new |

(ra-ch3)=
### 3 · Arrays by dim name

**Level 2 · adjective.** Labelled: a step that names its dims runs on any array.

**ELI5.** A table of temperatures can be stored with the months down the side and the places along the top, or the other way round, and in several kinds of computer table. A step that says "average over the months" should work whichever way round the table is and whatever kind it is. Calling the sides by name, instead of first or second, lets one step work on all of them.

**What it is.** The first notebook writes array steps by dim name (select, reduce, coarsen, window, quantile) and runs the same pipeline on a NumPy array, a JAX array and an xarray DataArray. The second wraps one array function once, with a signature of its core dims, and runs it on raw arrays and on every named carrier. The third moves data between NumPy and JAX on purpose, and turns on the guard that reports every move that happens by accident.

**The essence.** A step that names its dims instead of counting axes runs on every carrier unchanged, and the same code serves NumPy for a quick look, JAX for speed and gradients, and xarray for labelled output.

**Objectives.** By the end of the chapter you can:

- write a pipeline of named-dim operators and run it on three carriers;
- wrap a kernel once with a core-dim signature and apply it everywhere;
- find the step that moves data between NumPy and JAX.

**Symbols.** A dim is named in roman type, such as $\mathrm{time}$, $\mathrm{lat}$ and $\mathrm{lon}$, and $b$ is the size of a block.

**Key equations**

- A reduction by name: $\bar{T} = \mathrm{mean}_{\mathrm{time}}(T)$, whatever the position of $\mathrm{time}$
- A kernel signature: $(\mathrm{time}) \to ()$ maps over every other dim of the carrier
- Coarsening by blocks of $b$: $\bar{T}_{j} = \frac{1}{b} \sum_{i = bj}^{bj + b - 1} T_i$ along one named dim

**Under the hood.** pipekit-array's operators, among them [`Sel`](xref:api#pipekit_array.operators.Sel), [`Reduce`](xref:api#pipekit_array.operators.Reduce), [`Coarsen`](xref:api#pipekit_array.operators.Coarsen), [`Window`](xref:api#pipekit_array.operators.Window) and [`Quantile`](xref:api#pipekit_array.operators.Quantile); [`KernelSpec`](xref:api#pipekit_array.kernels.KernelSpec) and [`KernelOp`](xref:api#pipekit_array.kernels.KernelOp) for one kernel on every carrier; [`from_xarray`](xref:api#pipekit_array.bridges.xarray.from_xarray) for xarray. [`guard`](xref:api#pipekit_ops.guard) and [`to_backend`](xref:api#pipekit_ops.to_backend) report and make the moves.

**Read more.** The [tour of the six areas](tour-array.md), [carriers and backends](guides/carriers-and-backends.md), and [guards](guards.md).

**Where it breaks.** A name only helps if every carrier agrees on it. One file calls the dim `time` and another `t`, or one product stores longitude from 0 to 360 and another from −180 to 180, and a step by name either fails or silently matches the wrong things. Rename dims once, at the edge where data comes in.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | Dims by name on NumPy, JAX and xarray | adjective | `DimArray` (structure) | sea temperature of one basin | `DimArray`, `Sel`, `Reduce`, `Coarsen`, `Window`, `from_xarray` | rework, [tour](tour-array.md) |
| 3.2 | One kernel on every carrier | adjective | `KernelOp` (structure) | sea temperature of one basin | `KernelSpec`, `KernelOp`, `elementwise`, the einx bridge | new |
| 3.3 | NumPy or JAX, and the guard that reports a move | adverb | `guard` (strategy) | sea temperature of one basin | `guard`, `backend_of`, `to_backend`, `jit_report` | rework, [guards](guards.md) |

(ra-part-2)=
## Part II · Many runs

*How do you run one step a thousand times, and keep going when some of them fail?*

**What it is.** Chapter 4 maps a step over many inputs, on threads, processes or an event loop, keeps the window of work bounded, collects failures instead of stopping, and folds a long stream into one result. Chapter 5 builds loops that end on a condition, on a schedule, at a deadline or on a signal, and that can be picked up where they stopped.

**The essence.** A long experiment is a loop or a map over a step; make each failure a value instead of a crash, and make each stop a state that can be resumed.

**Objectives.** By the end of the part you can:

- run a step over a thousand regions in parallel and get every failure back with the results;
- fold forty years of files into one statistic in one pass;
- stop a run on a deadline or a signal, and resume it from where it stopped.

(ra-ch4)=
### 4 · One input, then a thousand

**Level 2 · verb.** Repeat the step over a thousand inputs.

**ELI5.** Working out the average summer temperature of one stretch of sea takes a minute; doing it for a thousand stretches takes all day unless many people work at once. But if one stretch has a broken file, you don't want everyone to stop and go home. You want a list at the end: these 997 are done, these three failed, and here is why.

**What it is.** The first notebook maps the step of chapter 1 over a thousand regions on a pool of threads and then of processes, with a bounded number of items in flight, and gets the results back in input order. The second makes failures values: it collects them instead of raising, retries a flaky download with backoff, abandons a call that hangs, and quarantines a bad input. The third folds a stream of monthly files into a climatology in one pass, in parallel chunks combined at the end, and reads ahead of the consumer.

**The essence.** A map holds at most a fixed window of work, returns results in order and reports each failure in its slot, so one bad input costs one slot and not the run.

**Objectives.** By the end of the chapter you can:

- map an operator over many inputs on any executor, with a bounded window;
- collect, retry, time out and quarantine failures;
- fold a long stream into one statistic in parallel chunks.

**Symbols.** $x_1, \dots, x_n$ are the inputs, $W$ the window of items in flight, and $e$ the identity of a fold.

**Key equations**

- A map: $y_i = o(x_i)$ for $i = 1, \dots, n$, in input order, with at most $W$ items held at once
- A fold over chunks: $a = c(\dots c(c(e, f(C_1)), f(C_2)) \dots)$, equal to the plain fold when the step is associative and $e$ its identity
- A running mean, the fold of a climatology: $\bar{T}_k = \bar{T}_{k-1} + (T_k - \bar{T}_{k-1}) / k$

**Under the hood.** [`Map`](xref:api#pipekit_ops.Map) with `executor`, `max_in_flight` and `on_error`, its shortcuts [`ThreadMap`](xref:api#pipekit_ops.ThreadMap) and [`ProcessMap`](xref:api#pipekit_ops.ProcessMap), and [`MapError`](xref:api#pipekit_ops.MapError) with its [`Failed`](xref:api#pipekit_ops.Failed) slots. [`Retry`](xref:api#pipekit_ops.Retry), [`Timeout`](xref:api#pipekit_ops.Timeout), [`RateLimit`](xref:api#pipekit_ops.RateLimit), [`Try`](xref:api#pipekit_ops.Try) and [`Quarantine`](xref:api#pipekit_ops.Quarantine) handle failure; [`Fold`](xref:api#pipekit_ops.Fold) and [`Prefetch`](xref:api#pipekit_ops.Prefetch) handle streams.

**Read more.** [ETL over many regions](tutorials/etl-regions.md), and the [execution page](design-ops/api/execution.md) of the design.

**Where it breaks.** A process pool sends each item and the operator to another process, so the operator must pickle; a step that holds an open file, a lock or a lambda fails there and not on threads, which is why the map checks it first. A fold in parallel chunks equals the serial fold only when the combining step is associative: a running mean combined as a plain mean of chunk means is wrong when the chunks have different lengths.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Map over regions with a bounded window | verb | `Map` (structure) | regions of the basin | `Map`, executors, `max_in_flight`, input order | rework, [ETL over many regions](tutorials/etl-regions.md) |
| 4.2 ★ | Failures that do not stop the run | adverb | `Retry` (strategy) | regions of the basin | `on_error="collect"`, `MapError`, `Retry`, `Timeout`, `Quarantine` | new |
| 4.3 | Fold and Prefetch: forty years of files in one pass | verb | `Fold` (structure) | sea temperature of one basin | `Fold`, associativity, `Prefetch`, a running climatology | new |

(ra-ch5)=
### 5 · Loops that stop and resume

**Level 2 · verb.** Stop the loop, and pick it up again.

**ELI5.** A long job on a shared computer gets stopped: the time you booked runs out, or someone needs the machine. If the job wrote down where it was, it can start again from there tomorrow instead of from the beginning. And some jobs should stop by themselves, when the answer has stopped changing, or check on themselves every so often without being asked.

**What it is.** The first notebook runs a step until a condition holds, and stops it early from inside with a `Stop` that says whether the run finished or can be resumed, then resumes it from the returned state. The second fires stages on a schedule: every $n$ calls, every interval of model time, every so many seconds of wall clock, and combinations of these. The third gives a run a deadline and a signal handler, kills it, and picks it up from its last state.

**The essence.** A stop is a value with a reason: complete, or resumable from a good state. A loop that returns its state on every stop can always be continued.

**Objectives.** By the end of the chapter you can:

- run a step until a condition holds, with a cap on the iterations;
- end a run early with a resumable stop, and continue it;
- schedule stages by calls, by model time and by wall clock, and combine schedules.

**Symbols.** $t_k$ is the model time at call $k$, $\Delta$ an interval and $t_0$ its origin.

**Key equations**

- Until: $x_{i+1} = o(x_i)$, returning $x_k$ for the least $k$ with $\mathrm{pred}(x_k)$, $k \leq k_{\max}$
- Due every interval of model time: $c(t) = \lfloor (t - t_0) / \Delta \rfloor$, due at call $k$ when $c(t_k) > c(t_{k-1})$
- A deadline: a resumable stop at the first call with elapsed wall time at least $s$

**Under the hood.** [`Until`](xref:api#pipekit_ops.Until) and [`Stop`](xref:api#pipekit_ops.Stop); the schedules [`EveryN`](xref:api#pipekit_ops.EveryN), [`EveryInterval`](xref:api#pipekit_ops.EveryInterval) and [`EveryWallSeconds`](xref:api#pipekit_ops.EveryWallSeconds), combined with [`AnyOf`](xref:api#pipekit_ops.AnyOf) and [`AllOf`](xref:api#pipekit_ops.AllOf); [`Deadline`](xref:api#pipekit_ops.Deadline) and [`StopOnSignal`](xref:api#pipekit_ops.StopOnSignal), opened and closed by [`opened`](xref:api#pipekit_ops.opened).

**Read more.** [Patterns](patterns.md), and the loop-control decisions in the [design of pipekit-ops](design-ops/decisions.md).

**Where it breaks.** A resumable stop is only as good as the state it returns. A run whose state lives partly outside the carrier, such as a random generator that is not in the state or a file opened in append mode, resumes to a different run than the one that was stopped, and nothing fails to say so. Put every piece of state in the carrier or the carry state, and test a resume against an uninterrupted run.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Until, Stop and a run that resumes | verb | `Until` (structure) | sea temperature of one basin | `Until`, `Stop(resumable=…, complete=…)`, resuming | new |
| 5.2 | When a stage is due: schedules and their combinations | adverb | `EveryN` (strategy) | sea temperature of one basin | `EveryN`, `EveryInterval`, `EveryWallSeconds`, `AnyOf`, `AllOf` | new |
| 5.3 | Deadlines and signals: a job that is killed and picks up | adverb | `Deadline` (strategy) | sea temperature of one basin | `Deadline`, `StopOnSignal`, `opened` | new |

(ra-part-3)=
## Part III · Simulation

*How do you run a model forward in time, fast, many times, and for years?*

**What it is.** Chapter 6 writes one step of a model as a forward model and runs it as a cycle. Chapter 7 compiles the whole run to one scan and differentiates through it. Chapter 8 runs an ensemble of initial states and an ensemble of parameters. Chapter 9 runs a model for years in chunks, with monitors, checkpoints and restarts, and describes a run in a spec file.

**The essence.** A simulation is one step applied $n$ times to a state; the same step can be looped in Python, scanned in JAX, mapped over members or chunked over years, and the step does not change.

**Objectives.** By the end of the part you can:

- write a model step that plugs into every loop of pipekit;
- run a rollout as one compiled scan and take its gradient within a memory budget;
- run an ensemble of states or of parameters, cached by hash;
- run a long simulation in chunks, watch it and restart it.

(ra-ch6)=
### 6 · A simulation is a cycle

**Level 2 · noun phrase.** A simulation, as a step and the state it threads through time.

**ELI5.** The sea remembers its warm and cold patches for a few months, and the weather keeps nudging them at random. A model of that has one rule: next month's patch is a bit less warm than this month's, plus a random kick. Apply the rule a hundred times and you have a century of sea temperature. The rule is the model; applying it again and again is the run.

**What it is.** The first notebook writes Hasselmann's stochastic climate model as a forward model, a step with a time step and a state signature, and runs it as a cycle that keeps a history every so many steps; the result is the red noise of real sea temperature. The second composes models (a slab ocean, then a coupling to a second field) into one forward model, and controls the history the cycle keeps.

**The essence.** A forward model is a step and its time step; the cycle threads the state through it $n$ times and keeps what you ask, so a model library plugs into every loop by satisfying one protocol.

**Objectives.** By the end of the chapter you can:

- write a model step as a forward model, from a plain function or a class;
- run it as a cycle with a history stride;
- compose forward models in sequence.

**Symbols.** $\lambda$ is the rate at which an anomaly is forgotten (one over its memory) and $\sigma$ the strength of the random forcing.

**Key equations**

- Hasselmann's model: $\mathrm{d}T = -\lambda T \mathrm{d}t + \sigma \mathrm{d}W$
- One step of it: $T_{t+1} = (1 - \lambda \Delta t) T_t + \sigma \sqrt{\Delta t} \xi_t$
- The red spectrum it makes: $P(\omega) = \sigma^2 / (\lambda^2 + \omega^2)$, flat below $\omega = \lambda$ and falling as $\omega^{-2}$ above it

**Under the hood.** The [`ForwardModel`](xref:api#pipekit_cycle.ForwardModel) protocol, [`CallableForward`](xref:api#pipekit_cycle.CallableForward) for a plain function and [`CompositeForward`](xref:api#pipekit_cycle.CompositeForward) for a chain; [`Cycle`](xref:api#pipekit_cycle.Cycle) with `save_history` and `history_stride`. sesmax's models satisfy the same protocol.

**Read more.** [Hasselmann (1976)](https://doi.org/10.1111/j.2153-3490.1976.tb00696.x) for the model, and [Frankignoul and Hasselmann (1977)](https://doi.org/10.1111/j.2153-3490.1977.tb00740.x) for its application to sea-surface temperature anomalies.

**Where it breaks.** The explicit step is stable only while $\lambda \Delta t < 2$, and it damps correctly only while $\lambda \Delta t$ is well below 1; a monthly step for a mixed layer that forgets in a week gives an anomaly that flips sign every month. A cycle runs whatever step it is given, so this is the model's to check, not the loop's.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | A model step as a forward model, a run as a cycle | noun phrase | `Cycle` (model) | Hasselmann's stochastic climate model | `ForwardModel`, `CallableForward`, `Cycle`, red noise | new |
| 6.2 | Composite models and the history a run keeps | noun | `CompositeForward` (model) | Hasselmann's stochastic climate model | `CompositeForward`, `save_history`, `history_stride` | new |

(ra-ch7)=
### 7 · The whole run under one jit

**Level 2 · adverb.** Compiled as one scan, with a price for the gradient.

**ELI5.** Asking a fast machine to do one small sum at a time wastes it; most of the time goes on handing over each sum. If you hand over the whole list of a hundred steps at once, it can plan the work and run it in one go. And if you want to know how a change at the start would change the end, the machine can work that out too, if it remembers enough of the run, or works parts of it out again.

**What it is.** The first notebook runs the model of chapter 6 inside one `jax.lax.scan`, as a stateful cycle and as a rollout that keeps every $k$-th state, and compares the time with the Python loop. The second takes the gradient of a score at the end of the run with respect to the damping rate, and trades memory for time: store every step, rematerialise in chunks of $\sqrt{n}$, or truncate the gradient after a few steps; it then names the five adjoint strategies pipekit-cycle defines for libraries to interpret. The third writes an operator whose fields are Equinox fields, so it is a pytree, and checks it with the contract test.

**The essence.** A cycle written as a pytree operator compiles to one scan, and reverse mode through it costs memory in proportion to the steps it stores; checkpointing buys that memory back with one more forward pass.

**Objectives.** By the end of the chapter you can:

- run a rollout as one compiled scan, with a history;
- differentiate through it, and choose between storing, checkpointing and truncating;
- write a JAX-native operator and check its contract.

**Symbols.** $J$ is a scalar score of the run, $n$ the number of steps and $k$ the steps a truncated gradient keeps.

**Key equations**

- The gradient through the run: $\partial J / \partial \lambda = \sum_{t} (\partial J / \partial T_n) (\prod_{t' > t} \partial T_{t'} / \partial T_{t'-1}) (\partial T_t / \partial \lambda)$
- Memory of reverse mode: $O(n)$ states stored, $O(\sqrt{n})$ with checkpoints every $\sqrt{n}$ steps, at the cost of one extra forward pass
- A truncated gradient keeps only the last $k$ factors of the product, which is biased but $O(k)$ in memory

**Under the hood.** [`ScanCycle`](xref:api#pipekit_jax.ScanCycle) with `checkpoint` and `truncate`, and [`Rollout`](xref:api#pipekit_jax.Rollout); [`JaxOperator`](xref:api#pipekit_jax.JaxOperator) and [`check_jax_operator`](xref:api#pipekit_jax.testing.check_jax_operator). The adjoint strategies [`DirectAdjoint`](xref:api#pipekit_cycle.DirectAdjoint), [`RecursiveCheckpointAdjoint`](xref:api#pipekit_cycle.RecursiveCheckpointAdjoint), [`TruncatedAdjoint`](xref:api#pipekit_cycle.TruncatedAdjoint), [`ImplicitAdjoint`](xref:api#pipekit_cycle.ImplicitAdjoint) and [`BacksolveAdjoint`](xref:api#pipekit_cycle.BacksolveAdjoint) are records that the model and solver libraries read; [`jit_report`](xref:api#pipekit_ops.jit_report) says which steps of a pipeline can be traced.

**Read more.** [Griewank (1992)](https://doi.org/10.1080/10556789208805505) on checkpointing for reverse mode, and [Bolte et al. (2023)](https://arxiv.org/abs/2305.13768) on one-step differentiation of iterative algorithms.

**Where it breaks.** Through a chaotic model the gradient over a long run is exact and useless: it grows exponentially with the length of the run, so a gradient over a year of a turbulent ocean is dominated by noise. The Hasselmann model is damped, so its gradients behave; truncation is the usual remedy for the others, and it changes the question the gradient answers.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | ScanCycle and Rollout: n steps in one scan | adverb | `ScanCycle` (model) | Hasselmann's stochastic climate model | `ScanCycle`, `Rollout`, `run` with a history, compile time | new |
| 7.2 ★ | Gradients through a rollout: store, checkpoint or truncate | adverb | `RecursiveCheckpointAdjoint` (strategy) | Hasselmann's stochastic climate model | reverse mode, `checkpoint`, `truncate`, the five adjoint records | new |
| 7.3 | JaxOperator and its contract check | noun | `JaxOperator` (structure) | Hasselmann's stochastic climate model | `JaxOperator`, pytree fields, `check_jax_operator`, `jit_report` | new |

(ra-ch8)=
### 8 · Ensembles and perturbed parameters

**Level 2 · noun phrase.** Many simulations at once.

**ELI5.** One run of a random model is one possible history; to know what is likely you need many. You can start many runs from slightly different seas, or keep the sea and change the rule, such as how quickly it forgets. Each run is cheap alone; the trick is to run them together, and never to run the same one twice.

**What it is.** The first notebook runs an ensemble of initial states, first as a loop over members and then as one vmapped scan, and reads the spread of the ensemble against time. The second runs a perturbed-parameter ensemble: a grid of damping rates and forcing strengths, mapped over a pool of workers, each member cached under the hash of its config, so a second sweep with a few more points runs only the new ones.

**The essence.** An ensemble of states is one compiled program over a member axis; an ensemble of parameters is a map over configs, and the hash of each config makes the ensemble grow without recomputing.

**Objectives.** By the end of the chapter you can:

- run an ensemble with a loop and with `vmap`, and say when each fits;
- run a perturbed-parameter ensemble over a grid, in parallel and cached;
- read the spread of an ensemble against time.

**Symbols.** $T^{(m)}$ is member $m$ of $M$, and $\Lambda$ a grid of parameter settings.

**Key equations**

- The spread: $s_t^2 = \frac{1}{M - 1} \sum_{m} (T_t^{(m)} - \bar{T}_t)^2$
- For Hasselmann's model the spread grows towards its stationary value: $s_t^2 \to \sigma^2 / (2 \lambda)$
- A parameter grid: $\Lambda = \{\lambda_i\} \times \{\sigma_j\}$, one run per point, keyed by $h(\theta_{ij})$

**Under the hood.** [`EnsembleCycle`](xref:api#pipekit_cycle.EnsembleCycle) loops members and [`EnsembleScanCycle`](xref:api#pipekit_jax.EnsembleScanCycle) vmaps them; [`ParameterGrid`](xref:api#pipekit_train.ParameterGrid) spans the grid, [`Map`](xref:api#pipekit_ops.Map) runs it and [`Cache`](xref:api#pipekit_ops.Cache) skips what was run.

**Read more.** The long runs and their ensembles are in sesmax's [chapter 11](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch11).

**Where it breaks.** A vmapped ensemble shares one compiled program, so a member that needs a different number of steps or a different time step, such as one that has to step more finely, cannot be expressed; every member runs the same steps. A perturbed-parameter ensemble over a grid grows as the product of the axes, and four parameters at ten values each is already ten thousand runs.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | An ensemble of initial states, looped and vmapped | noun phrase | `EnsembleScanCycle` (model) | Hasselmann's stochastic climate model | `EnsembleCycle`, `EnsembleScanCycle`, spread against time | new |
| 8.2 ★ | A perturbed-parameter ensemble: a grid, a map and a cache | noun phrase | `ParameterGrid` (structure) | Hasselmann's stochastic climate model | `ParameterGrid`, `Map`, `Cache`, a grid that grows | new |

(ra-ch9)=
### 9 · Long runs

**Level 2 · adverb.** In chunks, for runs that take years.

**ELI5.** A model of a whole ocean basin run for twenty years takes days, and something always goes wrong on the way: the machine is needed elsewhere, a number blows up, the disk fills. So you run it a year at a time, look at it after each year, save it every so often, and when it stops you start again from the last save. You also write the whole setup down in one file, so the run can be done again exactly.

**What it is.** The first notebook runs a wind-driven gyre for years in chunks: after each chunk it asks its monitors (non-finite values, energy growth, a steady state), saves a checkpoint on a schedule into numbered files a crash cannot corrupt, and restarts from the last one without a jump. The second writes the run as a spec file (model, time stepping, output and scenario), runs it from the command line, and loads the same spec to run it again.

**The essence.** A long run is a cycle of chunks; after each chunk the monitors judge it and the schedules decide what to save, and a spec file plus a checkpoint is all it takes to continue or repeat it.

**Objectives.** By the end of the chapter you can:

- run a model in chunks with monitors and checkpoints, and restart it;
- describe a run in a spec file and run it from the command line;
- tell a stop that ended a run from one that can be resumed.

**Symbols.** $c$ is a chunk index and $\tau_c$ the model time at its end.

**Key equations**

- A chunked run: $T(\tau_{c+1}) = \mathcal{M}_{\tau_c \to \tau_{c+1}}(T(\tau_c))$, with the monitors and the due stages run after each chunk
- A checkpoint is due at chunk $c$ when the schedule's count $\lfloor (\tau_c - \tau_0) / \Delta \rfloor$ moves

**Under the hood.** sesmax-experiment's `run_chunks`, its monitors (`NonFiniteMonitor`, `EnergyGrowthMonitor`, `SteadyStateMonitor`) and its schedules, which are pipekit operators combined with `AnyOf`; `RunSpec`, `load_yaml` and the command line of `sesmax_experiment.sim`. Underneath, pipekit's [`StepStore`](xref:api#pipekit_experiment.StepStore) writes the numbered files and [`Stop`](xref:api#pipekit_ops.Stop) ends a chunk early.

**Read more.** sesmax's [chapter 11](https://jejjohnson.github.io/sesmax/tutorials/#pib-ch11) runs the same gyre for its physics; this chapter is about the run.

**Where it breaks.** A restart is exact only if everything the model carries is in the checkpoint. A model that keeps the previous step's tendency (Adams–Bashforth) or a random generator outside its state restarts with a small jump that a monitor will not flag, so compare a restarted run with an uninterrupted one at the same time before trusting it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Years in chunks: monitors, checkpoints and a restart | adverb | `sesmax_experiment.run.run_chunks` (algorithm) | a wind-driven gyre | `run_chunks`, monitors, schedules, `StepStore`, restart | new, with sesmax-experiment |
| 9.2 | A scenario as a spec file, and the command line | noun | `sesmax_experiment.sim.RunSpec` (structure) | a wind-driven gyre | `RunSpec`, `ScenarioSpec`, YAML, the command line | new, with sesmax-experiment |

(ra-part-4)=
## Part IV · Analysis

*How do you turn forty years of maps into an answer that someone can check, and compare it with last year's?*

**What it is.** Chapter 10 writes an analysis (anomalies, a climatology, a trend, a model applied over a region) as one graph of operators. Chapter 11 scores a prediction against a reference with tagged scores, collects them into a report, and compares two runs by their reports. Chapter 12 climbs the benchmark ladder, from a simple model to an amortised predictor, each rung scored against the rung below it.

**The essence.** An analysis is a graph and its result is a report of tagged values; two analyses are compared by the diff of their reports and the diff of their graphs, both of which are data.

**Objectives.** By the end of the part you can:

- write an analysis as a graph with several inputs and outputs, and run it on any carrier;
- score a prediction with tagged scores, filter the report by what a score can see, and diff two reports;
- run a benchmark over rungs and levels, and say which reference each rung is scored against.

(ra-ch10)=
### 10 · An analysis is a graph

**Level 2 · noun.** An analysis, as a graph with shared nodes.

**ELI5.** To say whether this summer's sea was unusually warm, you need to know what a usual summer is, take it away from this one, and look at what is left, region by region. Each of those is a step, and some steps need two things at once, such as this summer and the usual summer. Drawing the steps as boxes with arrows between them makes the whole analysis one thing you can run, check and change.

**What it is.** The first notebook writes the anomaly analysis of the basin as one graph: a climatology from the base years, the anomaly of each month, a linear trend and the regions where the anomaly is largest, with the climatology computed once and used twice. The second cuts a large field into patches, runs a model over them in padded batches of one size, and fits a scikit-learn model over named dims. The third applies a trained model over a region as a pipeline, from reading the inputs to writing the map.

**The essence.** An analysis with shared intermediate results is a graph, not a line; writing it as one makes each intermediate a named node that is computed once, printed, cached and replaced on its own.

**Objectives.** By the end of the chapter you can:

- write an analysis with several inputs and outputs as a `Graph`;
- run a model over a large field in padded batches of fixed size;
- apply a trained model over a region as one pipeline.

**Symbols.** $c(d)$ is the climatology on day of year $d$, $T'$ the anomaly, and $\beta$ a linear trend.

**Key equations**

- The climatology from base years $\mathcal{T}_b$: $c(d) = \langle T_t \rangle_{t \in \mathcal{T}_b, d(t) = d}$
- The anomaly: $T'_t = T_t - c(d(t))$
- The trend: $\hat{\beta} = \mathrm{argmin}_{\alpha, \beta} \sum_t (T'_t - \alpha - \beta t)^2$

**Under the hood.** [`Graph`](xref:api#pipekit_ops.Graph), [`Input`](xref:api#pipekit_ops.Input) and [`Node`](xref:api#pipekit_ops.Node) wire the analysis, with pipekit-array's [`Reduce`](xref:api#pipekit_array.operators.Reduce), [`BatchAlong`](xref:api#pipekit_array.operators.BatchAlong) and [`Pad`](xref:api#pipekit_array.operators.Pad), and the scikit-learn bridge [`Estimator`](xref:api#pipekit_array.bridges.sklearn.Estimator). The climatology and the trend come from diagnostix (`diagnostix.climate`) or xrops; this chapter is about how they are wired, not how they are computed.

**Read more.** [Build a bigger graph](tutorials/anomaly-graph.md), [patch inference in padded batches](tutorials/padded-batches.md), [a scikit-learn model over named dims](tutorials/sklearn-named-dims.md) and [run inference](tutorials/inference.md). The scores themselves are in [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/).

**Where it breaks.** A graph makes it easy to compute a statistic once and use it everywhere, including where it should not be used: a climatology computed from all years and fed to a test-year anomaly leaks the test years into the analysis. The graph records the wiring, so the leak is visible in the diagram, but nothing stops it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | Anomalies, a climatology and a trend as one pipeline | noun | `Graph` (structure) | sea temperature of one basin | `Graph`, `Input`, a node used twice | rework, [a bigger graph](tutorials/anomaly-graph.md) |
| 10.2 | Patches in padded batches, and a scikit-learn model over named dims | adverb | `BatchAlong` (structure) | sea temperature of one basin | `BatchAlong`, `Pad`, `Estimator`, `sample_dims` | exists, [padded batches](tutorials/padded-batches.md), [scikit-learn](tutorials/sklearn-named-dims.md) |
| 10.3 | A trained model over a region, as a pipeline | verb | — | sea temperature of one basin | a model operator inside a pipeline, reading and writing | exists, [run inference](tutorials/inference.md) |

(ra-ch11)=
### 11 · Scores you can diff

**Level 2 · verb.** Score a run, and compare it with another.

**ELI5.** A school report gives many marks, and each mark says what it is for: spelling, sums, drawing. Last year's report and this year's can be laid side by side, and the marks that changed stand out. A forecast's report is the same: each score says what it measures and what kind of mistake it can catch, so you can pick out the ones you care about and see what changed since the last version.

**What it is.** The first notebook wraps scores as scorers, each tagged with the unit it scores (a field, a statistic, a trajectory, an event, a budget), the lens through which it sees a failure (point-wise, probabilistic, spectral, structural, detection, physical) and the stages of a model's life where it may run, and collects them into an evaluation report. The second compares two runs: it filters each report by lens, diffs them, ranks the methods by one score, and hashes each report, so a report that did not change has the same hash.

**The essence.** A score is a tagged value; a report of tagged values can be filtered by what each score can see, diffed against a baseline and named by its hash.

**Objectives.** By the end of the chapter you can:

- wrap a metric as a tagged scorer and run a set of them on one prediction;
- filter a report by unit, lens or stage, and diff it against a baseline;
- rank methods by one score with the others as tie-breakers.

**Symbols.** $\hat{T}$ is a prediction and $T$ its reference; $u_k$, $\ell_k$ and $\mathcal{S}_k$ are the unit, the lens and the stages of scorer $k$.

**Key equations**

- An evaluation: $\mathcal{R}(\hat{T}, T) = \{(k, m, s_{k,m}(\hat{T}, T), (u_k, \ell_k, \mathcal{S}_k))\}$ over scorers $k$ and their metrics $m$
- The diff against a baseline report $\mathcal{R}_0$: every key whose value differs, as a pair (old, new)
- The report's hash over its entries, references and config, independent of their order and of the time it was made

**Under the hood.** [`Scorer`](xref:api#pipekit_evaluate.Scorer), [`MetricScorer`](xref:api#pipekit_evaluate.MetricScorer), [`ScorerTags`](xref:api#pipekit_evaluate.ScorerTags), [`Unit`](xref:api#pipekit_evaluate.Unit), [`Lens`](xref:api#pipekit_evaluate.Lens), [`Stage`](xref:api#pipekit_evaluate.Stage) and [`tags_of`](xref:api#pipekit_evaluate.tags_of); [`evaluate`](xref:api#pipekit_evaluate.evaluate) and [`EvaluationReport`](xref:api#pipekit_evaluate.EvaluationReport) with `filter`, `diff`, `rank` and `content_hash`. The metrics come from diagnostix and xrops.

**Read more.** The [quickstart of pipekit-evaluate](quickstart/quickstart-evaluate.md), and [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/) for which scores to put in a report and why.

**Where it breaks.** A diff compares values, not their uncertainty. Two training seeds of the same model give two reports whose diff is full of changes that mean nothing, so a diff between versions says what moved, and only a spread over seeds or a significance test says whether it moved for a reason.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | Scorers, tags and the evaluation report | verb | `evaluate` (primitive) | sea temperature of one basin | `MetricScorer`, `Unit`, `Lens`, `Stage`, `evaluate`, `EvaluationReport` | rework, [quickstart](quickstart/quickstart-evaluate.md) |
| 11.2 ★ | Two runs compared: filter, diff, rank and the report's hash | verb | `EvaluationReport` (structure) | sea temperature of one basin | `filter`, `diff`, `rank`, `content_hash` | new |

(ra-ch12)=
### 12 · The benchmark ladder

**Level 2 · verb.** Rank methods, each against the simplest truth it has.

**ELI5.** To judge a clever new method, you first try the simplest one that could work, then the careful slow method that is as good as you know how to make, then the fast copy of it, and so on. Each one is checked against the one below it: the fast copy is good if it agrees with the slow careful one, not if it agrees with the truth you never have. A ladder like that tells you where on the way things went wrong.

**What it is.** The first notebook builds a task (a prior, a simulator, an observation operator and data at each level from scattered observations to a reanalysis) and runs a benchmark over its rungs: a simple model, model-based inference, an emulator, inference with the emulator, an amortised predictor and an improved model. The second reads the reference rule, which says what each rung is scored against on each axis: the known parameters, the simulator's output, the oracle posterior or the best validated rung below.

**The essence.** Each rung of the ladder is scored against the simplest thing that is ground truth for it; the oracle (usually the richest model-based inference) is the reference for the rungs that imitate it.

**Objectives.** By the end of the chapter you can:

- write a benchmark task and fill the cube of levels, rungs and complexities;
- say which reference each rung is scored against, and change the rule;
- rank the cells of a benchmark report.

**Symbols.** $r = 1, \dots, 6$ is a rung, $L0$ to $L4$ a data level, and $\theta$ the parameters of the task.

**Key equations**

- The cube: one cell per (level, rung, complexity), each an estimate $q_r(\theta \mid \vect{y})$ scored against its reference
- The staged references: rung 2 against the known $\theta$, rung 3 against the simulator's output, rungs 4 and 5 against the oracle posterior, rung 6 against the best validated rung below

**Under the hood.** [`Task`](xref:api#pipekit_evaluate.Task), [`Prior`](xref:api#pipekit_evaluate.Prior), [`Estimator`](xref:api#pipekit_evaluate.Estimator), [`Estimate`](xref:api#pipekit_evaluate.Estimate), [`Oracle`](xref:api#pipekit_evaluate.Oracle), [`Benchmark`](xref:api#pipekit_evaluate.Benchmark), [`Cell`](xref:api#pipekit_evaluate.Cell), [`BenchmarkReport`](xref:api#pipekit_evaluate.BenchmarkReport) and [`ReferenceRule`](xref:api#pipekit_evaluate.ReferenceRule). The task's simulator and observation operator are pipekit-cycle's protocols.

**Read more.** The six rungs are the six steps of the GeoStack's modeling cycle, from a simple model to amortised inference; [Cranmer et al. (2020)](https://doi.org/10.1073/pnas.1912789117) on why the oracle of simulation-based inference is the exact posterior.

**Where it breaks.** A rung scored against the rung below inherits its errors: an emulator that copies a biased oracle perfectly scores perfectly. The known-truth reference beside the oracle catches that for the amortised rung; for the others, the ladder says how faithfully each rung imitates the one below, not whether the bottom is right.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Tasks, rungs and the oracle: the benchmark cube | noun | `Benchmark` (model) | Hasselmann's stochastic climate model | `Task`, `Estimator`, `Oracle`, `Benchmark`, levels and rungs | new |
| 12.2 | Which reference each rung is scored against | noun | `ReferenceRule` (strategy) | Hasselmann's stochastic climate model | `ReferenceRule`, staged and complexity axes, further references | new |

(ra-part-5)=
## Part V · Reanalysis

*How do you combine a model and decades of observations into one consistent record, and test an observing system before it is built?*

**What it is.** Chapter 13 builds the forecast–analysis cycle and its ensemble and windowed forms. Chapter 14 runs a reanalysis as a production job: decades of windows, cached, stored, restartable and recorded, and compares two versions of it. Chapter 15 runs an observing-system simulation experiment, in which a model run plays the truth and synthetic observations test what a new array of buoys would add.

**The essence.** A reanalysis is a cycle of forecasts and analyses run over decades with one frozen system, and everything about it that must be reproduced (the model, the observations, the analysis, the code) goes into its record.

**Objectives.** By the end of the part you can:

- write a DA cycle from a forward model, an observation operator and an analysis step, and make it an ensemble or a window;
- run a long reanalysis in windows that can be cached, stopped and restarted, with a record of what was assimilated;
- run an observing-system experiment and say whether a new observing system helps.

(ra-ch13)=
### 13 · Forecast, then analysis

**Level 2 · verb.** Forecast, then correct.

**ELI5.** A weather forecaster makes a guess for tomorrow from today, then tomorrow looks at the thermometers and corrects the guess, then makes the next guess from the corrected one. The model makes the guess; the thermometers correct it; the correction is how much to trust each. Doing this every day, again and again, keeps the model close to the real sea.

**What it is.** The first notebook cycles the Hasselmann model with a few hundred synthetic buoys: a forecast, an observation operator that reads the field at the buoys, and an analysis step that corrects the forecast. The second makes it an ensemble cycle, in which the analysis step receives every member and inflation and localisation plug in as protocols. The third assimilates whole windows at once: a smoother over a window, sliding windows, and back-and-forth nudging, which runs the model forward and backward over a window until the start stops changing.

**The essence.** A DA cycle is a cycle whose step is a forecast followed by an analysis; pipekit holds the loop and the protocols, and the analysis itself comes from the library that writes it.

**Objectives.** By the end of the chapter you can:

- write a DA cycle from a forward model, an observation operator and an analysis step;
- run an ensemble cycle with an inflator and a localiser as protocols;
- assimilate by windows, and run back-and-forth nudging.

**Symbols.** $\mat{K}$ is the gain of an analysis, $\mathcal{M}$ the forward model, and $W$ the length of a window in steps.

**Key equations**

- The forecast: $T^f_{t} = \mathcal{M}(T^a_{t-1})$
- The analysis: $T^a_t = T^f_t + \mat{K} (\vect{y}_t - \mathcal{H}(T^f_t))$
- Back-and-forth nudging: forward $\dot{T} = \mathcal{M}(T) + K (\vect{y} - \mathcal{H}(T))$, backward $\dot{\tilde{T}} = \mathcal{M}(\tilde{T}) - K' (\vect{y} - \mathcal{H}(\tilde{T}))$, repeated until the initial state stops changing

**Under the hood.** [`DACycle`](xref:api#pipekit_cycle.DACycle), [`EnsembleDACycle`](xref:api#pipekit_cycle.EnsembleDACycle), [`SmootherCycle`](xref:api#pipekit_cycle.SmootherCycle), [`WindowedCycle`](xref:api#pipekit_cycle.WindowedCycle) and [`BFNCycle`](xref:api#pipekit_cycle.BFNCycle); the observation operators [`IdentityObs`](xref:api#pipekit_cycle.IdentityObs), [`LinearObs`](xref:api#pipekit_cycle.LinearObs) and [`CallableObs`](xref:api#pipekit_cycle.CallableObs); the protocols [`AnalysisStep`](xref:api#pipekit_cycle.AnalysisStep), [`EnsembleInflator`](xref:api#pipekit_cycle.EnsembleInflator) and [`CovarianceLocalizer`](xref:api#pipekit_cycle.CovarianceLocalizer); [`DAState`](xref:api#pipekit_cycle.DAState). The analysis steps come from filterax and vardax.

**Read more.** [Run a DA cycle](tutorials/da-cycle.md) and [ensemble data assimilation](tutorials/ensemble-da.md); [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/) for the analyses; [Evensen (1994)](https://doi.org/10.1029/94JC00572) on the ensemble Kalman filter and [Auroux and Blum (2005)](https://doi.org/10.1016/j.crma.2005.05.006) on back-and-forth nudging.

**Where it breaks.** Back-and-forth nudging needs a model that can run backward, and a damped model such as Hasselmann's blows up when run backward, because damping turns into growth; the cycle refuses models that ignore the sign of the time step, but a model that accepts it and is unstable backward fails at run time. An ensemble cycle with too few members and no inflation lets its spread collapse, and from then on it ignores the observations.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | A DA cycle: forward model, observation operator, analysis step | verb | `DACycle` (model) | buoys and a satellite | `DACycle`, `LinearObs`, `AnalysisStep`, `DAState` | rework, [run a DA cycle](tutorials/da-cycle.md) |
| 13.2 ★ | Ensembles, with inflation and localisation as protocols | adverb | `EnsembleDACycle` (model) | buoys and a satellite | `EnsembleDACycle`, `EnsembleInflator`, `CovarianceLocalizer` | rework, [ensemble DA](tutorials/ensemble-da.md) |
| 13.3 | Windows: smoothers, sliding windows and back-and-forth nudging | adverb | `SmootherCycle` (model) | buoys and a satellite | `SmootherCycle`, `WindowedCycle`, `BFNCycle`, a backward model | new |

(ra-ch14)=
### 14 · A reanalysis production run

**Level 2 · noun phrase.** Thirty years of analyses, from one frozen system.

**ELI5.** A reanalysis is the best possible record of the past sea, made by running one fixed model and one fixed way of correcting it over every day of forty years, with every thermometer reading ever taken. It takes weeks to run, so it must survive stops, and people will use it for years, so it must say exactly what went into it. When a better version is made, people want to know what changed and whether it is better.

**What it is.** The first notebook runs thirty years of the basin's reanalysis as a cycle of monthly windows: each window cached under the hash of its inputs and the system, its analysis written to numbered files a crash cannot corrupt, and the run resumable from the last window after a kill. The second writes the record of the run: the code and its versions, the hash of the observations of each window, the configuration of the system and the counts of what was assimilated. The third makes a second version with one change, finds the change by comparing the two pipelines' records step by step, and diffs their scores against independent observations.

**The essence.** A reanalysis is a frozen system run over decades; freeze it by its hash, record what each window read, and two versions differ exactly where their records do.

**Objectives.** By the end of the chapter you can:

- run a long cycle in cached, stored and resumable windows;
- record the code, the configuration and the observations of every window;
- find what changed between two versions of a reanalysis, and score the difference.

**Symbols.** $w$ is a window, $\vect{y}_w$ its observations and $\theta_{\mathrm{sys}}$ the configuration of the whole system.

**Key equations**

- The key of a window: $k_w = h(\theta_{\mathrm{sys}}) \Vert h(\vect{y}_w) \Vert h(T^a_{w-1})$, so a window reruns only when its system, its observations or its start changed
- The difference between versions: $\Delta \mathcal{R} = \mathrm{diff}(\mathcal{R}_{v2}, \mathcal{R}_{v1})$, with both scored against observations neither assimilated

**Under the hood.** [`DACycle`](xref:api#pipekit_cycle.DACycle) per window, [`Cache`](xref:api#pipekit_ops.Cache) on disk, [`StepStore`](xref:api#pipekit_experiment.StepStore), [`Deadline`](xref:api#pipekit_ops.Deadline) and [`Stop`](xref:api#pipekit_ops.Stop); [`provenance`](xref:api#pipekit_experiment.provenance), [`Run`](xref:api#pipekit_experiment.Run) and [`InferenceArtifact`](xref:api#pipekit_experiment.InferenceArtifact) for the record; [`fingerprints`](xref:api#pipekit_ops.fingerprints) and [`dumps`](xref:api#pipekit_ops.dumps) to compare two systems, and [`EvaluationReport`](xref:api#pipekit_evaluate.EvaluationReport) to compare their scores.

**Read more.** [Hersbach et al. (2020)](https://doi.org/10.1002/qj.3803) on ERA5, the reanalysis whose production this chapter imitates in miniature, and vardax's [chapter 11](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch11) on cycling window after window.

**Where it breaks.** A reanalysis's record is frozen, but its observing system is not: buoys arrive, satellites launch and fail, and a jump in the record may come from the observations and not the sea. A cached window that is keyed on its observations reruns when an observation is corrected, but a diff of two versions' records shows step-level changes only through the nested fingerprints today; a node-by-node diff of two graphs is [pipekit#447](https://github.com/jejjohnson/pipekit/issues/447).

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | Thirty years in windows: cached, stored and restartable | noun phrase | `DACycle` (model) | buoys and a satellite | a cycle of windows, `Cache`, `StepStore`, `Deadline`, resume | new |
| 14.2 | What was assimilated: the provenance of a reanalysis | noun | `provenance` (primitive) | buoys and a satellite | `provenance`, `Run`, `InferenceArtifact`, observation hashes | new |
| 14.3 | Two versions of a reanalysis: diff the pipelines, diff the scores | verb | `fingerprints` (primitive) | buoys and a satellite | `fingerprints`, `dumps`, `EvaluationReport.diff` | new |

(ra-ch15)=
### 15 · Observing-system experiments

**Level 2 · verb.** Test an observing system where the truth is known.

**ELI5.** Before spending millions on a new line of buoys, you want to know whether they would make the record of the sea any better. You can't measure the real sea with buoys that don't exist, but you can pretend: let a model run play the real sea, read pretend buoys from it with pretend errors, and see how close the reanalysis gets to the pretend truth with and without them. If the new buoys don't help in the pretend world, they won't help in the real one.

**What it is.** The first notebook runs a nature run of the basin as the truth, makes synthetic observations from it with a plan of where and when to observe and a noise model, and runs a free run without assimilation as the baseline. The second groups an irregular stream of satellite passes into windows of one shape with a validity mask, so a cycle can run under one scan. The third runs the OSSE as a benchmark: the analysis error against the truth with the existing buoys and with a new array, against the free run, over a sweep of observation counts and noise levels.

**The essence.** In an OSSE the truth is known, so the analysis error is measured exactly; an observing system helps if the analysis with it beats the analysis without it, and every method must first beat the free run.

**Objectives.** By the end of the chapter you can:

- make synthetic observations from a nature run with an auditable plan and noise;
- align irregular observations to fixed-shape windows;
- run an OSSE with a free-run baseline and a sweep over the observing system.

**Symbols.** $T^{\mathrm{nat}}$ is the nature run, $T^{\mathrm{free}}$ the free run and $\mat{R}$ the covariance of the observation errors.

**Key equations**

- Synthetic observations: $\vect{y}_t = \mathcal{H}_t(T^{\mathrm{nat}}_t) + \gvect{\epsilon}_t$, with $\gvect{\epsilon}_t \sim \mathcal{N}(\vect{0}, \mat{R})$
- The analysis error: $e^a_t = \Vert T^a_t - T^{\mathrm{nat}}_t \Vert$, against the free run's $e^{\mathrm{free}}_t = \Vert T^{\mathrm{free}}_t - T^{\mathrm{nat}}_t \Vert$
- The impact of a new system: $1 - \langle e^a_{\mathrm{new}} \rangle / \langle e^a_{\mathrm{old}} \rangle$

**Under the hood.** The cycles and observation operators of [chapter 13](#ra-ch13) and the benchmark of [chapter 12](#ra-ch12). The three pieces between them are missing: an observation generator with an audit record ([pipekit#166](https://github.com/jejjohnson/pipekit/issues/166)), the alignment of irregular observations to windows ([pipekit#167](https://github.com/jejjohnson/pipekit/issues/167)), and the OSSE recipe with its free-run baseline ([pipekit#168](https://github.com/jejjohnson/pipekit/issues/168)), all under [pipekit#149](https://github.com/jejjohnson/pipekit/issues/149).

**Read more.** [Masutani et al. (2010)](https://doi.org/10.1007/978-3-540-74703-1_24) on observing-system simulation experiments.

**Where it breaks.** An OSSE in which the same model makes the truth and the forecasts is too kind: the forecast model has no error of its own, so every observing system looks more useful than it is. The nature run must come from a different model, or at least a different resolution or set of parameters, and the synthetic observations need the errors of the real instrument, correlations included.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 ★ | A nature run, synthetic observations and a free run | noun | — | buoys and a satellite | a nature run, an observing plan, a noise model, the free run | new ⚒ |
| 15.2 | Irregular observations aligned to windows | verb | — | buoys and a satellite | windows of one shape, a validity mask, the analysis time | new ⚒ |
| 15.3 | Does a new buoy array help? The OSSE benchmark | verb | — | buoys and a satellite | the impact of a system, a sweep of counts and noise, the free-run baseline | new ⚒ |

(ra-part-6)=
## Part VI · Training

*How do you fit a model so that the run records what it read, what it minimised and what it made?*

**What it is.** Chapter 16 makes a fit a stateful operator that returns a trained model and an artifact, and gives every dataset a content hash. Chapter 17 sets the loss, the callbacks around each step and a sweep over the settings. Chapter 18 fits a probabilistic model in the same loop with NumPyro and BlackJAX. Chapter 19 trains with Keras and over many devices.

**The essence.** A training run is the stateful form of an operator, with a model and an optimiser as its state; it returns the trained operator and an artifact that pins the hashes of its data and its model.

**Objectives.** By the end of the part you can:

- train a model with a loop that returns an operator and an artifact;
- give a dataset a hash and split it without leaks;
- set losses, callbacks and a sweep, and fit a Bayesian model in the same loop;
- train the same model with another backend or on many devices.

(ra-ch16)=
### 16 · A fit is an operator

**Level 2 · verb.** Fit a model, and record what it read.

**ELI5.** Teaching a model is like teaching someone to guess next month's sea temperature: you show them many examples, they guess, you tell them how wrong they were, and they adjust. When you're done you have a trained guesser, and you should also have a note of exactly which examples they saw. Without the note, nobody can tell later whether a test was fair.

**What it is.** The first notebook trains a small network with the training loop and gets back the trained model as an operator for the next pipeline and an artifact with the hashes of the data and the model; it then trains an emulator of a plume simulator the same way. The second gives datasets their hashes: arrays, any iterable, a weighted mixture of datasets, and a cache that writes simulations to disk under the source's hash so the second run reads them. The third splits the basin's record by whole years and whole regions with a gap, so the test set does not leak. The fourth feeds the loop from a Grain pipeline and resumes it in the middle of an epoch.

**The essence.** A fit returns a model and an artifact; the artifact holds the hash of every dataset the run read, so a fair test is one whose hash is not in the training artifact.

**Objectives.** By the end of the chapter you can:

- train a model with `TrainingLoop` and read its artifact;
- wrap arrays, iterables and simulations as datasets with hashes, and cache them;
- split by blocks of time and space without leaks;
- feed the loop from Grain and resume it mid-epoch.

**Symbols.** $g(\vect{x}; \gvect{\phi})$ is the model, $\ell$ a per-sample loss and $s_0$ the seed of a dataset.

**Key equations**

- Training: $\hat{\gvect{\phi}} = \mathrm{argmin}_{\gvect{\phi}} \frac{1}{N} \sum_{n} \ell(g(\vect{x}_n; \gvect{\phi}), \vect{y}_n)$
- Seeds by split: sample $n$ of a split has seed $s_0 + o + n$, so no two splits share a sample
- A mixture: item $i$ comes from dataset $c_i \sim \mathrm{Categorical}(\vect{w})$, as a pure function of the seed, the split and $i$

**Under the hood.** [`TrainingLoop`](xref:api#pipekit_train.TrainingLoop), [`TrainerCarryState`](xref:api#pipekit_train.TrainerCarryState) and [`EquinoxModelOp`](xref:api#pipekit_train.backends.equinox.EquinoxModelOp); [`ArrayDataset`](xref:api#pipekit_train.ArrayDataset), [`IterableDataset`](xref:api#pipekit_train.IterableDataset), [`MixtureDataset`](xref:api#pipekit_train.MixtureDataset), [`CachedDataset`](xref:api#pipekit_train.CachedDataset) and [`SimulationDataset`](xref:api#pipekit_train.SimulationDataset); [`TrainingArtifact`](xref:api#pipekit_experiment.TrainingArtifact). The blocked splits are the ⚒ of 16.3 ([pipekit#472](https://github.com/jejjohnson/pipekit/issues/472)): today a split is only a label.

**Read more.** The [quickstart of pipekit-train](quickstart/quickstart-train.md), [train an emulator](tutorials/train-emulator.md) and [feed it from a Grain pipeline](tutorials/train-grain.md); [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) on leakage.

**Where it breaks.** A hash covers what a dataset says it reads. A dataset built on a file, a database or a catalogue query that can change under it keeps its hash while its content moves, unless the external state is folded into the hash ([pipekit#238](https://github.com/jejjohnson/pipekit/issues/238) documents how). Random splits of a space-time record leak through neighbours whatever the hashes say, which is why 16.3 splits by blocks.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | The training loop: an MLP, an emulator and the artifact | verb | `TrainingLoop` (strategy) | a plume from one source | `TrainingLoop`, `EquinoxModelOp`, `MSE`, `TrainingArtifact` | exists, [MLP regression](notebooks/pipekit_train_quickstart.ipynb), [train an emulator](tutorials/train-emulator.md) |
| 16.2 ★ | Datasets and their hashes: arrays, iterables, mixtures, a cache | noun | `ArrayDataset` (structure) | sea temperature of one basin | `ArrayDataset`, `IterableDataset`, `MixtureDataset`, `CachedDataset`, `content_hash` | new |
| 16.3 | Splits that do not leak, by year and by region | noun | — | sea temperature of one basin | blocked splits, a gap, statistics from training years only | new ⚒ |
| 16.4 | Feeding the loop from Grain, and resuming mid-epoch | adverb | `TrainingLoop` (strategy) | sea temperature of one basin | an iterable of batches, `get_state`, `set_state`, workers | exists, [Grain](tutorials/train-grain.md) |

(ra-ch17)=
### 17 · Losses, callbacks and sweeps

**Level 2 · adverb.** With another loss, other callbacks or other settings.

**ELI5.** How you mark the guesses changes what the guesser learns: marking only how far off they are is different from also marking how sure they said they were. While they learn, someone checks them on a test now and then, stops the lessons when they stop improving, and keeps the best version so far. And to find the best way to teach, you try a few teaching speeds and pick the one that did best on the test.

**What it is.** The first notebook sets the loss (squared error, a negative log-likelihood, a divergence, and a weighted sum of them with each part reported) and the callbacks: validation every so many steps, early stopping, checkpoints, a history of every metric and a writer of each step to a file. The second sweeps the learning rate and the width over a grid, runs one training loop per point and ranks the trials on a validation metric.

**The essence.** The loss says what is minimised and the callbacks say what happens around each step; a sweep is a loop over training loops, ranked on data none of them trained on.

**Objectives.** By the end of the chapter you can:

- compose a loss from parts and read each part's history;
- validate, stop early, checkpoint and log a run with callbacks;
- sweep settings over a grid and pick the best on validation.

**Symbols.** $\lambda_j$ is the weight of loss part $j$, and $\Lambda$ a grid of settings.

**Key equations**

- A composite loss: $\mathcal{L} = \sum_j \lambda_j \mathcal{L}_j$
- The negative log-likelihood of a predicted distribution: $\mathcal{L}_{\mathrm{NLL}} = -\frac{1}{N} \sum_n \log p(\vect{y}_n \mid g(\vect{x}_n; \gvect{\phi}))$
- A sweep: $\hat{\lambda} = \mathrm{argmin}_{\lambda \in \Lambda} \mathcal{L}_{\mathrm{val}}(\hat{\gvect{\phi}}(\lambda))$

**Under the hood.** [`MSE`](xref:api#pipekit_train.MSE), [`NLL`](xref:api#pipekit_train.NLL), [`KL`](xref:api#pipekit_train.KL) and [`Composite`](xref:api#pipekit_train.Composite); [`EarlyStopping`](xref:api#pipekit_train.EarlyStopping), [`Checkpoint`](xref:api#pipekit_train.Checkpoint), [`History`](xref:api#pipekit_train.History), [`ValidationStep`](xref:api#pipekit_train.ValidationStep) and [`JSONLWriter`](xref:api#pipekit_experiment.JSONLWriter); [`HyperSweep`](xref:api#pipekit_train.HyperSweep), [`ParameterGrid`](xref:api#pipekit_train.ParameterGrid) and [`SweepResult`](xref:api#pipekit_train.SweepResult).

**Read more.** The sweep in the [quickstart of pipekit-train](quickstart/quickstart-train.md).

**Where it breaks.** A sweep that ranks on the validation set and reports the winner's validation score overstates it: with enough trials one wins by luck, so the winner needs a test set that took no part in the choice. `HyperSweep` runs its trials one after another today, so a large grid is slow, and without a validation dataset it ranks on the last training batch and says so.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 ★ | Losses, callbacks and the run's history | noun | `Composite` (structure) | sea temperature of one basin | `Composite`, `NLL`, `EarlyStopping`, `Checkpoint`, `History`, `JSONLWriter` | new |
| 17.2 ★ | A sweep over the learning rate and the width | verb | `HyperSweep` (strategy) | sea temperature of one basin | `HyperSweep`, `ParameterGrid`, `select_metric`, the winner's optimism | rework, [quickstart](quickstart/quickstart-train.md) |

(ra-ch18)=
### 18 · Bayesian backends

**Level 2 · noun phrase.** A posterior in place of one fitted model.

**ELI5.** Sometimes you don't want one best guess of how quickly the sea forgets, but every value that fits the data, with how likely each is. Some methods find that spread quickly and roughly; others walk through the possible values carefully and take longer. Either way the question is set up once, and only the method of answering changes.

**What it is.** The first notebook fits a Bayesian model of the basin's damping rate and forcing in the training loop with NumPyro, once by stochastic variational inference and once by the No-U-Turn sampler, and returns a predictive operator for each. The second samples the same model with BlackJAX's No-U-Turn sampler through NumPyro's log-density.

**The essence.** With a probabilistic model in place of a loss, the same loop returns a posterior instead of a point; the backend decides how, and the predictive operator hides which one was used.

**Objectives.** By the end of the chapter you can:

- fit a NumPyro model by SVI and by NUTS in the training loop;
- sample it with BlackJAX instead;
- draw from the posterior predictive through an operator.

**Symbols.** $q_{\gvect{\psi}}$ is a variational approximation with parameters $\gvect{\psi}$.

**Key equations**

- The posterior: $p(\theta \mid \mathcal{D}) \propto p(\theta) \prod_n p(\vect{y}_n \mid \vect{x}_n, \theta)$
- The ELBO that SVI maximises: $\mathbb{E}_{q_{\gvect{\psi}}}[\log p(\mathcal{D}, \theta) - \log q_{\gvect{\psi}}(\theta)]$
- The posterior predictive: $p(\vect{y}_\ast \mid \vect{x}_\ast, \mathcal{D}) = \int p(\vect{y}_\ast \mid \vect{x}_\ast, \theta) p(\theta \mid \mathcal{D}) \mathrm{d}\theta$

**Under the hood.** `NumpyroTask` with `backend="numpyro-svi"` or `"numpyro-mcmc"`, and `NumpyroPredictiveOp`; `BlackjaxTask` and `BlackjaxPredictiveOp` with `backend="blackjax"`. The models are written in pyrox.

**Read more.** The notebooks [NumPyro SVI](notebooks/pipekit_train_numpyro_svi.ipynb), [NumPyro NUTS](notebooks/pipekit_train_numpyro_mcmc.ipynb) and [BlackJAX NUTS](notebooks/pipekit_train_blackjax.ipynb); [Hoffman and Gelman (2014)](https://arxiv.org/abs/1111.4246) on NUTS and [Hoffman et al. (2013)](https://arxiv.org/abs/1206.7051) on stochastic variational inference; [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/) for the models.

**Where it breaks.** The full-batch samplers read the whole training split at once, so a dataset too large for memory works for SVI on batches and not for NUTS. SVI with a mean-field guide underestimates the posterior's spread, so the two backends can agree on the mean and disagree on the error bars, which is the comparison the first notebook makes.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 ★ | SVI and NUTS through the loop, with NumPyro | noun phrase | `NumpyroTask` (strategy) | Hasselmann's stochastic climate model | `NumpyroTask`, `numpyro-svi`, `numpyro-mcmc`, `NumpyroPredictiveOp` | exists, [SVI](notebooks/pipekit_train_numpyro_svi.ipynb), [NUTS](notebooks/pipekit_train_numpyro_mcmc.ipynb) |
| 18.2 | NUTS from BlackJAX on the same model | adverb | `BlackjaxTask` (strategy) | Hasselmann's stochastic climate model | `BlackjaxTask`, `BlackjaxPredictiveOp`, the log-density bridge | exists, [BlackJAX](notebooks/pipekit_train_blackjax.ipynb) |

(ra-ch19)=
### 19 · Other trainers, more devices

**Level 2 · adverb.** With another trainer, or on more devices.

**ELI5.** Two schools can teach the same lesson with different textbooks; the lesson and the marks should not depend on which one you went to. And when there are too many examples for one teacher, several teachers can each take a share of the examples at the same time and compare notes after every lesson.

**What it is.** The first notebook trains the same model with Keras 3's `compile` and `fit`, from the same optimiser config the Equinox backend reads. The second spreads each batch over a mesh of devices: the model is copied to each device, the batch is split along its first axis, and the gradients are combined.

**The essence.** One optimiser config drives either backend, and data parallelism is a statement of where the model and the batch live, not a change to the model.

**Objectives.** By the end of the chapter you can:

- train with the Keras backend from the shared config;
- train on a mesh of devices with a sharding spec.

**Symbols.** $D$ is the number of devices and $B$ the batch size.

**Key equations**

- Data parallelism: each device takes $B / D$ samples, and the gradient is the mean of the devices' gradients, $\nabla \mathcal{L} = \frac{1}{D} \sum_{d} \nabla \mathcal{L}_d$

**Under the hood.** `KerasTask`, `KerasModelOp` and `EquinoxLayer` of pipekit-train's Keras backend; [`ShardingSpec`](xref:api#pipekit_train.backends.equinox.ShardingSpec) and [`shard_train_state`](xref:api#pipekit_train.backends.equinox.shard_train_state).

**Read more.** The notebook [Keras backend](notebooks/pipekit_train_keras.ipynb).

**Where it breaks.** Spreading a batch over devices changes nothing only when nothing in the model looks across the batch; a layer that normalises over the batch sees $B / D$ samples per device, and its statistics differ from a single device's. Whether multi-host training can be shown on one machine, rather than several local devices, is not settled.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 | One config on Keras | adverb | `KerasTask` (strategy) | a plume from one source | `KerasTask`, `KerasModelOp`, the shared optimiser config | exists, [Keras](notebooks/pipekit_train_keras.ipynb) |
| 19.2 | A batch over a mesh of devices | adverb | `ShardingSpec` (strategy) | sea temperature of one basin | `ShardingSpec`, `shard_train_state`, a mesh | new |

(ra-part-7)=
## Part VII · Learning

*How does an experiment learn from what it has run, and choose what to run next?*

**What it is.** Chapter 20 trains an emulator on simulations and swaps it into the cycle in place of the model, and reads the same simulations backwards for an amortised posterior. Chapter 21 learns the model's error from the analysis increments of the reanalysis, and retrains as new years arrive. Chapter 22 closes the loop: an experiment that fits a model to what it has run, chooses the most useful next run, runs it and fits again until the answer stops changing.

**The essence.** Learning inside an experiment is a loop whose state includes a dataset and a model; each turn adds runs or analyses to the dataset, refits the model and stores it under a new hash, so every version of the model can be traced to the data it learned from.

**Objectives.** By the end of the part you can:

- train an emulator on simulations and run it in place of the model in a cycle;
- train an amortised posterior from the same simulations;
- learn a model's error from analysis increments and retrain as data arrive;
- run a loop of experiments that chooses its next run, and stop it on a criterion.

(ra-ch20)=
### 20 · Simulate, train, swap in

**Level 2 · noun.** The model, replaced by one trained on its own runs.

**ELI5.** A detailed model of the sea is slow, so you run it many times, show every run to a fast learner, and let the learner stand in for the model. If the learner is good, the daily forecast-and-correct routine runs in seconds instead of hours. The same runs, read the other way round, can teach a learner to go from what the thermometers saw straight to what the sea must have been like.

**What it is.** The first notebook samples parameters and initial states from a prior, runs the Hasselmann model for each, trains a network on the pairs, wraps the network as a forward model and runs the DA cycle of [chapter 13](#ra-ch13) with it in place of the model. The second trains on the same simulations read backwards, from observations to parameters, as an amortised posterior that answers for any new observations without a new fit.

**The essence.** A dataset of simulations is the bridge between a model and a learner: forwards it trains an emulator that plugs into any cycle as a forward model, and backwards it trains an amortised posterior.

**Objectives.** By the end of the chapter you can:

- build a dataset of simulations from a prior and a forward model, cached by hash;
- train an emulator and run it as a forward model inside a cycle;
- train an amortised posterior from the same simulations.

**Symbols.** $p(\theta)$ is the prior, $g_{\gvect{\phi}}$ the emulator and $q_{\gvect{\phi}}(\theta \mid \vect{y})$ the amortised posterior.

**Key equations**

- The simulations: $\theta_n \sim p(\theta)$, $\vect{y}_n = \mathcal{H}(\mathcal{M}_{\theta_n}(T_0))$
- The emulator: $g_{\gvect{\phi}}(T_t) \approx \mathcal{M}(T_t)$, trained on pairs $(T_t, T_{t+1})$
- The amortised posterior: $\max_{\gvect{\phi}} \sum_n \log q_{\gvect{\phi}}(\theta_n \mid \vect{y}_n)$, read off for a new $\vect{y}$ without refitting

**Under the hood.** [`SimulationDataset`](xref:api#pipekit_train.SimulationDataset), with `invert=True` for the posterior, and [`CachedDataset`](xref:api#pipekit_train.CachedDataset); [`TrainingLoop`](xref:api#pipekit_train.TrainingLoop); [`NeuralForward`](xref:api#pipekit_cycle.NeuralForward) wraps the trained operator as a forward model for [`DACycle`](xref:api#pipekit_cycle.DACycle).

**Read more.** The notebook [cycle handoff](notebooks/pipekit_train_cycle_handoff.ipynb), [Cranmer et al. (2020)](https://doi.org/10.1073/pnas.1912789117) on simulation-based inference, and [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/) for emulators of fields.

**Where it breaks.** An emulator trained on one-step pairs is judged on one step, and in a cycle it runs many steps on its own outputs; small errors compound, and states it never saw in training appear after a few steps. A cycle with frequent observations hides this, because the analysis pulls the state back every step, so the same emulator can look good in a cycle and fail in a free run.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 ★ | An emulator trained on simulations replaces the model in the cycle | noun | `NeuralForward` (model) | Hasselmann's stochastic climate model | `SimulationDataset`, `CachedDataset`, `NeuralForward`, `DACycle` | rework, [cycle handoff](notebooks/pipekit_train_cycle_handoff.ipynb) |
| 20.2 | The same simulations read backwards: an amortised posterior | noun phrase | `SimulationDataset` (structure) | a plume from one source | `SimulationDataset(invert=True)`, an amortised posterior | rework, [train an emulator](tutorials/train-emulator.md) |

(ra-ch21)=
### 21 · Learning from the cycle

**Level 2 · verb.** Learn from the corrections the cycle made.

**ELI5.** Every time the forecaster corrects the guess with the thermometers, the size of the correction says how wrong the model was. Thirty years of corrections are thirty years of the model's mistakes, and if the mistakes have a pattern (always too warm in summer near the coast), a learner can learn it and fix it before the thermometers have to. As new years come in, the learner keeps learning.

**What it is.** The first notebook reads the analysis increments of the reanalysis of [chapter 14](#ra-ch14) as a dataset, trains a correction of the model's tendency on them, and runs the cycle again with the corrected model. The second retrains as new years of the reanalysis arrive: the dataset grows, each retrained model is stored under its own hash, and a tag moves to the newest model that beats the one before it on held-out years.

**The essence.** The analysis increments of a cycle are samples of the model's error; training on them corrects the model, and storing each version with the hash of the increments it learned from keeps the loop traceable.

**Objectives.** By the end of the chapter you can:

- turn the analysis increments of a cycle into a training set;
- train a correction of the model and run the corrected cycle;
- retrain on a growing dataset, and move a tag only when the new model is better.

**Symbols.** $\delta_t = T^a_t - T^f_t$ is the analysis increment at time $t$ and $c_{\gvect{\phi}}$ the learned correction.

**Key equations**

- The increment as a sample of model error: $\delta_t = T^a_t - \mathcal{M}(T^a_{t-1})$
- The corrected model: $\mathcal{M}'(T) = \mathcal{M}(T) + c_{\gvect{\phi}}(T)$, with $\hat{\gvect{\phi}} = \mathrm{argmin} \sum_t \Vert c_{\gvect{\phi}}(T^a_{t-1}) - \delta_t \Vert^2$

**Under the hood.** [`DACycle`](xref:api#pipekit_cycle.DACycle) with `save_history`, [`ArrayDataset`](xref:api#pipekit_train.ArrayDataset), [`TrainingLoop`](xref:api#pipekit_train.TrainingLoop), [`CompositeForward`](xref:api#pipekit_cycle.CompositeForward) for the corrected model, and a model registry with tags, [`LocalModelRegistry`](xref:api#pipekit_experiment.LocalModelRegistry).

**Read more.** [Farchi et al. (2021)](https://doi.org/10.1002/qj.4116) on correcting model error with machine learning in data assimilation, and vardax's [chapter 13](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch13) on hybrids.

**Where it breaks.** An increment mixes the model's error with the observations' error and the analysis's own mistakes, so a correction trained on increments also learns the analysis's habits; where the observations are sparse the increments are small and the correction learns that the model is right there. A correction learned from one era of the observing system can stop working when the observing system changes.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 ★ | The model's error, learned from thirty years of analysis increments | verb | `DACycle` (model) | buoys and a satellite | increments as data, a learned correction, a corrected cycle | new |
| 21.2 | Retraining as new years arrive: a growing dataset and a moving tag | verb | `LocalModelRegistry` (structure) | buoys and a satellite | a growing dataset, a model per hash, a tag that moves on held-out years | new |

(ra-ch22)=
### 22 · The experiment that chooses its next run

**Level 2 · verb.** Choose the next run from the runs so far.

**ELI5.** If each run of a model takes a day, you can't try every setting; you have to choose. After a few runs you can guess roughly how the answer depends on the setting and where you are most unsure, and run the model there next. Each new run makes the guess better, and when another run would barely change it, you stop.

**What it is.** The first notebook runs a loop of experiments on the damping rate and forcing of the basin model: fit a cheap model of a score against the parameters to the runs so far, choose the next parameters where it expects the most improvement, run the simulation there, add it to the data and refit. The second stops the loop when the chosen point and the best score stop changing, and stores every run and every fitted model, so the loop can be resumed or replayed.

**The essence.** A sequential experiment is a recurrence whose state is the data so far and whose step fits, chooses, runs and adds; its stop is a condition on that state.

**Objectives.** By the end of the chapter you can:

- write a loop of fit, choose, run and add as a recurrence with a stopping condition;
- cache every run so the loop can be resumed or replayed;
- say when to stop a sequential experiment.

**Symbols.** $\mathcal{D}_k$ is the set of runs after turn $k$, $f$ the score of a run and $a_k$ an acquisition function.

**Key equations**

- One turn: $\theta_{k+1} = \mathrm{argmax}_\theta a_k(\theta)$, $\mathcal{D}_{k+1} = \mathcal{D}_k \cup \{(\theta_{k+1}, f(\theta_{k+1}))\}$
- Expected improvement over the best score so far $f^\ast$: $a_k(\theta) = \mathbb{E}[\max(f^\ast - f(\theta), 0) \mid \mathcal{D}_k]$
- A stop when the best score has moved less than $\epsilon$ over the last $m$ turns

**Under the hood.** [`Recurrence`](xref:api#pipekit_cycle.Recurrence) with a condition operator, [`Cache`](xref:api#pipekit_ops.Cache) for every run, and [`Stop`](xref:api#pipekit_ops.Stop). The model of the score is a Gaussian process from pyrox or kernellib; this chapter writes the acquisition in a few lines and is about the loop.

**Read more.** [Jones et al. (1998)](https://doi.org/10.1023/A:1008306431147) on efficient global optimisation with expected improvement.

**Where it breaks.** The loop trusts the cheap model of the score. Where that model is confidently wrong, the loop never looks there, and the answer is the best of what it chose to see; a loop seeded with too few runs, or with a length scale fitted too long, converges early on a point that is not the best.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 22.1 ★ | Fit, choose, simulate, refit: a loop of experiments | verb | `Recurrence` (model) | Hasselmann's stochastic climate model | `Recurrence`, a surrogate, expected improvement, `Cache` | new |
| 22.2 | Stopping when the answer stops changing | adverb | `Recurrence` (model) | Hasselmann's stochastic climate model | a stopping condition, resuming and replaying a loop | new |

(ra-part-8)=
## Part VIII · Keep it

*What does a run leave behind, so that someone else can load its model, check its numbers and run it again?*

**What it is.** Chapter 23 stores trained models under the hash of their content, tags them with names that can move, and loads them back, with the weights stored and the skeleton rebuilt from code. Chapter 24 records a run: its config, metrics, artifacts, the code it used, and numbered artifacts that a crash cannot corrupt. Chapter 25 hands pipekit runs to the tools a team may already use: Hydra for configs, Metaflow for steps and DVC for data.

**The essence.** What a run leaves behind is addressed by hash: the model by its content, the run by its config, the data by its hash, so any of them can be checked against the others.

**Objectives.** By the end of the part you can:

- store, tag and load a model in a registry, and refuse a model whose content does not match its hash;
- record what a run used and made, and write metrics to files and trackers;
- drive pipekit from Hydra, Metaflow and DVC.

(ra-ch23)=
### 23 · Models stored under their hash

**Level 2 · verb.** Store a model under its hash.

**ELI5.** A library shelves books by a code made from their contents, so two copies of the same book get the same code and a changed book gets a new one. A label such as "best so far" is a sticker you can move from book to book. To borrow a trained model, you ask for its code or its sticker, and the library checks that what it hands you really matches the code.

**What it is.** The first notebook stores a trained model in a local registry under the hash of its content, tags it, lists the registry, loads it by hash or by tag, and shows the error a tampered file raises. The second stores only the weights of a JAX model, as a blob with the signature of every leaf, and rebuilds the model from its code skeleton, which reloads an Equinox model the plain wrapper cannot. The third trains, registers and forecasts in one pipeline.

**The essence.** A registry stores a model under the hash of its content and checks it on load; the code is the skeleton and the registry holds the weights, so a model is reloaded by the code that defines it plus a hash.

**Objectives.** By the end of the chapter you can:

- store, list, tag and load models in a local or object-store registry;
- store a JAX model's weights by hash and rebuild it from its skeleton;
- train, register and forecast as one pipeline.

**Symbols.** $\gvect{\phi}$ are the weights and $\sigma(\gvect{\phi})$ the signature of their tree: each leaf's path, shape and dtype.

**Key equations**

- The key of a stored model: $h(\gvect{\phi}) = \mathrm{SHA256}(\mathrm{blob}(\gvect{\phi}))$, checked on every load
- A weight blob loads into a skeleton only if $\sigma(\gvect{\phi}_{\mathrm{blob}}) = \sigma(\gvect{\phi}_{\mathrm{skeleton}})$

**Under the hood.** [`ModelRegistry`](xref:api#pipekit_experiment.ModelRegistry), [`LocalModelRegistry`](xref:api#pipekit_experiment.LocalModelRegistry), [`S3ModelRegistry`](xref:api#pipekit_experiment.S3ModelRegistry), [`TagStore`](xref:api#pipekit_experiment.TagStore), [`FileTagStore`](xref:api#pipekit_experiment.FileTagStore) and [`HashMismatchError`](xref:api#pipekit_experiment.HashMismatchError); [`JaxModelOp`](xref:api#pipekit_jax.JaxModelOp) and the `from_registry` of [`WeightsMixin`](xref:api#pipekit_jax.weights.WeightsMixin), with [`tree_signature`](xref:api#pipekit_jax.weights.tree_signature).

**Read more.** [Train, register, forecast](tutorials/train-register-forecast.md), and the quickstarts of [pipekit-experiment](quickstart/quickstart-experiment.md) and [pipekit-jax](quickstart/quickstart-jax.md).

**Where it breaks.** The registry checks that the weights match their hash, not that the code which loads them is the code that trained them. A skeleton whose layers were renamed or reordered but kept their shapes passes the signature check and loads the wrong weights into the wrong places; record the code's version beside the model and check it too.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 23.1 ★ | Store, tag and load: the registry | verb | `LocalModelRegistry` (structure) | sea temperature of one basin | `LocalModelRegistry`, `tag`, `HashMismatchError` | rework, [quickstart](quickstart/quickstart-experiment.md) |
| 23.2 ★ | Weights by hash, the skeleton in code | noun | `JaxModelOp` (model) | sea temperature of one basin | `JaxModelOp`, `from_registry`, `tree_signature` | rework, [quickstart](quickstart/quickstart-jax.md) |
| 23.3 | Train, register, forecast | verb | `LocalModelRegistry` (structure) | sea temperature of one basin | a fit, a registry and a forecast in one pipeline | exists, [train, register, forecast](tutorials/train-register-forecast.md) |

(ra-ch24)=
### 24 · The record of a run

**Level 2 · noun.** The record a run leaves behind.

**ELI5.** A lab notebook says what you did, with what, when and what came out, so someone else can do it again or find out why their result differs. A run of a model needs the same notebook: the settings, the numbers it printed as it went, the files it made, and exactly which version of each program it used. And if the power goes off halfway, the pages already written should still be readable.

**What it is.** The first notebook records a run: its config, its metrics step by step, its artifacts, and the provenance of its code (package versions, Python, platform and git commit, and whether the checkout had uncommitted changes), and reloads the model from the run's artifact. The second writes each step's metrics to a JSON-lines file, to an MLflow server and to both at once through a fan-out. The third writes numbered artifacts that a crash leaves intact, keeping the last few and every hundredth.

**The essence.** A run record holds the config, the metrics, the artifacts and the provenance; written step by step and atomically, it survives the crash it may be needed to explain.

**Objectives.** By the end of the chapter you can:

- record a run with its config, metrics, artifacts and provenance;
- send metrics to a file, a tracker or several at once;
- write numbered artifacts that a crash cannot corrupt, with a retention rule.

**Symbols.** $k$ is a step and $\mathcal{K}$ the set of steps a store keeps.

**Key equations**

- A retention rule: keep $k$ if it is among the last $n$ steps or $k \bmod m = 0$
- An atomic write: write $k$ as a partial file, then rename it, so a crash leaves the older steps whole

**Under the hood.** [`Run`](xref:api#pipekit_experiment.Run), [`RunMetrics`](xref:api#pipekit_experiment.RunMetrics), [`RunArtifacts`](xref:api#pipekit_experiment.RunArtifacts), [`TrainingArtifact`](xref:api#pipekit_experiment.TrainingArtifact), [`InferenceArtifact`](xref:api#pipekit_experiment.InferenceArtifact) and [`provenance`](xref:api#pipekit_experiment.provenance); [`MetricWriter`](xref:api#pipekit_experiment.MetricWriter), [`JSONLWriter`](xref:api#pipekit_experiment.JSONLWriter), [`FanoutWriter`](xref:api#pipekit_experiment.FanoutWriter), [`ExperimentTracker`](xref:api#pipekit_experiment.ExperimentTracker) and [`MLflowTracker`](xref:api#pipekit_experiment.bridges.mlflow.MLflowTracker); [`LogToExperiment`](xref:api#pipekit_train.LogToExperiment) from the training loop; [`StepStore`](xref:api#pipekit_experiment.StepStore).

**Read more.** The [quickstart of pipekit-experiment](quickstart/quickstart-experiment.md); [Sandve et al. (2013)](https://doi.org/10.1371/journal.pcbi.1003285).

**Where it breaks.** Provenance records what was installed, not what was imported: a run that imports a module from the working directory, or from a checkout installed in editable mode with uncommitted changes, records a version that is not the code that ran. The git commit and its dirty flag catch the second case only for the run's own repository.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 24.1 ★ | Run, metrics, artifacts and provenance | noun | `Run` (structure) | sea temperature of one basin | `Run`, `RunMetrics`, `RunArtifacts`, `provenance`, `reload_model` | new |
| 24.2 | Writers and trackers: JSON lines, MLflow, a fan-out | adverb | `FanoutWriter` (strategy) | sea temperature of one basin | `JSONLWriter`, `MLflowTracker`, `FanoutWriter`, `LogToExperiment` | new |
| 24.3 | Steps a crash cannot corrupt | adjective | `StepStore` (structure) | a wind-driven gyre | `StepStore`, `keep_last`, `keep_every`, partial files | new |

(ra-ch25)=
### 25 · Outside orchestrators

**Level 2 · adverb.** Through tools outside pipekit.

**ELI5.** Many teams already have a way of writing down settings, a way of running steps one after another on many machines, and a way of keeping track of which version of the data they used. A new tool should fit into those habits, not replace them. Here the same steps are handed to each of those tools, and come back the same.

**What it is.** The first notebook writes a pipeline to a Hydra config and reads it back, including through the sandbox, and runs a pipekit operator as a Metaflow step. The second versions the basin's data with DVC, and records the data's DVC hash in the run, so the run says which version of the data it read.

**The essence.** A pipeline's record is a config, so it travels as a Hydra config or a Metaflow step and comes back as the same pipeline with the same hash; the data's version travels as a hash in the run record.

**Objectives.** By the end of the chapter you can:

- move a pipeline between pipekit and Hydra configs without changing its hash;
- run an operator as a Metaflow step;
- record a DVC data hash in a run.

**Symbols.** None beyond the shared ones.

**Key equations**

- A round trip that keeps the name: $h(\mathrm{from\_hydra}(\mathrm{to\_hydra}(p))) = h(p)$

**Under the hood.** [`HydraConfigLoader`](xref:api#pipekit_experiment.bridges.hydra.HydraConfigLoader), [`MetaflowStepAdapter`](xref:api#pipekit_experiment.bridges.metaflow.MetaflowStepAdapter) and [`DVCDatasetVersioning`](xref:api#pipekit_experiment.bridges.dvc.DVCDatasetVersioning).

**Read more.** The [quickstart of pipekit-experiment](quickstart/quickstart-experiment.md).

**Where it breaks.** Each bridge needs its tool installed and configured, and DVC drives its command-line program, so a notebook that runs in CI needs a DVC repository and a remote to talk to. A Hydra override that names a class outside the sandbox's allowlist is refused on load, which is the point, but it fails late, at run time and not when the config is written.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 25.1 | Configs from Hydra, steps in Metaflow | adverb | `HydraConfigLoader` (strategy) | sea temperature of one basin | `HydraConfigLoader`, `MetaflowStepAdapter`, the sandbox | new |
| 25.2 | Data versions with DVC, recorded in the run | noun | `DVCDatasetVersioning` (structure) | sea temperature of one basin | `DVCDatasetVersioning`, `record_hash_in` | new |

(ra-part-9)=
## Part IX · Capstones

*Can the whole experiment be run again from one hash, and give the same answer?*

**What it is.** Chapter 26 runs three whole experiments. The first goes from simulation to reanalysis to emulator to scores to the registry for the basin, then deletes everything except the code and one hash and runs it again. The second runs a perturbed-parameter ensemble of the gyre and scores it on the ladder. The third benchmarks emulators against two versions of a reanalysis and puts the result in one report.

**The essence.** An experiment is reproducible when its record is enough to run it again and get the same hashes; the capstones check exactly that.

**Objectives.** By the end of the part you can:

- run a whole experiment from one config and get the same report hash twice;
- run and score an ensemble of an expensive model;
- benchmark several methods against several references in one report.

(ra-ch26)=
### 26 · Capstones

**Level 1 · sentence.** A whole experiment, rerun from one hash.

**ELI5.** The real test of a recipe is whether someone else can cook it from the card alone. Here each whole experiment is written down as one card, cooked, thrown away, and cooked again from the card. If the two dishes are the same down to the last grain, the card says everything.

**What it is.** The first notebook runs the basin end to end: a nature run, synthetic buoys, a thirty-year reanalysis, an emulator trained on the simulations, the scores of both against held-out observations, and every model and report in the registry; then it removes every output, reruns from the config's hash and compares the report hashes. The second runs a perturbed-parameter ensemble of the wind-driven gyre in chunks, caches each member, and scores the ensemble on the benchmark ladder. The third benchmarks three emulators of the basin, at three rungs, against two versions of the reanalysis, and ranks them in one report.

**The essence.** One config, one hash, one report: an experiment that gives the same report hash when it is run again from its record is reproducible, and the diff of two reports says exactly what a change did.

**Objectives.** By the end of the chapter you can:

- assemble a whole experiment from the parts of this series;
- rerun it from its record and check that the hashes agree;
- compare methods, versions and references in one report.

**Symbols.** As in the chapters they come from.

**Key equations**

- Reproducibility: $h(\mathcal{R}_{\text{rerun}}) = h(\mathcal{R}_{\text{first}})$, the report's hash over its entries, references and config
- A benchmark of methods against versions: one row per method and one column per (version, score), ranked on one column

**Under the hood.** Everything in the series; [`pipeline_hash`](xref:api#pipekit_ops.pipeline_hash) and [`EvaluationReport`](xref:api#pipekit_evaluate.EvaluationReport)'s `content_hash` decide whether the rerun matched.

**Read more.** [Peng (2011)](https://doi.org/10.1126/science.1213847).

**Where it breaks.** The same config gives the same numbers only on the same software and, for many computations, the same hardware: a different version of JAX, a GPU in place of a CPU, or a different number of threads in a reduction changes the last bits of a float, and a hash of the floats changes with them. The capstone reruns on the same machine and environment; across machines, compare the reports with a tolerance and the provenance side by side.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 26.1 ★ | The basin end to end: simulate, reanalyse, train, score, store, rerun from one hash | sentence | `pipeline_hash` (primitive) | sea temperature of one basin | the whole loop, a rerun, report hashes compared | new |
| 26.2 | A gyre's perturbed-parameter ensemble, scored on the ladder | sentence | `Benchmark` (model) | a wind-driven gyre | chunked members, `Cache`, `Benchmark` | new |
| 26.3 ★ | An emulator benchmark: three rungs, two reanalyses, one report | sentence | `EvaluationReport` (structure) | sea temperature of one basin | rungs, two references, `rank` | new |

## What this page leaves out

Some subjects are close to this one and are taught elsewhere, or not yet.

- The models, the analyses, the networks, the samplers and the scores that the experiments run: [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/), [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/), [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/) and [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/).
- Reading archives and making analysis-ready data, which come before every experiment here: [From the archive to the map](https://jejjohnson.github.io/geotoolz/archive-to-map/) and [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/).
- The variational tasks of vardax, run under a training loop with checkpoints and early stopping, are in vardax's series.
- Recipe registries on Icechunk, with a stamp of the recipe beside each product and training data pinned to a commit, are designed ([pipekit#234](https://github.com/jejjohnson/pipekit/issues/234)) but not built, so no notebook uses them.
- A cache keyed by blocks of a graph and shared across runs ([pipekit#448](https://github.com/jejjohnson/pipekit/issues/448)), stable node ids and graph diffs ([pipekit#447](https://github.com/jejjohnson/pipekit/issues/447)), and model references in saved pipelines ([pipekit#451](https://github.com/jejjohnson/pipekit/issues/451)) are open features; the notebooks use today's cache, fingerprints and registry instead.
- Running on a cluster or in the cloud (schedulers, containers, object stores at scale) is left to the orchestrators of chapter 25 and to each team's infrastructure.

(ra-sidebar)=
## Written pages in the sidebar

The sidebar follows these contents: every written tutorial sits under the part and chapter it covers, with the number of its row, and a chapter without a page yet is only listed here. A page that covers several rows is in the sidebar once. The quickstarts and guides stay with their packages, and the tutorials that belong to no chapter are under "Examples outside the series".

(ra-build-list)=
## What has to be built first

Four notebooks carry a ⚒; one of them is on the core path. Each one has an issue.

| For | What is missing | Issue |
| --- | --- | --- |
| 15.1 | an observation generator: a plan of which times and places are observed, a noise model, and an audit record of what was made | [pipekit#166](https://github.com/jejjohnson/pipekit/issues/166) |
| 15.2 | the grouping of an irregular observation stream into windows of one shape with a validity mask, and the analysis placed inside its window | [pipekit#167](https://github.com/jejjohnson/pipekit/issues/167) |
| 15.3 | the OSSE recipe of the benchmark ladder: a nature run, observations, a cycle and a score against the truth, with a free run as the baseline and sweeps of the observing system | [pipekit#168](https://github.com/jejjohnson/pipekit/issues/168) |
| 16.3 | train, validation and test splits by blocks of time and by region, with a gap | [pipekit#472](https://github.com/jejjohnson/pipekit/issues/472) |

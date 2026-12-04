---
status: draft
version: 0.1.0
---

# Roadmap and testing gates

Ten phases, each a pull request or two.
P1 to P5 have shipped, in pipekit-ops 0.2.1; P6 is still deferred.
P7 to P10 are built: the pipekit-ops parts shipped in pipekit-ops 0.4.1, and the pipekit-cycle part of P8 is built and not yet released. P7 to P10 move into pipekit-ops what sesmax-experiment's chunked run loop had to build beside the operators (schedules, a stop that a loop can return, setup and teardown, and run-level guards).

| Phase | Status | Pull requests |
|---|---|---|
| P1 | shipped | #209 |
| P2 | shipped | #210 (`Map`, `execution.py`), #211 (presets rebuilt on `Map`) |
| P3 | shipped | #215 |
| P4 | shipped | #216 |
| P5 | shipped | #217 |
| P6 | deferred | none yet |
| P7 | shipped | #399 |
| P8 | built | #400 (pipekit-ops), this change (pipekit-cycle, no pull request yet) |
| P9 | shipped | #412 |
| P10 | shipped | #413 |

Each phase below keeps its gate table as it was written, then says briefly what was measured when it landed.
The full numbers are in each pull request's description.

A phase is done when every gate in its table passes in CI, together with the four checks of the repository's pre-commit checklist (tests, `ruff check .`, `ruff format --check .`, `ty check`).

Gates that apply to every phase:

| ID | Gate | Pass condition |
|---|---|---|
| G0-1 | Round trip | every public operator added in the phase passes `pipekit_ops.testing.assert_round_trip(op, x)` on a fixed input: `loads(dumps(op))` has the same `pipeline_hash` and returns an equal output |
| G0-2 | Sweep | `public_operators(pipekit_ops)` lists no operator without a round-trip test case |
| G0-3 | No dependencies | `packages/pipekit-ops/pyproject.toml` still has `dependencies = []`, and importing `pipekit_ops` imports no module outside the stdlib (checked from `sys.modules` in a fresh interpreter) |
| G0-4 | No flags | no class added by this design sets `forbid_in_yaml = True` |

## P1: dict plumbing and iterables

Adds `Get`, `GetIn`, `Pick`, `Dissoc`, `Rename`, `Merge`, `Assoc`, `UpdateIn`, `ValMap`, `Not`, `Filter`, `Remove`, `Reduce`, `PartitionAll`, `Concat`, `Zip`, `GroupBy`, `CountBy`, `Count`, `Unique`, `Take`, `SortBy`.

| ID | Gate | Pass condition |
|---|---|---|
| G1-1 | toolz agreement | for 200 random inputs per operator (Hypothesis, fixed seed), each operator's output equals its toolz counterpart's, converted to a list where toolz is lazy: `Get`/`get`, `GetIn`/`get_in`, `Dissoc`/`dissoc`, `Merge`/`merge`, `ValMap`/`valmap`, `UpdateIn`/`update_in`, `Filter`/`filter`, `Remove`/`remove`, `PartitionAll`/`partition_all`, `Concat`/`concat`, `GroupBy`/`groupby`, `CountBy`/`countby`, `Count`/`count`, `Unique`/`unique`, `Take`/`take`; toolz is a test-only dependency |
| G1-2 | No mutation | for every dict operator, the input's `stable_json` before and after the call are equal |
| G1-3 | Strict zip | `Zip()([1, 2], [1])` raises `ValueError`; `Zip(strict=False)` returns `[(1, 1)]` |
| G1-4 | Callables refused | passing a bare `lambda` as a predicate or key to any P1 operator raises `TypeError` whose message contains `Lambda` |
| G1-5 | Running example | the example's search-and-screen `Graph` over a fixture of 300 STAC item dicts returns `n_found == 300` and the `n_kept` and `per_tile` values computed by a plain Python loop |

**Risk:** the new names crowd the top-level namespace (about 25 names).
**Fallback:** export them from `pipekit_ops.dicts` and `pipekit_ops.seq` only, and add top-level aliases later if users ask.

**Shipped** in #209, with all 22 operators also exported at top level (the fallback was not needed).
Measured:

- G1-1: Hypothesis with `max_examples=200` and a fixed seed; the 15 operators with a toolz counterpart agree with it, and the other 7 are checked against plain Python.
- G1-3: `Zip(strict=False)([1, 2], [1]) == [(1, 1)]`.
- G1-4: a bare `lambda` is refused by all 12 operators that take a predicate, key or function.
- G1-5: over 300 STAC-like item dicts the graph gives `n_found == 300`, with `n_kept` and `per_tile` equal to a plain loop, and the graph round-trips.
- G0-1 to G0-4: all 22 operators are in the round-trip sweep; a fresh interpreter that imports `pipekit_ops` loads only stdlib modules (`tests/test_no_dependencies.py`).

## P2: Map, executors, presets, Prefetch, Fold

Adds `Map`, `executor_scope`, `Prefetch`, `Fold`, `MapError`, rebuilds the four presets on `Map`, and gives `Cache` a `__getstate__` (decision O10) so it can go to a process pool.

| ID | Gate | Pass condition |
|---|---|---|
| G2-1 | Same outputs | for 1,000 integer items and an operator that sleeps a random 0 to 2 ms, the `serial`, `thread`, `process` and `async` executors and a borrowed `ThreadPoolExecutor(4)` return identical lists, in input order |
| G2-2 | Lazy input | `Map(op, executor="thread", n_workers=4, max_in_flight=8)` over a generator of 10,000 items never has more than 8 items pulled and not yet collected (a counting generator records the maximum) |
| G2-3 | Fail fast | with 2 workers, 100 items of 0.2 s and item 0 raising, `on_error="raise"` raises within 0.5 s on threads and within 1.5 s on processes (spawn start-up included); today `ProcessMap` takes about 10 s for the same input |
| G2-4 | Collect | with items 3 and 7 of 10 raising, `on_error="collect"` raises a `MapError` with exactly 2 sub-exceptions, notes naming items 3 and 7, and `results` holding the 8 other outputs in their slots |
| G2-5 | Log and continue | with item 3 of 10 raising, `on_error="log_and_continue"` returns 10 results with `None` at index 3 and emits exactly 1 warning on `pipekit_ops.parallel` |
| G2-6 | Hashes kept | `pipeline_hash` of `ThreadMap(Identity(), n_workers=4)`, `ProcessMap(Identity())`, `AsyncMap(Identity())`, `BatchedMap(Identity())` equals, respectively, `be9cbf3c…20bd`, `df4f9dd1…765b`, `2132e0bf…b081`, `70dec7fb…bf90` (full digests recorded at `903b0c3` in the test fixture) |
| G2-7 | Pickling caught early | `Map(Lambda(abs), executor="process")([1])` raises `TypeError` naming `Lambda` before any worker starts; `Map(Cache(Identity()), executor="process")([1, 2])` returns `[1, 2]` |
| G2-8 | Tracers | under `jax.jit`, `Map(op, executor="thread")` raises `TypeError`, and `Map(op, executor="serial")` returns the same values as the eager call (skipped when JAX is not installed) |
| G2-9 | Running loop | inside a running event loop, `Map(op, executor="async")(items)` raises `RuntimeError` whose message contains `run`, and `await Map(op, executor="async").run(items)` returns the eager result |
| G2-10 | Borrowed executor stays open | after `Map(..., executor="scope")` runs under `executor_scope(pool)`, `pool.submit(abs, -1).result() == 1` |
| G2-11 | Prefetch depth | `Prefetch(op, depth=4)` over 100 items never has more than 4 items pulled and not yet consumed; with item 0 blocked on an event, at most 3 later results finish and at most 4 items are pulled before the event is set |
| G2-12 | Fold equals reduce | for 10,000 random integers, `Fold(AddPair(), 0, chunksize=128, executor="thread")` equals `sum(items)`, where `AddPair` is a test operator returning `acc + item` |
| G2-13 | Nested maps | a `Map(executor="scope")` inside a `Map` task under a 2-worker pool completes 10 outer × 10 inner items within 5 s (no deadlock) |
| G2-14 | Ordered iterator window | `Map(op, executor="thread", n_workers=4, max_in_flight=4).iter(items, ordered=True)` over 100 items, with item 0 blocked on an event for 1 s, holds at most 4 items (running, queued or buffered) at every point, and yields `op(0) … op(99)` in order once the event is set |

**Risk:** spawn changes `ProcessMap` for Linux users whose scripts lack a `__main__` guard.
**Fallback:** keep `start_method=None` (platform default) on the `ProcessMap` preset for one minor release, with a `FutureWarning` when the default would differ, and use spawn only on `Map(executor="process")`.

**Risk:** the backpressure loop is the most intricate code in core.
**Fallback:** ship `Map` with the presets unchanged first, and move the presets onto `Map` in a second pull request once G2-1 to G2-5 hold for `Map`.

**Shipped** in two pull requests, as the second fallback suggests: #210 adds `Map`, `executor_scope`, `MapError`, `Failed`, `Prefetch` and `Fold`, and #211 rebuilds the four presets on `Map`.
The first fallback was taken too: `ProcessMap` keeps the platform's start method and raises a `FutureWarning` when that is not spawn, while `Map(executor="process")` uses spawn.
Measured:

- G2-2: at most 7 items were pulled and not yet collected, with a window of 8.
- G2-3: threads raised in 0.40 s (bound 0.5 s); `Map` on processes under spawn in 0.77 to 0.87 s, and `ProcessMap` in 0.429 s (bound 1.5 s).
  The wall-clock tests are marked `slow`, so CI skips them and runs timing-free versions instead (for `ProcessMap`: with 2 workers over 100 items and item 0 failing, at most 10 items start).
- G2-6: the four preset hashes are pinned in a test and unchanged.
- G2-8: run with JAX 0.10.1.
- G2-11: with the head item blocked, at most 4 items were held over the whole run.
- G2-13: 10 × 10 nested items finish in about 0.002 s.
- G2-14: at most 4 items held; the run took 1.005 to 1.009 s against the 1 s block, with results in order.
- G2-1, G2-4, G2-5, G2-7, G2-9, G2-10, G2-12: pass.

## P3: Timeout, RateLimit, Until

| ID | Gate | Pass condition |
|---|---|---|
| G3-1 | Timeout fires | `Timeout(op, seconds=0.1)` around an operator that sleeps 1 s raises `TimeoutError` within 0.15 s |
| G3-2 | Timeout passes | the same wrapper around an operator that sleeps 0.01 s returns its output |
| G3-3 | Retry on timeout | `Retry(Timeout(op, 0.1), attempts=3, base_delay=0, on=(TimeoutError,))` around an operator that hangs twice then returns, returns within 0.35 s |
| G3-4 | Rate | `RateLimit(op, calls=10, period=1.0)` called 50 times from 8 threads takes between 4.0 s and 4.5 s, and no window of 1 s contains more than 10 recorded start times |
| G3-5 | Until bound | `Until(op, pred, max_iter=5)` with a predicate that is never true raises `RuntimeError` after exactly 5 calls of `op`; with `on_max="return"` it returns $x_5$ |
| G3-6 | Until early | with a predicate already true on the input, `op` is called 0 times |
| G3-7 | Async children refused | `Retry`, `Timeout` and `RateLimit` wrapping an operator with `async def _apply` raise `TypeError` at construction |

**Risk:** abandoned threads from `Timeout` pile up when a service hangs for good.
**Fallback:** the `max_abandoned` warning, and `Timeout(…, isolate="process")` in a later phase.

**Shipped** in #215, in the module `pipekit_ops.flow`.
The `max_abandoned` warning shipped; `isolate="process"` has not.
Measured:

- G3-1: `Timeout` fired in 0.1006 s (limit 0.15 s).
- G3-2: a fast `op` returned in 0.0106 s.
- G3-3: 3 calls returned in 0.2029 s (limit 0.35 s).
- G3-4: 50 calls from 8 threads took 4.0021 s, with at most 10 starts in any 1 s window.
- G3-5 and G3-6: `Until` raises after exactly 5 calls (with `on_max="return"` it returns $x_5$), and calls `op` 0 times when `pred` already holds.
- G3-7: `Until` refuses async children too, for both `op` and `pred`, as decision O15 asks, so four operators pass the gate rather than three.

The wall-clock tests for G3-1, G3-3 and G3-4 are marked `slow`; each has a deterministic twin, on events or a fake clock, that runs in CI.

## P4: Store and the disk cache

| ID | Gate | Pass condition |
|---|---|---|
| G4-1 | Default unchanged | `Cache(Identity())` has `pipeline_hash` `24b9f307…0149`, as at `903b0c3`, and the same `hits` / `misses` sequence as today on the core-tour example (`(1, 2)`) |
| G4-2 | Survives a restart | a `Cache(op, store="s")` over a `DirectoryStore` computes 100 items once in one process; a second process with a fresh `Cache` returns the same 100 outputs with `misses == 0` |
| G4-3 | Atomic writes | 8 processes writing the same 100 keys concurrently leave 100 files, each loadable and equal to the computed value |
| G4-4 | Pickles | `pickle.loads(pickle.dumps(Cache(op)))` works, and the copy has no entries |
| G4-5 | Key by field | `Cache(op, key=Get("id"))` called on two dicts with the same `id` and different other fields runs `op` once |
| G4-6 | Unbound name | calling `Cache(op, store="missing")` outside any `store_scope` raises `LookupError` naming `missing` |
| G4-7 | Class in key | `Cache(A())` and `Cache(B())`, where `A` and `B` are different classes with equal configs, never share an entry in one store |

**Risk:** moving the config part of the key to `pipeline_hash(inner)` invalidates nothing on disk today (there is no disk backend), but a later change of `pipeline_hash` framing would.
**Fallback:** a `DirectoryStore` writes a `pipekit-store.json` with a format version, and refuses a directory with another version.

**Shipped** in #216, with the fallback built in from the start: `pipekit-store.json` records version 1.
Measured:

- G4-1: `pipeline_hash(Cache(Identity()))` is still `24b9f307…0149` (pinned), the config is still `{"inner": …}`, and the core-tour example still gives `(1, 2)`.
- G4-2: a first spawned process gives hits and misses `(0, 100)`; a second one, with a fresh `Cache`, gives `(100, 0)` and identical outputs.
- G4-3: 8 spawned writers saving the same 100 keys in shuffled order (20 KB values) leave exactly 100 files and no temporary files, all loadable and correct.
- G4-6: the `LookupError` names `'missing'` both outside any scope and inside another scope.
- G4-7: `A()` and `B()` with equal configs give 2 entries in one shared store.
- G4-4 and G4-5: pass.

## P5: Log, progress, AssertThat, AssertSignature

| ID | Gate | Pass condition |
|---|---|---|
| G5-1 | Log pass-through | `Log()` returns its input object unchanged (`is`) and emits exactly one record per call |
| G5-2 | Progress | `Map(op, progress=10)` over 100 items emits exactly 10 progress records, the last with `done == 100` |
| G5-3 | AssertThat | `AssertThat(Const(False))(x)` raises `QCError`; `AssertThat(Const(True))(x) is x` |
| G5-4 | AssertSignature | with a registered adapter, a carrier with dims `band y x` passes `"band y x"` and `"... y x"`, and fails `"time band y x"` with `QCError`; an unregistered carrier raises with `missing="raise"` and passes with `missing="skip"` |
| G5-5 | Build-time check | `Sequential.summary()` of a pipeline whose upstream signature is `time y x` followed by `AssertSignature("band y x")` reports the mismatch without running data |

**Shipped** in #217.
G5-1 to G5-5 pass (`tests/test_observe_qc_p5.py`, 32 tests).
`progress` is left out of `Map`'s config when it is `None`, and a test pins `pipeline_hash(Map(Identity()))` at `b5098ac5…`, its value before this phase, so every existing `Map` and preset keeps its hash.

## P6: async-aware wrappers (deferred)

`Retry`, `Timeout` and `RateLimit` gain an `_apply_async` used by `Map(executor="async")`, so an async read can be retried and rate-limited on one event loop.
Its gates are written with its design; the P3 refusal (G3-7) is lifted operator by operator.
Nothing of P6 has been built yet.

## P7: schedules as predicate operators

sesmax-experiment decides when a stage of a run is due with [`Due`](https://github.com/jejjohnson/sesmax/blob/main/packages/sesmax-experiment/src/sesmax_experiment/_src/run/schedules.py): `every_chunks(n)`, `every_sim_seconds(interval)` and `every_wall_seconds(interval)`, combined with `|` and `&` and labelled for the run's manifest.
None of it is specific to a model; any loop that checkpoints, logs or evaluates needs the same three clocks.
They are closures today, so a `Branch` on one cannot be saved, and they cannot move up as they are because `|` is already the pipe on `Operator`.

Adds three stateful predicate operators and two combinators to `pipekit_ops.operators`:

- `EveryN(n)` is due on every `n`-th call.
- `EveryWallSeconds(seconds, clock=time.monotonic)` is due on the first call at least `seconds` after it was made or was last due.
- `EveryInterval(interval, key, origin=0.0)` reads a number with the operator `key` (for example `GetIn(["info", "t1"])`) and is due on the call in which that number passes a multiple of `interval` counted from `origin`.
- `AnyOf(*preds)` and `AllOf(*preds)` call every child on every call, so a counting child keeps its count, and combine the answers.

`Branch` and `Switch` also accept an `Operator` as their predicate or key, and an instance built that way round-trips.

| ID | Gate | Pass condition |
|---|---|---|
| G7-1 | Counts | `EveryN(3)` over 10 calls is due at calls 3, 6 and 9 (1-based) and at no other |
| G7-2 | Wall clock | with a fake clock that reads 0 when the operator is made and 0.4·k s at call k, `EveryWallSeconds(1.0)` is due at calls 3, 6 and 9 of 10 |
| G7-3 | Uneven steps | `EveryInterval(1.0, key=Get("t"))` over the times 0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 2.2 is due at 1.2 and 2.1 only; a time one rounding error short of a multiple (0.1 added ten times, `0.9999999999999999`) counts as reaching it |
| G7-4 | Every child asked | `AnyOf(EveryN(2), EveryN(3))` over 6 calls is due at calls 2, 3, 4 and 6, so each child's count is unaffected by the other's answer |
| G7-5 | Round trip | every operator of this phase, and `Branch(EveryN(2), Identity())`, passes `assert_round_trip` |
| G7-6 | Hashes kept | `pipeline_hash` of a `Branch` or `Switch` built with a callable is unchanged (pinned in a test) |
| G7-7 | Callables refused | a bare `lambda` given as `key` to `EveryInterval` or as a child of `AnyOf` raises `TypeError` whose message contains `Lambda` |

**Risk:** `forbid_in_yaml` is a class variable, and `from_state` checks it on the class, so `Branch` cannot be safe for one instance and flagged for another without changing that check.
**Fallback:** leave `Branch` and `Switch` as they are, and add one new class, `When(pred, if_true, if_false)`, which takes only an `Operator` predicate and is not flagged.

**Built in this change** (#381), with the fallback taken as the owner decided: `Branch` and `Switch` are unchanged, and the new `When(pred, if_true, if_false=Identity())` takes only an `Operator` predicate and is not flagged, so G7-5 and G7-7 are checked on `When` in place of `Branch`.
The six operators live in `pipekit_ops/operators/_schedules.py` and `_control.py`, and the schedules' counts, times and last key values are not in their configs, so a loaded copy starts from zero.
`EveryWallSeconds` leaves its `clock` out of the config too: a loaded copy reads `time.monotonic`.
Measured (`tests/test_schedules.py`):

- G7-1: `EveryN(3)` over 10 calls is due at calls 3, 6 and 9.
- G7-2: on the fake clock, `EveryWallSeconds(1.0)` is due at calls 3, 6 and 9 of 10.
- G7-3: `EveryInterval(1.0, key=Get("t"))` is due at 1.2 and 2.1 only; 0.1 added ten times in a loop is `0.9999999999999999` and counts as reaching 1.0. (`sum([0.1] * 10)` is exactly 1.0 on Python 3.12 and later, which compensates the rounding, so the test adds in a loop.)
- G7-4: `AnyOf(EveryN(2), EveryN(3))` over 6 calls is due at calls 2, 3, 4 and 6; `AllOf` of the same over 12 calls is due at 6 and 12.
- G7-5: the five schedules and `When(EveryN(2), Identity())` pass `assert_round_trip`, and each has a case in the gate A1 sweep (`tests/test_gate_a1_round_trip.py`), which lists no operator without one.
- G7-6: `pipeline_hash` of a `Branch` and a `Switch` built with a callable is pinned at its value at `be1b64a` and unchanged.
- G7-7: a bare `lambda` as `EveryInterval`'s `key`, as a child of `AnyOf` or `AllOf`, or as `When`'s `pred` raises `TypeError` naming `Lambda`.
- G0-3: `import pipekit_ops` still loads only standard-library modules.

## P8: a stop that a loop returns

sesmax-experiment stops a `pipekit_cycle.Cycle` by raising its own `RunStopped(reason, frame, resumable, complete)` from inside a step, and keeps the last frame with a `Tap` that writes into a list, because the loop has no way to stop early and hand back where it was.
`Recurrence` can stop early, but its `condition_op` returns a bool, so it cannot say why or whether the run may continue; pipekit-train's callbacks carry a third version of the same idea as `should_stop`.

Adds `Stop(reason, carrier, *, resumable=False, complete=False)` to `pipekit_ops.core`, an exception that an operator raises to end the loop around it.
In pipekit-cycle, `Cycle` and `Recurrence` catch it, record it as `self.stop`, and return `(stop.carrier, state)`, where `state` is the state of the last step that finished; any other exception passes through as today.
pipekit-train's `should_stop` moving onto `Stop` is a separate change in that package.

| ID | Gate | Pass condition |
|---|---|---|
| G8-1 | Early return | a `Cycle` of 10 steps whose step raises `Stop` at step 4 returns the stop's carrier and the state after step 3, and `cycle.stop.reason` is the reason given |
| G8-2 | Flags | `resumable` and `complete` reach `cycle.stop` unchanged, and default to `False` |
| G8-3 | Reset | a second call of the same `Cycle` that runs to the end has `cycle.stop is None` |
| G8-4 | Others pass | a `ValueError` raised at step 4 propagates out of `Cycle` and `Recurrence` unchanged |
| G8-5 | Pickles | `pickle.loads(pickle.dumps(Stop("r", 1.0, resumable=True)))` keeps the reason, the carrier and both flags |
| G8-6 | Hashes kept | `pipeline_hash` of `Cycle` and `Recurrence` is unchanged (pinned in a test) |

**Risk:** a `Stop` raised inside a `Map`, `Retry` or `Try` is caught or collected there before the loop sees it.
**Resolved by design:** `Stop` subclasses `BaseException`, as `KeyboardInterrupt` and `GeneratorExit` do, so it passes through every `except Exception` in the stack (`Map`'s per-item handler, and `Try`, `Retry` and `Coalesce` with `on=(Exception,)`) with no change to those operators; only an explicit `on=(Stop,)` or `on=(BaseException,)` catches it.
The fallback first written here (make `Stop` an `Exception`, and have `Retry`, `Try` and `Map(on_error=…)` re-raise it) is not needed, and pass-through tests check each case instead.

**Built in this change** (#382), the pipekit-ops part: `Stop` in `pipekit_ops/core/_stop.py`, exported from `pipekit_ops.core` and `pipekit_ops` and recorded under `pipekit_ops`, and `Until`, which catches a `Stop` raised by `op` or `pred`, records it as `until.stop` and returns its carrier, with `until.stop` reset to `None` at the start of each call.
The pipekit-cycle part (`Cycle` and `Recurrence`, G8-1, G8-3, G8-4 and G8-6) is #383, built after pipekit-ops 0.4.1, the release that holds `Stop`, which is pipekit-cycle's new floor.

**Built in this change** (#383), the pipekit-cycle part: `Cycle` catches a `Stop` raised by its step, records it as `cycle.stop` and the finished steps as `cycle.steps_done`, and returns `(stop.carrier, state)` with the state of the last finished step; `Recurrence` does the same for a `Stop` raised by its step or its `condition_op`, leaving `converged` false. Both reset `stop` at the start of each call.
Measured (`packages/pipekit-cycle/tests/test_cycle_stop.py`):

- G8-1: a `Cycle` of 10 steps whose step raises at step 4 returns the stop's carrier and the state after step 3, with `cycle.steps_done == 3` and the reason given.
- G8-3: the next call of the same `Cycle`, run to the end, has `cycle.stop is None` and `steps_done == 10`.
- G8-4: a `ValueError` at step 4 propagates out of `Cycle` and `Recurrence` unchanged.
- G8-6: `pipeline_hash` of a `Cycle` and a `Recurrence` is pinned at its value with `_cycle.py` at `79b28a4`, before and after a call that sets `cycle.stop`.
- With `save_history=True`, a stop at step 4 leaves the history of steps 1 to 3; a `Recurrence` stopped at iteration 2 returns with `iters == 1` and `converged` false.
Measured (`tests/test_stop.py`):

- G8-2: `resumable` and `complete` reach the caught exception unchanged in every combination, and default to `False`.
- G8-5: `pickle.loads(pickle.dumps(Stop("r", 1.0, resumable=True)))` keeps the reason, the carrier and both flags (`Stop` pickles through `__reduce__`).
- `Until`: a `Stop` raised at the third call of `op` returns its carrier ($x_2 = 4$ from $x_0 = 1$) with `op` called 3 times, and `until.stop` holds it; the next call, which ends on `pred`, has `until.stop is None`. A `Stop` raised by `pred` is honoured too, and other exceptions pass through as before.
- Pass-through: a `Stop` reaches the caller through `Try(op, Const(0), on=(Exception,))`, `Retry(op, attempts=3, base_delay=0, on=(Exception,))` (with `op` called once) and `Timeout(op, 1.0)`; `Try(…, on=(Stop,))` catches it.
- Pass-through in `Map`: under `executor="serial"` and `"thread"`, with each of `on_error="raise"`, `"collect"` and `"log_and_continue"`, a `Stop` raised by item 3 of 10 reaches the caller as a `Stop`, not a `MapError`, and nothing is logged at WARNING or above.
- `Until`'s `pipeline_hash` is pinned at its value at `be1b64a` and unchanged, before and after a call that sets `until.stop`.

## P9: setup and teardown

sesmax-experiment's monitors start and end with the run, and [`run_chunks`](https://github.com/jejjohnson/sesmax/blob/main/packages/sesmax-experiment/src/sesmax_experiment/_src/run/chunks.py) calls them by hand inside a `try`/`finally` that ends only those whose start returned, because one of them installs signal handlers that must be put back.
An operator has no hook for this today, so each loop that holds a resource (a handler, an open file, a thread) wires it up itself; pipekit-train's `on_train_begin` is a second copy.

Adds `Operator.open()` and `Operator.close(ok)`, which do nothing by default, and `opened(op)`, a context manager that opens the operators of a pipeline in order and, on leaving, closes those that opened in the reverse order, with `ok` false when the block raised.
`Sequential`, `Graph` and the wrappers (`Branch`, `Switch`, `Try`, `Retry`, `Timeout`, `RateLimit`, `Until`, `Cache`, `Map` and its presets) forward both calls to their children.

| ID | Gate | Pass condition |
|---|---|---|
| G9-1 | Order | for `Sequential([a, b, c])` under `opened`, the opens run as `a, b, c` and the closes as `c, b, a` |
| G9-2 | Partial open | when `b.open()` raises, `a.close(ok=False)` runs, `c` is never opened, and the error propagates |
| G9-3 | Failure seen | an exception inside the block closes every operator with `ok=False` and propagates; a clean exit closes with `ok=True` |
| G9-4 | Nested | an operator inside `Branch(EveryN(2), Retry(Sequential([op])))` is opened and closed exactly once |
| G9-5 | Nothing changes | `get_config` and `pipeline_hash` of every public operator are unchanged, and calling an operator outside `opened` behaves as today |

**Risk:** a container that forgets to forward leaves its children unopened, silently.
**Fallback:** a test over `public_operators(pipekit_ops)` that wraps a recording operator in each container and checks it is opened and closed.

**Built in this change** (#384), with the forwarding replaced by one walk: `Operator` gains `open()`, `close(ok)` and `children()`, and `opened(op)` in `pipekit_ops/core/_lifecycle.py` walks the tree with `children()` instead of each container forwarding the calls.
The default `children()` reads the public attributes in the order they were set and takes each operator, or the operators in a list, tuple or dict, so the containers need no code; `Graph` overrides it with its nodes in the order they run, each operator once, and `Cache` with `key` before `inner`.
`opened` opens parents before children and each instance once, so an operator placed twice in a `Graph` opens once.
A `Stop` leaving the block closes with `ok=True` when it is `resumable` or `complete`, and with `ok=False` otherwise.
Every operator is closed even when one close raises; the first close error then propagates, or is added as a note to the error of the block.
Measured (`tests/test_lifecycle.py`):

- G9-1: for `Sequential([a, b, c])` the log reads `open a, open b, open c, close c True, close b True, close a True`.
- G9-2: when `b.open()` raises, the log reads `open a, close a False`, and the `OSError` propagates without the block running.
- G9-3: a `ValueError` in the block closes each with `ok=False` and propagates; a clean exit closes with `ok=True`.
- G9-4: an operator inside `When(EveryN(2), Retry(Sequential([op]), attempts=2, base_delay=0, on=(OSError,)))` is opened and closed once over two calls (`When` from P7 in place of `Branch`).
- G9-5: `get_config` and `pipeline_hash` of every case of the gate A1 sweep are the same before and after `opened`.
- Sweep (the fallback, built as a check of every container): for every case of the gate A1 sweep, plus `Branch`, `Switch`, `Coalesce` and a `Cache` with a `key`, the operators that `children()` returns are exactly those whose records the operator's `get_config()` nests, and `opened` opens and closes each once. A `Cache.children` that leaves out `key` fails it.

## P10: run-level guards

Two of sesmax-experiment's monitors read nothing of the model: `WatchdogMonitor`, a wall-clock budget for a whole run that stops it at the next chunk edge, and `SignalMonitor`, which notes a scheduler's `SIGTERM` and stops the run at the next edge so that a checkpoint can be written.
They are the run-level partners of `Timeout`, which abandons one call.

Adds two pass-through operators to `pipekit_ops.operators`, next to `Timeout` and `Until`:

- `Deadline(seconds, clock=time.monotonic)` starts its clock in `open()`, or at its first call if it was never opened, and raises `Stop(resumable=True)` at the first call after the budget is spent.
- `StopOnSignal(signals=(SIGTERM, SIGINT))` installs handlers in `open()` that only note the signal, raises `Stop(resumable=True)` at the next call, and puts the previous handlers back in `close()`.

| ID | Gate | Pass condition |
|---|---|---|
| G10-1 | Budget | under `opened`, with a fake clock that reads 0 at `open()` and k s at call k, `Deadline(2.5)` returns its input unchanged (`is`) on calls 1 and 2 and raises `Stop` with `resumable=True` on call 3 |
| G10-2 | Signal | under `opened`, after `os.kill(os.getpid(), SIGTERM)`, the next call of `StopOnSignal()` raises `Stop` whose reason names `SIGTERM` |
| G10-3 | Handlers restored | after `opened` exits, normally or by an exception, the handler of each signal is the one that was there before |
| G10-4 | Main thread | `StopOnSignal().open()` called from another thread raises `ValueError` |
| G10-5 | In a cycle | under `opened` and with the clock of G10-1, a `Cycle` of 10 steps whose step is `Sequential([op, Deadline(2.5)])` returns the state after step 2 with `cycle.stop.resumable` true |
| G10-6 | Round trip | both operators pass `assert_round_trip` |

**Risk:** a signal handler can only be installed from the main thread, so `StopOnSignal` inside a `ThreadMap` worker cannot work.
**Fallback:** it refuses at `open()` (G10-4), and its documentation says to put it in the outer loop.

**Built in this change** (#385), with the fallback taken: both operators live in `pipekit_ops/operators/_flow.py` and pass their input through.
`StopOnSignal` also refuses a call from another thread or process than the one that opened it, so a copy inside a `ThreadMap` or `ProcessMap` worker raises instead of never firing; never opened, it passes every input through.
Its config is the signal names (`{"signals": ["SIGTERM", "SIGINT"]}`), and `Deadline`'s leaves out the clock, so a loaded copy reads `time.monotonic`.
Measured (`tests/test_run_guards.py`):

- G10-1: with a clock that reads 0 at `open()` and k s at call k, `Deadline(2.5)` returns its input (`is`) on calls 1 and 2 and raises on call 3 a `Stop` with `resumable=True`, the third input as its carrier, and the reason `"deadline of 2.5 s passed after 3 s"`.
- G10-2: after `os.kill(os.getpid(), SIGTERM)`, the next call raises a resumable `Stop` whose reason names `SIGTERM`.
- G10-3: after `opened` exits, normally or by a `ValueError`, the handlers of `SIGTERM` and `SIGINT` are the ones installed before.
- G10-4: `StopOnSignal().open()` in another thread raises `ValueError`; so does a call from another thread while it is open.
- G10-6: both pass `assert_round_trip`, and each has a case in the gate A1 sweep.
- G10-5 (with #383, in pipekit-cycle): under `opened` and with the fake clock, a `Cycle` of 10 steps whose step is `Sequential([op, Deadline(2.5)])` returns the state after step 2, the stop's carrier one step ahead, and `cycle.stop.resumable` true.

The rest of what sesmax-experiment built beside the operators belongs to pipekit-experiment, not here: a checkpoint store that writes each step under a temporary name, renames it when done and keeps the newest few and every N-th, a JSON-lines `MetricWriter` and a writer that fans out to several, and a manifest of package versions and the git commit.

## Order and dependencies

```
P1  dict plumbing, iterables
 │
 ▼
P2  Map, executors, presets ──► P3  Timeout, RateLimit, Until
 │                               │
 ▼                               ▼
P4  Store, disk cache ────────► P5  Log, progress, asserts
                                 │
                                 ▼
                                P6  async-aware wrappers
```

P1 has no dependencies and unblocks `Fold` and `BatchedMap`'s rebuild.
P3 needs P2 only for `Timeout`'s shared pool and the async refusal; it can start in parallel once `Map`'s worker helpers exist.
As built, `Timeout` starts a daemon thread per call instead of using a shared pool (see [decisions.md](decisions.md)), and the five phases landed as a stack of pull requests in the order P1, P2, P3, P4, P5.
P4 needs `Get` from P1 for `key=` and the pickling rules from P2.
P5 needs `Map` for `progress`.
P7 needs nothing but P1's `Get` for its keys, and can land on its own.
P8 comes before P9 and P10: P9's `opened` is useful alone, but P10's guards end a loop by raising P8's `Stop` and start their clocks and handlers in P9's `open()`.
P8's change to `Cycle` and `Recurrence` lands in pipekit-cycle after the pipekit-ops release that holds `Stop`.

---
status: draft
version: 0.1.0
---

# Operators

The groups other than execution, in the order of [README.md](README.md).
Each section says what was wrong before this design (at `903b0c3`), what the operators do, and how the Sentinel-2 job uses them.
Every operator in sections 1 to 5 has shipped, in phases P1 to P5 of [../roadmap.md](../roadmap.md); those in sections 6 and 7 are built in phases P7 and P8 and not yet released. Where the build departed from the design, an "As built" note says so.

## 1. Dict plumbing

### Before this design

`Graph` returns a dict of its outputs (`packages/pipekit-ops/src/pipekit_ops/_base/graph.py`), `Fanout` returns a dict of its branches (`packages/pipekit-ops/src/pipekit_ops/combine.py`), and STAC items are nested dicts.
Every reshape is a `Lambda`, which is flagged `forbid_in_yaml` (`packages/pipekit-ops/src/pipekit_ops/blocks.py`), so one `Lambda(lambda d: d["id"])` stops the whole pipeline from round-tripping through `loads(dumps(...))`.

### Semantics

| Operator | Input $x$ | Output | Missing key |
|---|---|---|---|
| `Get(key)` | mapping or sequence | `x[key]`; with a tuple `(k0, k1)`, the tuple `(x[k0], x[k1])` | `KeyError` / `IndexError`, or `default` if given (as built, `default` also catches `TypeError`, as toolz does) |
| `GetIn(keys)` | nested mappings | `x[k0][k1]…` | `KeyError`, or `default` if given (as built, also for `IndexError` and `TypeError`) |
| `Pick(keys)` | mapping | `{k: x[k] for k in keys}` in the order of `keys` | `KeyError` |
| `Dissoc(keys)` | mapping | $x$ without `keys` | ignored, as toolz `dissoc` |
| `Rename(mapping)` | mapping | keys renamed, order kept | ignored; a rename that collides with a kept key raises `ValueError`; as built, old keys must be `str` (they are JSON keys in the config), and mapping two old keys to one new key is refused |
| `Merge()` | $m \ge 1$ mappings, or one sequence of them | union; for a key in several inputs, the last wins; as built, `Merge()` with no inputs returns `{}`, like toolz | n/a |
| `Assoc(key, op)` | mapping | a copy with `key: op(x)` | n/a |
| `UpdateIn(keys, op)` | nested mappings | a copy with the value at the path replaced by `op(value)` | `KeyError` unless `default` is given, in which case `op(default)` is stored and missing dicts along the path are created (toolz `update_in`) |
| `ValMap(op)` | mapping | `{k: op(v)}` | n/a |

Inputs are never mutated: every output that is a dict is a new dict; the values are not copied.
`Dissoc` keeps the input's key order, which toolz can lose.
A `Get` key that is not a `str`, `int` or tuple of them is refused at construction, so the config stays JSON.
`Get` and `GetIn` take a sequence of keys in different ways on purpose: `Get(("a", "b"))` picks two keys, `GetIn(("a", "b"))` walks a path; this is toolz's split (`get` vs `get_in`).

`UpdateIn` replaces the planned `OnKey(key, op)`: `OnKey("scene", op)` is `UpdateIn(("scene",), op)`, and toolz's name says what it does with nested keys too.
`Assoc` covers the case `OnKey` did not, adding a value computed from the whole dict.

### Running example

The summary graph returns `{"n_found", "n_kept", "per_tile", "scenes"}`.
The report sent to a dashboard needs everything except the scenes, with shorter key names.

```python
import pipekit_ops as pk

# Shapes: T ≤ 25 tiles

# today (pipekit-ops)
drop_pixels = pk.Dissoc(("scenes",))
# today (pipekit-ops)
shorter = pk.Rename({"n_found": "found", "n_kept": "kept"})
# today (pipekit-ops)
to_report = drop_pixels | shorter
# dict of 4 → dict of 3
report = to_report(summary)
```

## 2. Iterables

### Before this design

Only the parallel maps took a list, and they all did the same thing: one operator per item.
Filtering, grouping and counting were `Lambda`s, or Python outside the pipeline.

### Semantics

Let $n$ be the number of items.

| Operator | Output | Notes |
|---|---|---|
| `Filter(pred)` | items with `pred(item)` truthy, in order | `pred` is an operator, often a `Sequential` ending in a comparison operator |
| `Remove(pred)` | items with `pred(item)` falsy | the toolz name; easier to read than `Filter(Not(pred))` |
| `Reduce(op, initial)` | $a_n$, where $a_0$ is `initial`, $a_{i+1} = f(a_i, x_i)$, $x_i$ is item $i$ and $f$ is `op` called on the tuple `(a_i, x_i)` | `op` takes one tuple, because an operator takes one carrier; no `initial` and $n = 0$ raises `TypeError` |
| `Fold(op, initial, chunksize, combine, executor)` | the same value as `Reduce` when `op` is associative and `initial` is its identity | chunks of `chunksize` are reduced in parallel through `Map`, then the partial results are reduced with `combine` (default `op`); toolz `sandbox.fold` |
| `PartitionAll(n)` | tuples of `n` consecutive items, the last shorter | replaces the planned `Chunk`, see [../toolz.md](../toolz.md) |
| `Concat()` | one flat list | flattens exactly one level; replaces the planned `Flatten` |
| `Zip(strict=True)` | list of tuples | unequal lengths raise `ValueError` unless `strict=False` |
| `GroupBy(key)` | `dict[group, list]` | groups in first-seen order; lists keep input order |
| `CountBy(key)` | `dict[group, int]` | |
| `Count()` | `int` | `len(x)` if defined, else consumes the iterable |
| `Unique(key=None)` | first occurrence of each item | needs hashable items or keys |
| `Take(n)` | the first `n` items | stops pulling after `n`, so a lazy input is read no further |
| `SortBy(key, reverse=False)` | sorted list | stable |

`Reduce` takes a tuple instead of two arguments because `Operator.__call__` maps positional arguments to `_apply`, and a `Sequential` passes one carrier between steps (`packages/pipekit-ops/src/pipekit_ops/_base/sequential.py`).
An operator written for `Reduce` reads `acc, item = pair`.

### Running example

```python
# Shapes: N ≈ 300 items; K kept; T ≤ 25 tiles

# today (pipekit-ops)
cloud_cover = pk.GetIn(("properties", "eo:cloud_cover"))
# user
is_clear = MaxCloud(40.0)
# today (pipekit-ops)
clear_enough = cloud_cover | is_clear
# today (pipekit-ops)
keep = pk.Filter(clear_enough)
# (N items) → (K items)
kept = keep(found)

# today (pipekit-ops)
tile_id = pk.GetIn(("properties", "s2:mgrs_tile"))
# today (pipekit-ops)
per_tile = pk.CountBy(tile_id)
# (K items) → dict of ≤ T ints
counts = per_tile(kept)
```

## 3. Flow

`Timeout`, `RateLimit` and `Until` shipped in phase P3 (#215), in `packages/pipekit-ops/src/pipekit_ops/flow.py`, and `Deadline` and `StopOnSignal` in phase P10 (#385).
`Timeout`, `RateLimit` and `Until` refuse a child whose `_apply` is `async def`, with a `TypeError` at construction (decision O15), and a bare `lambda` child with a `TypeError` that names `Lambda`.

### Timeout

`Timeout(op, seconds)` runs `op(x)` in a worker thread and waits at most `seconds` for it.
If `op` has not returned, `Timeout` raises the builtin `TimeoutError`, which is what `Retry(…, on=(TimeoutError,))` catches.

The worker thread is abandoned, not killed: Python cannot stop a thread safely.
It keeps running until `op` returns, and its result is dropped.
That is acceptable for the case this exists for, a network read with no timeout of its own, and it is documented as such.
To bound the damage, `Timeout` uses one small shared pool per process, and logs a warning when more than its `max_abandoned` (default 8) threads are still running.

**As built**, `Timeout` starts a daemon thread per call instead of a shared pool, and runs it in a copy of the caller's context.
A pool's workers are joined at interpreter exit, so one call that hangs for good would stop the process from exiting, and a bounded pool full of hung workers would make later calls time out without ever running.
Abandoned calls are tracked process-wide, and the `max_abandoned` warning goes to the `pipekit_ops.flow` logger.

Alternatives considered: `signal.alarm` works only in the main thread on POSIX, so it fails inside `Map(executor="thread")`; a process per call kills cleanly but costs a process start and pickling per item.
A process-based timeout is possible later as `Timeout(op, seconds, isolate="process")`.

### RateLimit

`RateLimit(op, calls, period)` allows at most `calls` starts of `op` in any window of `period` seconds.
It is a sliding-window limiter: it keeps the start times of the last `calls` calls, and a new call waits until the oldest is more than `period` seconds old.
As built, the window is half-open: a new call is admitted once the oldest start is at least `period` seconds old, because with a strict "more than" a fake clock spins forever on ties.
A pickled or loaded `RateLimit` starts with fresh state, and a JAX tracer is refused.
The state is shared by all threads in the process, behind a lock; the sleep happens outside the lock.

The state does not cross processes.
On a pool of $p$ processes each worker has its own limiter, so the API sees up to $p$ times `calls` per `period`.
Two ways to keep a global limit: divide `calls` by $p$, or keep the rate-limited read on threads and send only CPU work to processes.
A cross-process limiter needs shared state (a manager or a file lock) and is out of scope for core.

Placement matters, and the docs show it: `Retry(RateLimit(read))` makes every retry wait for a slot, while `RateLimit(Retry(read))` lets one slot cover several attempts.

### Until

Let $f$ be `op`.
`Until(op, pred, max_iter, on_max="raise")` sets $x_0 = x$ and $x_{i+1} = f(x_i)$, and returns the first $x_i$ for which `pred(x_i)` is truthy, checking $x_0$ first.
If $i$ reaches `max_iter` first, it raises `RuntimeError` (`on_max="raise"`) or returns $x_m$ (`on_max="return"`), where $m$ is `max_iter`.
`max_iter` is required, so a pipeline cannot loop forever.
As built, if `pred` holds on $x_m$, `Until` returns it instead of raising, and `max_iter=0` only checks the input.

As built in phase P8 (#382), a `Stop` raised by `op` or `pred` ends the loop: `Until` records it as `until.stop` and returns its carrier, and resets `until.stop` to `None` at the start of each call (section 7).

It is the stateless sibling of `pipekit_cycle.Recurrence(step_op, condition_op, max_iters)` (`packages/pipekit-cycle/src/pipekit_cycle/cycle.py`), which threads a carry state and lives in pipekit-cycle.
In the running example, `Until(NextPage(), IsLastPage(), max_iter=50)` walks STAC search pages; toolz has no name for it (`iterate` is the infinite version).

### Deadline and StopOnSignal

Built in phase P10 (#385), in `packages/pipekit-ops/src/pipekit_ops/operators/_flow.py`.
Both pass their input through unchanged and end the loop around them by raising a `Stop` with `resumable=True` whose carrier is that input (section 7), so a `Cycle`, a `Recurrence` or an `Until` returns the last good state and the run can be checkpointed and resumed.
Both take their clock or handlers in `open()` under `opened` (section 8), and neither keeps them in its config, so a loaded copy starts fresh.

- `Deadline(seconds, clock=time.monotonic)` raises at the first call at least `seconds` after `open()`, with the reason `"deadline of 21600 s passed after 21604 s"`. A `Deadline` that was never opened starts its clock at its first call, and `close()` clears it, so each run under `opened` gets its own budget.
- `StopOnSignal(signals=(SIGTERM, SIGINT))` installs handlers in `open()` that only note the signal, raises at the next call with the reason `"received SIGTERM"`, and puts the previous handlers back in `close()`. Python runs signal handlers in the main thread only, so `open()` elsewhere raises `ValueError`, and so does a call from another thread or process than the opener's, such as a `Map` worker; it belongs in the outer loop. Never opened, it passes every input through.

Which to use:

| Need | Operator |
|---|---|
| One call may hang | `Timeout`: abandons that call and raises `TimeoutError` |
| A whole run has a wall-clock budget | `Deadline`: lets each step finish, then stops the run resumably |
| The scheduler may preempt the node | `StopOnSignal`: stops the run resumably at the next step after `SIGTERM` |

```python
# Shapes: frame → frame, one chunk per step
# user
advance = AdvanceChunk(model)

# today (pipekit-ops)
step = pk.Sequential([advance, pk.Deadline(6 * 3600.0), pk.StopOnSignal()])

# today (pipekit-cycle)
cycle = Cycle(step_op=step, n_steps=10_000)
with pk.opened(step):
    frame, chunk = cycle(frame0, 0)
if cycle.stop is not None and cycle.stop.resumable:
    write_checkpoint(frame, chunk)
```

## 4. Cache and store

### Before this design

`Cache(inner)` kept a private dict, keyed by `sha256(input key ‖ 0x00 ‖ stable_json(inner.get_config()))` (`packages/pipekit-ops/src/pipekit_ops/cache.py`).
The module docstring said a disk backend lands in v0.2, and the master plan reserves Group K for it.
Three problems besides the missing backend (all three fixed in P4, #216):

- The cache holds a `threading.Lock`, so a pipeline with a `Cache` cannot go to a process pool, and `check_pickleable` does not say so.
- An input without `tobytes` is keyed by `repr`, which for a STAC item dict is long and, for objects with a default `repr`, includes a memory address, so the key changes on every run.
- There is no way to key by a field, the way toolz `memoize(key=…)` allows.

### Store

```python
# today (pipekit-ops): store.py, runtime-checkable
class Store(Protocol):
    def __contains__(self, key: str) -> bool: ...
    def load(self, key: str) -> Any: ...
    def save(self, key: str, value: Any) -> None: ...
```

Keys are 64-character hex digests, so a store never has to sanitise them.
As built, `DirectoryStore` refuses any other key, which also blocks path traversal.
Two stores ship in core:

| Store | Where | Concurrency |
|---|---|---|
| `MemoryStore()` | a dict | a lock; threads in one process |
| `DirectoryStore(root, codec="pickle")` | `root/ab/abcdef….pkl`, two-level fan-out | writes go to a temporary file and are renamed into place, so readers never see a partial value; processes on one file system can share it; the last writer wins |

`codec="pickle"` is the only codec in core; pickle loads run code, so a `DirectoryStore` is for directories the user controls, and the docs say so.
As built, each save is `fsync`ed before the rename, and `DirectoryStore` writes a format marker, `root/pipekit-store.json` with version 1, and refuses a directory of another version (the P4 fallback in [../roadmap.md](../roadmap.md)).
A `MemoryStore` pickles as a snapshot with a fresh lock.
Carrier-specific stores (Zarr for xarray, COG for geoarrays, an object store) live in xrops and geoops and only implement the three methods.

### Cache, extended

`Cache(inner, store=None, key=None)`:

- `store=None` keeps the earlier behaviour exactly: a private `MemoryStore`, the same config `{"inner": …}` and the same `pipeline_hash`.
- `store="scenes"` names a store that `store_scope(scenes=...)` binds at run time; the name is in the config, the directory is not, for the same reason the executor is not (decision O5).
  An unbound name raises `LookupError` naming the store.
- `key=op` computes the input key from `op(x)` instead of from `x`, so `Cache(read, key=Get("id"))` keys a scene by its STAC ID.
- The config part of the key becomes `pipeline_hash(inner)`, which equals `sha256(stable_json(inner.state))`: it covers nested operators and the inner class's module and name, which `get_config()` alone does not (two different classes with the same config collided before).
  For in-memory caches this only changes keys inside one process, which nobody can observe.
  As built, the key is `sha256(input key ‖ 0x00 ‖ pipeline_hash(inner))`, with `‖ 0x00 ‖ pipeline_hash(key)` appended when `key` is set, so `key=Get("id")` and `key=Get("name")` never share an entry either.
- The input key covers every array byte, also inside a dict, list, tuple, dataclass, xarray object or JAX pytree, at any depth (#441); a dask array is keyed by its name, without computing it.
  A dict is keyed in insertion order, since an operator may stack its values in that order.
  An input without arrays is still keyed by `repr`.
- `__getstate__` drops the lock and the private entries, so a `Cache` pickles; `hits` and `misses` stay per process.
- As built, `Cache.clear()` clears only a private store, never a shared named one, and `store` must be a `str`.
  `Cache` does not yet refuse an async child (decision O15).

### Why no `Checkpoint`

The gap list proposed `Checkpoint(store)`.
With a named store, `Cache(op, store="scenes")` already is that: it saves each result under a stable key and skips the work on a rerun.
A second class with the same behaviour would split the docs, and `pipekit_train.Checkpoint` (`packages/pipekit-train/src/pipekit_train/callbacks.py`) already means "save model state every $N$ steps".
A pass-through writer that persists without reading back is a `Sink`.

### Running example

```python
# Shapes: K kept items

# today (pipekit-ops)
scene_id = pk.Get("id")
# today (pipekit-ops)
cached = pk.Cache(retried, store="scenes", key=scene_id)
# today (pipekit-ops)
scratch = pk.DirectoryStore("/scratch/s2")
# today (pipekit-ops)
in_scratch = pk.store_scope(scenes=scratch)
with in_scratch:
    # 1 item → 1 scene
    scene = cached(item)
```

After a crash, a rerun loads every scene already in `/scratch/s2` and reads only the rest.

## 5. Observe and QC

### Before this design

`Tap`, `ShapeTrace`, `Quarantine` and `AssertCallable` hold closures and set `forbid_in_yaml` (`packages/pipekit-ops/src/pipekit_ops/observe.py`, `packages/pipekit-ops/src/pipekit_ops/qc.py`).
They are right for notebooks and they block a production pipeline from round-tripping.
`AssertShape` and `AssertDType` read `.shape` and `.dtype` with `getattr`; before P5, no check used the named-dim `Signature` that the adapter registry already provides.

### Log

`Log(message="call {n}: {type} {signature}", level="INFO", logger="pipekit_ops")` passes its input through and writes one `logging` record per call.
The record's message is formatted with three fields: `{n}` (calls so far in this process), `{type}` (the input's class name) and `{signature}` (`signature_of(x).format()` when an adapter is registered, else `?`).
Everything else is left to `logging`: handlers, levels, JSON formatters.
`Log` is serialisable because it holds only strings.
As built, a message that names any other field raises `ValueError` at construction, `Log` counts calls even when its logger is disabled for the level (it then writes nothing), and, like `Tap`, it warns once when it runs at trace time.

### Progress, through Map

A progress bar needs to know $n$ and the count done so far; both live in `Map`, not in a pass-through step.
`Map(…, progress=every)` logs `done`, `failed`, `in_flight`, `n` (when the input has a length) and items per second every `every` completed items, at INFO on `pipekit_ops.parallel`.
As built, the count is of released items, the values are also attributes of the record (`done`, `failed`, `in_flight`, `n`, `rate`), and `progress` is left out of `Map`'s config when it is `None`, so existing hashes do not change.
A standalone `Progress` operator is not added (decision O11).

### AssertThat and AssertSignature

`AssertThat(pred, message)` is `AssertCallable` with an operator instead of a closure: it raises `QCError` (`packages/pipekit-ops/src/pipekit_ops/qc.py`) when `pred(x)` is falsy and passes $x$ through otherwise.
`AssertCallable` stays for notebooks.

`AssertSignature(pattern, dtype=None, missing="raise")` reads `signature_of(x)` and raises `QCError` unless `Signature.matches(pattern)` is true (`packages/pipekit-ops/src/pipekit_ops/signature.py`) and, if `dtype` is set, the signature's dtype equals it.
If no adapter is registered for $x$, `missing="raise"` raises `QCError`, and `missing="skip"` passes $x$ through.
Its `compute_output_signature` checks the input signature against the pattern at build time, so `Sequential.summary()` reports a mismatch before any data runs.
As built, the mismatch is raised, which is how `compute_output_signature` errors already surface; an unknown or foreign signature passes through.
It never reads the carrier itself, only the adapter, so it keeps rule 1 of [../vision.md](../vision.md).

### Running example

```python
# Shapes: B = 4 bands; y, x pixels

# user
valid = ValidFraction()
# user
at_least_half = AtLeast(0.5)
# today (pipekit-ops)
mostly_valid = valid | at_least_half
# today (pipekit-ops)
check_valid = pk.AssertThat(mostly_valid, message="under 50 % valid pixels")
# today (pipekit-ops)
check_dims = pk.AssertSignature("band y x", dtype="uint16")
# today (pipekit-ops)
note = pk.Log("read {n}: {signature}", level="DEBUG")
# today (pipekit-ops)
screen = check_dims | check_valid | note
```

## 6. Schedules and When

Built in phase P7 (#381), in `packages/pipekit-ops/src/pipekit_ops/operators/_schedules.py` and `_control.py`.
A schedule is a predicate operator that says whether a step is due on this call, so "every 20 chunks or every 30 minutes" is one saved operator instead of a closure.

- `EveryN(n)` is due on calls $n, 2n, 3n, \dots$, counting from 1.
- `EveryWallSeconds(seconds, clock=time.monotonic)` is due on the first call at least `seconds` after it was made or was last due.
- `EveryInterval(interval, key, origin=0.0)` reads a number $t$ with the operator `key` and is due on the call in which $c(t) = \lfloor (t - t_0)(1 + 10^{-9}) / \Delta \rfloor$ grows, where $\Delta$ is `interval` and $t_0$ is `origin`; a call that jumps over several multiples is due once.
- `AnyOf(*preds)` and `AllOf(*preds)` call every child on every call, without short-circuiting, so a counting child keeps its count; `|` is already the pipe, so they stand in for "or" and "and".
- `When(pred, if_true, if_false=Identity())` runs `if_true` when the operator `pred` is truthy and `if_false` otherwise.

A schedule's count, last time or last key value is not in its config, so a loaded copy starts from zero; `EveryWallSeconds` leaves its `clock` out too, and a loaded copy reads `time.monotonic`.
`When` is `Branch` with an operator predicate: it is not flagged `forbid_in_yaml`, so it round-trips, while `Branch` and `Switch` keep their callables and their hashes.
A bare `lambda` as a key, a child or `When`'s predicate is refused with a `TypeError` that names `Lambda`.

```python
# Shapes: one carrier per chunk of a run
# today (pipekit-ops)
checkpoint_due = pk.AnyOf(pk.EveryN(20), pk.EveryWallSeconds(1800.0))
# today (pipekit-ops)
daily = pk.EveryInterval(86_400.0, key=pk.GetIn(["info", "t1"]))
# user
write = WriteCheckpoint()
# today (pipekit-ops)
stage = pk.When(checkpoint_due, write)
```

## 7. Stop

Built in phase P8 (#382), in `packages/pipekit-ops/src/pipekit_ops/core/_stop.py`, and exported from `pipekit_ops.core` and `pipekit_ops`.
`Stop(reason, carrier=None, *, resumable=False, complete=False)` is the exception an operator raises to end the loop around it and hand back where it was.
`reason` says why, for a log or a run record, and `carrier` is the carrier at the point of the stop, which the loop returns.

The two flags are the ones a run record needs, and neither means the state diverged:

- `resumable` means the state is good and the run may be continued from it, for example when a wall-clock budget ran out or the scheduler sent `SIGTERM`.
- `complete` means the run has reached what it was for and ends early, for example when a spin-up reached a steady state.

`Stop` subclasses `BaseException`, as `KeyboardInterrupt` does, so it passes through `Map`'s per-item handler and through `Try`, `Retry`, `Coalesce` and `Timeout` unchanged; only `on=(Stop,)` or `on=(BaseException,)` catches it.
It pickles with its flags.
`Until` honours it (section 3), and so do `Cycle` and `Recurrence` in pipekit-cycle (#383), which record it as `stop` and return its carrier with the state of the last finished step.
Under `opened` (section 8), a `Stop` that is `resumable` or `complete` counts as a clean end, so each operator is closed with `ok=True`.

```python
# Shapes: one carrier per step
# user
def step(x):
    if x > 100:
        raise pk.Stop("past 100", x, resumable=True)
    return 2 * x

# today (pipekit-ops)
loop = pk.Until(pk.Lambda(step), pk.Lambda(lambda x: False), max_iter=50)
# 1 → 128, and loop.stop.reason == "past 100"
x = loop(1)
```

## 8. Setup and teardown

Built in phase P9 (#384), in `packages/pipekit-ops/src/pipekit_ops/core/_lifecycle.py` and on `Operator`, and exported from `pipekit_ops.core` and `pipekit_ops`.
An operator that holds a resource for a run (a signal handler, a clock, an open file) overrides `open()` to acquire it and `close(ok)` to release it; both do nothing by default.
`opened(op)` is a context manager that opens every operator of a pipeline before the block, parents before children and in the order they run, and on leaving closes those that opened, newest first.
`ok` is `False` when the block raised, or ended on a `Stop` that is neither `resumable` nor `complete`.
If an `open()` raises, the operators already opened are closed with `ok=False`, and the error propagates.

`opened` finds the operators with `children()`, which returns the operators an operator holds directly.
The default reads its public attributes in the order they were set, so a new container needs no code unless its children run in another order; `Graph` and `Cache` override it.
Each instance is opened once, even when it sits in two places of a `Graph`.
Under `Map` with a thread or process executor, the operators are opened in the calling process only.
Calling an operator outside `opened` works as before, and neither method changes `get_config` or `pipeline_hash`.

```python
# Shapes: one carrier per step
# user: an operator that holds a file for the run
class Append(pk.Operator):
    def __init__(self, path):
        self.path = path

    def open(self):
        self._file = open(self.path, "a")

    def close(self, ok):
        self._file.close()

    def _apply(self, x):
        self._file.write(f"{x}\n")
        return x

# today (pipekit-ops)
pipe = pk.Sequential([advance, Append("log.txt")])
with pk.opened(pipe):
    x = pk.Until(pipe, done, max_iter=100)(x0)
```

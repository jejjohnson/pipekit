---
status: accepted
version: 0.2.0
---

# Design: what the Equinox backend trains and what it returns

The Equinox backend hands the optimiser every array in the model, and returns the model as it was at the last step. This page proposes three changes. The optimiser should see only the leaves that are meant to be trained, a model that holds a PRNG key should train and save, and a run should be able to return the model at its best validation score. The case that found all three is a normalizing flow from gauss_flows, trained in its docs through `TrainingLoop` in place of flowjax's `fit_to_data` ([gauss_flows#221](https://github.com/jejjohnson/gauss_flows/issues/221)). D25 to D27 in [`decisions.md`](decisions.md) record the choices, which the owner accepted on 2 Dec 2026 with both recommendations of §10.

## 1. Motivation

Four places in the Equinox backend choose the model's arrays with `eqx.is_array`:

- `TrainState.create` builds the optimiser state from them (`backends/equinox/_state.py:61`).
- `train_step` passes them to `optimizer.update` (`_state.py:194`), while `eqx.filter_grad` differentiates the floating-point arrays only.
- `save_state` and `restore_state` checkpoint them (`_state.py:238`, `:278`).
- `EquinoxModelOp.serialize_weights` writes every leaf with `eqx.tree_serialise_leaves` (`backends/_equinox_ops.py:64`) for the artifact's hash, and pipekit-jax writes the `eqx.is_array` leaves for its weights (`pipekit_jax/weights.py:135`).

Three things go wrong:

- **A model with a key or an integer leaf does not train.** The gradient tree has `None` where the parameter tree has the leaf, so `optimizer.update` stops with a pytree-structure error. gauss_flows's `FFJORD` holds its Hutchinson probes' key as a field (`trace_key`), so a flow with an FFJORD layer fails at the first step.
- **A frozen leaf drifts.** Equinox and paramax freeze a leaf by stopping its gradient (`paramax.NonTrainable`). Under Adam a zero gradient gives a zero update, but under AdamW the decoupled weight decay still moves the leaf.
- **The run returns the last model, not the best.** `EarlyStopping` stops the loop but the backend returns `state.model` from the last step, which is up to `patience` evaluations past the best. flowjax's `fit_to_data` and Keras's `EarlyStopping(restore_best_weights=True)` return the best.

The Keras backend's Equinox bridge already partitions with `eqx.is_inexact_array` (`backends/keras/_equinox.py:53`), so the two backends disagree about what a trainable leaf is.

## 2. User stories

- **The flow builder.** Someone trains a normalizing flow whose continuous layer holds a fixed key for its trace estimator. They want it to train, save and reload with the same key, so that its log-density is the same after loading.
- **The structured-model builder.** Someone freezes a PCA rotation inside a flow with `paramax.NonTrainable`. They want it to stay orthogonal under any optimiser, AdamW included.
- **The notebook author.** Someone fits a model with early stopping on a validation split. They want the model at the lowest validation loss, as `fit_to_data` gives them today.

## 3. Background maths

AdamW updates a parameter θ with the gradient g, the moment estimates m̂ and v̂, the step size η and the weight decay λ:

    θ ← θ − η ( m̂ / (√v̂ + ε) + λ θ )

A leaf whose gradient is always zero has m̂ = v̂ = 0, so the first term is zero and the leaf still shrinks by the factor 1 − ηλ at every step. With Adam (λ = 0) it stays where it is. A frozen leaf is safe only when the optimiser never sees it.

Early stopping evaluates the validation loss L_val at the evaluation steps s₁, s₂, …. The best model is

    θ* = θ_{s*},   s* = argmin_k L_val(θ_{s_k})

and the loop stops at the first evaluation after `patience` evaluations without improvement, so the last model is θ_{s* + patience · eval_every}.

## 4. What was measured and what was read

On pipekit-train v0.3.4, with a two-dimensional standard normal as data, 20 steps and a batch of 128:

| Model | Optimiser | Result |
| --- | --- | --- |
| `gaussianization_flow` (flowjax `Transformed`) | Adam | trains (loss 5.03 to 3.19) |
| `SurVAEFlow` with an `AffineCoupling` | Adam | trains (loss 2.34 to 1.64); the task passes the step key to `log_prob` |
| `Transformed` with an `FFJORD` layer | Adam | fails at the first step: pytree-structure error at `bijection.trace_key` |
| the same, with the optimiser filter set to `eqx.is_inexact_array` | Adam | trains, then fails in `serialize_weights`: a PRNG-key array cannot become a NumPy array |
| `FixedRotation` (a `NonTrainable` matrix) with an `AffineCoupling` | Adam | the frozen matrix moves by 0.0 |
| the same | AdamW, λ = 0.1 | the frozen matrix moves by 0.016 |

Read: flowjax's `fit_to_data` partitions with `eqx.is_inexact_array` and `is_leaf=lambda x: isinstance(x, paramax.NonTrainable)`, so a frozen leaf never reaches the optimiser, and returns the best parameters by default (`return_best=True`).

## 5. What it builds on

- `eqx.partition`, `eqx.filter` and `eqx.combine`, which take a filter function or a pytree of booleans (a filter spec) as the rule.
- `eqx.tree_serialise_leaves` and `eqx.tree_deserialise_leaves`, whose `filter_spec` argument writes and reads one leaf at a time.
- `jax.random.key_data` and `jax.random.wrap_key_data`, which turn a typed key into its integer data and back, given the key's implementation (`jax.random.key_impl`).
- `_common.any_should_stop`, the duck-typed way every backend asks its callbacks whether to stop. D27 adds a twin that asks for the best model.

## 6. Decisions

- **D25:** the optimiser sees the trainable leaves only, by default the floating-point arrays; `EquinoxModelOp(module, trainable=...)` takes a filter spec for anything else, such as frozen paramax leaves.
- **D26:** a typed PRNG key in a model round-trips through checkpoints and weights as its key data.
- **D27:** `EarlyStopping(restore_best=True)` makes the Equinox backend return the model at the best evaluation.

## 7. API proposal

```python
# today: every array is a parameter
EquinoxModelOp(module)

# proposed (D25): the leaves the optimiser sees, as an Equinox filter spec;
# default eqx.is_inexact_array
EquinoxModelOp(module, trainable=eqx.is_inexact_array)
# a filter function on leaves, or a pytree of booleans that is a prefix of the module
EquinoxModelOp(module, trainable=jax.tree.map(
    eqx.is_inexact_array, module, is_leaf=lambda x: isinstance(x, paramax.NonTrainable)))

# proposed (D27): keep a reference to the model at each improvement, return it at the end
EarlyStopping(metric="loss", patience=30, restore_best=True)
```

`trainable` is whatever `eqx.partition` takes as its filter spec, so a frozen leaf is excluded by a pytree of booleans built once from the module, as above. Inside the backend (D25), `TrainState.create` and `train_step` use `eqx.partition(model, trainable)` for the optimiser and `eqx.combine` to put the updated leaves back. The gradient is taken through the same partition, so the gradient and parameter trees always match. Checkpoints keep `eqx.is_array`, because the optimiser state holds integer counters that a resume needs.

For D26, the checkpoint and both weight writers save a typed key as `jax.random.key_data(key)` and rebuild it on load with `jax.random.wrap_key_data(data, impl=jax.random.key_impl(skeleton_leaf))`. The weight signature records the key's implementation, so a blob saved with one implementation does not load into a skeleton built with another.

For D27, `EarlyStopping` stores `state.model` when the monitored metric improves. JAX arrays are immutable, so this keeps a reference, not a copy. After the loop, the Equinox backend asks `_common.best_model(callbacks)` and returns that model in place of the last one; the artifact's weights and hash are those of the returned model. The other backends raise `NotImplementedError` when a callback asks for `restore_best`, until each implements it.

## 8. Example API usage

### 8.1 A flow trained in a notebook

```python
from pipekit_train import ArrayDataset, EarlyStopping, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp
from gauss_flows_models.inference import negative_log_likelihood

class FlowNLL:
    def loss_fn(self, flow, batch, key):
        (x,), _ = batch
        loss = negative_log_likelihood(flow, x, key=key)
        return loss, {"loss": loss}

history = History()
trained, _ = TrainingLoop(
    EquinoxModelOp(flow),                      # FFJORD's trace_key is not a parameter (D25)
    ArrayDataset((x_train,), ()),
    val_dataset=ArrayDataset((x_val,), ()),
    task=FlowNLL(),
    optimizer_config={"name": "adam", "lr": 5e-3},
    max_steps=600 * steps_per_epoch,
    steps_per_epoch=steps_per_epoch,
    eval_every_n_steps=steps_per_epoch,
    batch_size=256,
    callbacks=(history, EarlyStopping("loss", patience=60, restore_best=True)),  # D27
).run()
```

`negative_log_likelihood` is the loss that gauss_flows owns ([gauss_flows#221](https://github.com/jejjohnson/gauss_flows/issues/221)); its name there is not settled by this page.

### 8.2 A frozen rotation under AdamW

```python
model = EquinoxModelOp(flow, trainable=jax.tree.map(
    eqx.is_inexact_array, flow, is_leaf=lambda x: isinstance(x, paramax.NonTrainable)))
# the NonTrainable matrix gets no optimiser state and no weight decay
```

pipekit does not import paramax: the filter comes from the user, as Equinox's own `filter_spec` arguments do.

## 9. Plan

1. **fix(train): the Equinox optimiser sees the trainable leaves only (D25).** `trainable` on `EquinoxModelOp`, and the partition in `TrainState.create` and `train_step`. The Keras bridge, `EquinoxLayer`, already partitions with `eqx.is_inexact_array`; a filter of its own is left for later, because `trainable` is already a Keras layer argument with another meaning. Test: a model with a key leaf and an integer leaf trains; a `stop_gradient`-frozen leaf does not move under AdamW when the filter excludes it.
2. **fix(train, jax): key leaves round-trip (D26).** Key data in `save_state`, `restore_state`, `EquinoxModelOp.serialize_weights` and pipekit-jax's `serialize_weights` and `with_weights`. Test: a model with a key leaf checkpoints, resumes and reloads its weights with the same key.
3. **feat(train): `EarlyStopping(restore_best=True)` (D27).** Test: with a validation loss that rises after its minimum, the returned model is the one at the minimum, and the artifact hash is that model's.
4. **Release** pipekit-train with all three; gauss_flows's docs group pins the tag.

Each is filed as its own issue once the page is agreed.

## 10. Resolved questions

1. **Where `trainable` lives.** On `EquinoxModelOp`, because it describes the model and keeps `TrainingLoop` free of backend arguments (owner, 2 Dec 2026). The alternative was an argument of `TrainingLoop`, beside `optimizer_config`.
2. **Keeping the best without stopping.** `EarlyStopping("loss", patience=max_evals, restore_best=True)` keeps the best model and never stops; no separate `KeepBest` callback (owner, 2 Dec 2026).

## 11. References

- Equinox filtering (`partition`, `filter`, `combine`, `is_inexact_array`): <https://docs.kidger.site/equinox/api/manipulation/>
- Equinox serialisation (`tree_serialise_leaves`, `filter_spec`): <https://docs.kidger.site/equinox/api/serialisation/>
- JAX typed keys (`key_data`, `wrap_key_data`, `key_impl`): <https://docs.jax.dev/en/latest/jep/9263-typed-keys.html>
- paramax `NonTrainable`: <https://github.com/danielward27/paramax>
- flowjax `fit_to_data`: <https://github.com/danielward27/flowjax/blob/main/flowjax/train/loops.py>
- Keras `EarlyStopping(restore_best_weights=...)`: <https://keras.io/api/callbacks/early_stopping/>
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019: <https://arxiv.org/abs/1711.05101>

import math
from collections.abc import Mapping
from typing import Any, Callable, Literal

import chex
import jax
import jax.numpy as jnp
import numpy as np
import optax

WorldModelOptimizerName = Literal["adamw", "nadamw", "muon", "ademamix", "adam", "sgd"]
WorldModelLRScheduleName = Literal["warmup_cosine", "cosine", "constant"]

_MIN_MUON_DIM = 4


def _partition_batch_stats(params: Any) -> Any:
    def _label(path: tuple[Any, ...], _leaf: Any) -> str:
        if (
            path
            and isinstance(path[0], jax.tree_util.DictKey)
            and path[0].key == "batch_stats"
        ):
            return "frozen"
        return "train"

    return jax.tree_util.tree_map_with_path(_label, params)


def _decay_weight_mask(params: Any) -> Any:
    return jax.tree.map(lambda leaf: leaf.ndim >= 2, params)


def _muon_leaf_dimension_numbers(
    leaf: Any,
) -> optax.contrib.MuonDimensionNumbers | None:
    if leaf.ndim == 2 and min(leaf.shape) >= _MIN_MUON_DIM:
        return optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    if (
        leaf.ndim == 4
        and math.prod(leaf.shape[:3]) >= _MIN_MUON_DIM
        and leaf.shape[3] >= _MIN_MUON_DIM
    ):
        return optax.contrib.MuonDimensionNumbers(
            reduction_axis=(0, 1, 2), output_axis=3
        )
    return None


def _muon_partition_labels(params: Any) -> Any:
    return jax.tree.map(
        lambda leaf: (
            "muon" if _muon_leaf_dimension_numbers(leaf) is not None else "adam"
        ),
        params,
    )


def _muon_dimension_numbers(params: Any) -> Any:
    return jax.tree.map(_muon_leaf_dimension_numbers, params)


def build_world_model_optimizer(
    *,
    optimizer_name: WorldModelOptimizerName = "adamw",
    learning_rate: float = 3e-3,
    total_steps: int,
    lr_schedule: WorldModelLRScheduleName = "warmup_cosine",
    weight_decay: float = 1e-5,
    warmup_ratio: float = 0.02,
    min_lr_ratio: float = 0.01,
    max_consecutive_nonfinite: int = 10,
) -> optax.GradientTransformation:
    """Build a world-model optimizer with ``batch_stats`` isolation and NaN guarding."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError("warmup_ratio must be in [0, 1)")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if max_consecutive_nonfinite <= 0:
        raise ValueError("max_consecutive_nonfinite must be positive")

    schedule: optax.ScalarOrSchedule
    if lr_schedule == "constant":
        schedule = learning_rate
    elif lr_schedule == "cosine":
        schedule = optax.cosine_decay_schedule(
            init_value=learning_rate,
            decay_steps=total_steps,
        )
    elif lr_schedule == "warmup_cosine":
        warmup_steps = int(total_steps * warmup_ratio)
        if warmup_steps <= 0 or total_steps <= 1:
            schedule = optax.cosine_decay_schedule(
                init_value=learning_rate,
                decay_steps=total_steps,
                alpha=min_lr_ratio,
            )
        else:
            warmup_steps = min(warmup_steps, total_steps - 1)
            schedule = optax.schedules.warmup_cosine_decay_schedule(
                init_value=learning_rate * 1e-3,
                peak_value=learning_rate,
                warmup_steps=warmup_steps,
                decay_steps=total_steps,
                end_value=learning_rate * min_lr_ratio,
            )
    else:
        raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r}")

    if optimizer_name == "adamw":
        trainable_tx: optax.GradientTransformation = optax.adamw(
            learning_rate=schedule,
            weight_decay=weight_decay,
            mask=_decay_weight_mask,
        )
    elif optimizer_name == "nadamw":
        trainable_tx = optax.nadamw(
            learning_rate=schedule,
            weight_decay=weight_decay,
            mask=_decay_weight_mask,
        )
    elif optimizer_name == "muon":
        # Partition Muon hidden kernels from small/1D heads so AdamW keeps a weight-decay mask
        # (optax.contrib.muon's built-in Adam branch applies adam_weight_decay unmasked).
        trainable_tx = optax.partition(
            {
                "muon": optax.contrib.muon(
                    learning_rate=schedule,
                    ns_coeffs="standard",
                    ns_steps=4,
                    preconditioning="aol",
                    weight_decay=weight_decay,
                    consistent_rms=0.2,
                    muon_weight_dimension_numbers=_muon_dimension_numbers,
                ),
                "adam": optax.nadamw(
                    learning_rate=schedule,
                    weight_decay=weight_decay,
                    mask=_decay_weight_mask,
                ),
            },
            _muon_partition_labels,
        )
    elif optimizer_name == "ademamix":
        trainable_tx = optax.contrib.ademamix(
            learning_rate=schedule,
            weight_decay=weight_decay,
            mask=_decay_weight_mask,
        )
    elif optimizer_name == "adam":
        trainable_tx = optax.adam(learning_rate=schedule)
    elif optimizer_name == "sgd":
        trainable_tx = optax.sgd(learning_rate=schedule)
    else:
        raise ValueError(f"Unsupported optimizer_name: {optimizer_name!r}")

    # Isolate BatchNorm running statistics from optimizer state and weight decay while keeping
    # the outer {'params', 'batch_stats'} PyTree contract expected by callers.
    partitioned = optax.partition(
        {"train": trainable_tx, "frozen": optax.set_to_zero()},
        _partition_batch_stats,
    )
    return optax.apply_if_finite(
        partitioned, max_consecutive_errors=max_consecutive_nonfinite
    )


def get_skipped_nonfinite_steps(opt_state: optax.OptState) -> jax.Array:
    """Return total updates skipped by ``optax.apply_if_finite`` (0 if unguarded)."""
    if isinstance(opt_state, optax.ApplyIfFiniteState):
        return jnp.asarray(opt_state.total_notfinite)
    return jnp.zeros((), dtype=jnp.int32)


def round_through_gradient(x):
    rounded = jnp.where(x > 0.5, 1.0, 0.0).astype(jnp.float32)
    return x + jax.lax.stop_gradient(rounded - x)


def apply_with_conditional_batch_stats(
    apply_fn,
    params,
    *apply_args,
    training: bool,
    n_devices: int = 1,
    collection: str = "batch_stats",
    axis_name: str = "devices",
    **apply_kwargs,
):
    if training and collection in params:
        outputs, updates = apply_fn(
            params, *apply_args, training=True, mutable=[collection], **apply_kwargs
        )
        if n_devices > 1:
            updates = jax.lax.pmean(updates, axis_name=axis_name)
        return outputs, updates
    return apply_fn(params, *apply_args, training=training, **apply_kwargs), {}


def _build_new_params_from_updates(params, updates, collection="batch_stats"):
    new_params = {"params": params["params"]}
    if collection in updates:
        new_params[collection] = updates[collection]
    return new_params


def accuracy_fn(preds: chex.Array, labels: chex.Array) -> chex.Array:
    axes = tuple(range(1, preds.ndim))
    return jnp.mean(jnp.sum(jnp.logical_xor(preds, labels), axis=axes) == 0)


def world_model_train_builder(
    minibatch_size: int,
    train_info_fn: Callable,
    optimizer: optax.GradientTransformation = optax.adam(1e-4),
    loss_ratio: float = 0.5,
    progress: Callable[[int, np.ndarray], None] | None = None,
    wm_onset_epoch: int = 100,
    wm_ramp_epochs: int = 1000,
):
    if minibatch_size <= 0:
        raise ValueError("minibatch_size must be positive")
    if wm_ramp_epochs <= 0:
        raise ValueError("wm_ramp_epochs must be positive")

    def loss_fn(params, data, next_data, action, loss_weight=0.5):
        (
            (
                _,
                _,
                decoded,
                next_logits,
                rounded_next_latents,
                next_decoded,
                next_logits_pred,
                rounded_next_latents_pred,
            ),
            variable_updates,
        ) = train_info_fn(params, data, next_data, action, training=True)
        new_params = _build_new_params_from_updates(params, variable_updates)
        data_scaled = (data / 255.0) * 2 - 1
        next_data_scaled = (next_data / 255.0) * 2 - 1
        ae_loss = jnp.mean(
            0.5 * optax.l2_loss(data_scaled, decoded)
            + 0.5 * optax.l2_loss(next_data_scaled, next_decoded)
        )
        wm_loss = jnp.mean(
            0.5
            * optax.sigmoid_binary_cross_entropy(
                next_logits, jax.lax.stop_gradient(rounded_next_latents_pred)
            )
            + 0.5
            * optax.sigmoid_binary_cross_entropy(
                next_logits_pred, jax.lax.stop_gradient(rounded_next_latents)
            )
        )
        total_loss = (1 - loss_weight) * ae_loss + loss_weight * wm_loss
        return total_loss, (
            new_params,
            ae_loss,
            wm_loss,
            accuracy_fn(rounded_next_latents, rounded_next_latents_pred),
        )

    @jax.jit
    def train_batches(
        params, opt_state, metric_sums, dataset, batch_indices, loss_weight
    ):
        states, next_states, actions = dataset

        def train_loop(carry, indices):
            params, opt_state, metric_sums = carry
            (metrics, grads) = jax.value_and_grad(loss_fn, has_aux=True)(
                params,
                states[indices],
                next_states[indices],
                actions[indices],
                loss_weight,
            )
            loss, (new_params, ae_loss, wm_loss, accuracy) = metrics
            updates, opt_state = optimizer.update(grads, opt_state, params=params)
            updated_params = optax.apply_updates(params, updates)
            if "batch_stats" in new_params:
                if not isinstance(updated_params, Mapping):
                    raise TypeError(
                        f"Expected parameter mapping from apply_updates, got {type(updated_params).__name__}"
                    )
                # Never let optimizer weight decay mutate BatchNorm running stats, and
                # preserve prior stats when a non-finite batch is skipped.
                stats_leaves = jax.tree.leaves(new_params["batch_stats"])
                stats_finite = (
                    jnp.all(
                        jnp.stack(
                            [jnp.all(jnp.isfinite(leaf)) for leaf in stats_leaves]
                        )
                    )
                    if stats_leaves
                    else jnp.array(True)
                )
                step_applied = (
                    jnp.asarray(opt_state.last_finite)
                    if isinstance(opt_state, optax.ApplyIfFiniteState)
                    else jnp.array(True)
                )
                keep_fresh = jnp.isfinite(loss) & stats_finite & step_applied
                next_batch_stats = jax.tree.map(
                    lambda fresh, prev: jnp.where(keep_fresh, fresh, prev),
                    new_params["batch_stats"],
                    params["batch_stats"],
                )
                updated_params = {
                    "params": updated_params["params"],
                    "batch_stats": next_batch_stats,
                }
            params = updated_params
            metrics = jnp.stack((loss, ae_loss, wm_loss, accuracy))
            return (params, opt_state, metric_sums + metrics), metrics

        (params, opt_state, metric_sums), metrics = jax.lax.scan(
            train_loop, (params, opt_state, metric_sums), batch_indices
        )
        return params, opt_state, metric_sums, metrics[-1]

    def train_fn(
        key: chex.PRNGKey,
        dataset: tuple[jax.Array, jax.Array, jax.Array],
        params: Any,
        opt_state: optax.OptState,
        epoch: int,
    ):
        data_size = dataset[2].shape[0]
        if data_size == 0:
            raise ValueError("training dataset must contain at least one action")
        batch_count = math.ceil(data_size / minibatch_size)
        key, subkey = jax.random.split(key)
        indices = jnp.concatenate(
            [
                jax.random.permutation(key, jnp.arange(data_size)),
                jax.random.randint(
                    subkey,
                    (batch_count * minibatch_size - data_size,),
                    0,
                    data_size,
                ),
            ]
        ).reshape(batch_count, minibatch_size)
        loss_weight = (
            jnp.clip((epoch - wm_onset_epoch) / wm_ramp_epochs, 0.0001, 1.0)
            * loss_ratio
        )

        metric_sums = jnp.zeros(4)
        batches_per_group = math.ceil(batch_count / 50)
        for start in range(0, batch_count, batches_per_group):
            completed = min(start + batches_per_group, batch_count)
            params, opt_state, metric_sums, metrics = train_batches(
                params,
                opt_state,
                metric_sums,
                dataset,
                indices[start:completed],
                loss_weight,
            )
            # Synchronize groups for progress without a host round trip per batch.
            jax.block_until_ready(metrics)
            if progress is not None:
                progress(completed, np.asarray(metrics))
        return params, opt_state, *(metric_sums / batch_count), loss_weight

    return train_fn


def world_model_eval_builder(train_info_fn: Callable, minibatch_size: int):
    if minibatch_size <= 0:
        raise ValueError("minibatch_size must be positive")

    @jax.jit
    def eval_step(params, counts, data, next_data, action, batch_valid):
        result = train_info_fn(params, data, next_data, action, training=False)
        axes = tuple(range(1, result[4].ndim))
        correct = jnp.sum(jnp.logical_xor(result[4], result[7]), axis=axes) == 0
        return counts + jnp.stack(
            (jnp.sum(jnp.where(batch_valid, correct, False)), jnp.sum(batch_valid))
        )

    def eval_fn(
        params: Any, trajectory: tuple[np.ndarray | jax.Array, np.ndarray | jax.Array]
    ):
        states_all, actions = trajectory
        data_size = actions.shape[0]
        if data_size == 0:
            raise ValueError("evaluation trajectory must contain at least one action")
        counts = jnp.zeros(2, dtype=jnp.int32)
        for start in range(0, data_size, minibatch_size):
            flat_indices = np.arange(start, start + minibatch_size)
            indices = np.minimum(flat_indices, data_size - 1)
            counts = eval_step(
                params,
                counts,
                jnp.asarray(states_all[indices]),
                jnp.asarray(states_all[indices + 1]),
                jnp.asarray(actions[indices]),
                jnp.asarray(flat_indices < data_size),
            )
            jax.block_until_ready(counts)
        return counts[0] / counts[1]

    return eval_fn

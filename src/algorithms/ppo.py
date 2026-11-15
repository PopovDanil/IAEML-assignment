"""Proximal Policy Optimization (PPO) with clipped surrogate objectives.

The environment glue (rollout collection) lives in `train.py`; this module
provides the configuration, GAE and the jitted policy-update step.
"""

from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from algorithms.networks import ActorCritic, gaussian_entropy, squashed_log_prob
from jax import random


@dataclass(frozen=True)
class PPOConfig:
    # PPO hyper-parameters
    gamma: float = 0.995  # long horizon: episodes last up to ~600 steps
    lam: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    num_epochs: int = 4
    num_minibatches: int = 4
    # rollout shape
    num_envs: int = 128
    num_steps: int = 64
    # network shape
    hidden_size: int = 128
    depth: int = 2


def make_optimizer(cfg: PPOConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.lr),
    )


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    values_next: jax.Array,
    bootstrap_masks: jax.Array,
    recursion_masks: jax.Array,
    gamma: float,
    lam: float,
) -> tuple[jax.Array, jax.Array]:
    """Generalized Advantage Estimation with separate bootstrap/recursion masks.

    Args:
        rewards: (T, N) rewards r_t.
        values: (T, N) V(s_t).
        values_next: (T, N) V(s_{t+1}) evaluated on the *raw* next observation
            (i.e. before any auto-reset).
        bootstrap_masks: (T, N) 1 when the bootstrap value is valid (the next
            state is non-terminal), 0 for goal/collision states. Timeouts keep
            mask 1 here: the state at the time limit is still a valid state.
        recursion_masks: (T, N) 1 when the GAE recursion may continue into the
            next stored transition, 0 whenever the episode ended for *any*
            reason (goal, collision, or timeout). This is what stops the
            advantage at a timeout from leaking into the auto-reset episode.

    Returns:
        advantages, returns, both of shape (T, N).
    """

    def body(adv_next, xs):
        r, v, v_next, bootstrap, cont = xs
        delta = r + gamma * v_next * bootstrap - v
        adv = delta + gamma * lam * cont * adv_next
        return adv, adv

    _, advantages = jax.lax.scan(
        body,
        jnp.zeros_like(rewards[0]),
        (rewards, values, values_next, bootstrap_masks, recursion_masks),
        reverse=True,
    )
    returns = advantages + values
    return advantages, returns


def make_update(cfg: PPOConfig, optimizer: optax.GradientTransformation):
    """Build the jitted PPO update step.

    The returned function takes (model, opt_state, traj, rng) where `traj` is a
    dict of arrays with leading axes (T=cfg.num_steps, N=cfg.num_envs):
        obs, next_obs, z, logp_old, reward, value, bootstrap_mask,
        recursion_mask
    """

    def update(
        model: ActorCritic,
        opt_state: Any,
        traj: dict[str, jax.Array],
        rng: jax.Array,
    ) -> tuple[ActorCritic, Any, jax.Array, dict[str, jax.Array]]:
        # --- advantages -------------------------------------------------
        values_next = model.value(traj["next_obs"])
        advantages, returns = compute_gae(
            traj["reward"],
            traj["value"],
            values_next,
            traj["bootstrap_mask"],
            traj["recursion_mask"],
            cfg.gamma,
            cfg.lam,
        )
        adv_mean = jnp.mean(advantages)
        adv_std = jnp.std(advantages) + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        # --- flatten batch (T * N, ...) ---------------------------------
        batch_size = cfg.num_steps * cfg.num_envs
        mb_size = batch_size // cfg.num_minibatches
        flat = {
            "obs": traj["obs"].reshape(batch_size, -1),
            "z": traj["z"].reshape(batch_size, -1),
            "logp_old": traj["logp_old"].reshape(batch_size),
            "value": traj["value"].reshape(batch_size),
            "adv": advantages.reshape(batch_size),
            "ret": returns.reshape(batch_size),
        }

        def loss_fn(model: ActorCritic, batch: dict[str, jax.Array]):
            mean = model.mean(batch["obs"])
            log_std = model.log_std_bounded()
            logp = squashed_log_prob(jnp.tanh(batch["z"]), batch["z"], mean, log_std)

            ratio = jnp.exp(logp - batch["logp_old"])
            pg_unclipped = ratio * batch["adv"]
            pg_clipped = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * batch["adv"]
            pg_loss = -jnp.mean(jnp.minimum(pg_unclipped, pg_clipped))

            value = model.value(batch["obs"])
            value_clipped = batch["value"] + jnp.clip(
                value - batch["value"], -cfg.value_clip_eps, cfg.value_clip_eps
            )
            vf_loss = 0.5 * jnp.mean(
                jnp.maximum(
                    (value - batch["ret"]) ** 2, (value_clipped - batch["ret"]) ** 2
                )
            )

            entropy = gaussian_entropy(log_std)
            total = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy

            approx_kl = jnp.mean((ratio - 1.0) - (logp - batch["logp_old"]))
            clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > cfg.clip_eps)
            metrics = {
                "pg_loss": pg_loss,
                "vf_loss": vf_loss,
                "entropy": entropy,
                "approx_kl": approx_kl,
                "clip_frac": clip_frac,
            }
            return total, metrics

        def apply_grads(model, grads, opt_state):
            updates, opt_state = optimizer.update(
                eqx.filter(grads, eqx.is_inexact_array),
                opt_state,
                eqx.filter(model, eqx.is_inexact_array),
            )
            model = eqx.apply_updates(model, updates)
            return model, opt_state

        def epoch_body(carry, _):
            model_dyn, opt_state, rng, metrics_acc = carry
            rng, perm_key = random.split(rng)
            perm = random.permutation(perm_key, batch_size).reshape(
                cfg.num_minibatches, mb_size
            )

            def mb_body(carry, mb_idx):
                model_dyn, opt_state, metrics_acc = carry
                model = eqx.combine(model_dyn, model_static)
                batch = jax.tree.map(lambda x: x[perm[mb_idx]], flat)
                (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
                    model, batch
                )
                model, opt_state = apply_grads(model, grads, opt_state)
                metrics_acc = jax.tree.map(lambda a, b: a + b, metrics_acc, metrics)
                model_dyn, _ = eqx.partition(model, eqx.is_array)
                return (model_dyn, opt_state, metrics_acc), loss

            (model_dyn, opt_state, metrics_acc), losses = jax.lax.scan(
                mb_body,
                (model_dyn, opt_state, metrics_acc),
                xs=jnp.arange(cfg.num_minibatches),
            )
            return (model_dyn, opt_state, rng, metrics_acc), losses

        # Non-array leaves (activation functions) cannot be carried through
        # `lax.scan`, so only the array part travels with the optimizer state.
        model_dyn, model_static = eqx.partition(model, eqx.is_array)
        init_metrics = {
            "pg_loss": jnp.float32(0.0),
            "vf_loss": jnp.float32(0.0),
            "entropy": jnp.float32(0.0),
            "approx_kl": jnp.float32(0.0),
            "clip_frac": jnp.float32(0.0),
        }
        (model_dyn, opt_state, rng, metrics), _ = jax.lax.scan(
            epoch_body,
            (model_dyn, opt_state, rng, init_metrics),
            xs=None,
            length=cfg.num_epochs,
        )
        model = eqx.combine(model_dyn, model_static)
        n_steps = cfg.num_epochs * cfg.num_minibatches
        metrics = jax.tree.map(lambda x: x / n_steps, metrics)
        metrics["adv_mean"] = adv_mean
        metrics["adv_std"] = adv_std
        return model, opt_state, rng, metrics

    return eqx.filter_jit(update)

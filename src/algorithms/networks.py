"""Actor-critic networks for continuous control (implemented with equinox)."""


import chex
import equinox
import jax
import jax.numpy as jnp
from jax import random

# Bounds for the policy standard deviation (pre-tanh Gaussian).
# The floor keeps enough exploration alive to discover rare events such as
# reaching the goal; without it the std collapses and training stalls.
LOG_STD_MIN = -1.2
LOG_STD_MAX = 0.0


class ActorCritic(equinox.Module):
    """Gaussian policy (tanh-squashed) + state-value function.

    The policy emits the mean of a diagonal Gaussian; actions are squashed
    with `tanh` into (-1, 1) and the log-probability includes the usual
    change-of-variables correction.
    """

    actor: equinox.nn.MLP
    critic: equinox.nn.MLP
    log_std: chex.Array

    def __init__(
        self,
        key: chex.PRNGKey,
        obs_size: int,
        action_size: int,
        hidden_size: int = 128,
        depth: int = 2,
    ):
        actor_key, critic_key = random.split(key)
        self.actor = equinox.nn.MLP(
            obs_size,
            action_size,
            width_size=hidden_size,
            depth=depth,
            activation=jax.nn.tanh,
            final_activation=equinox.nn.Identity(),
            key=actor_key,
        )
        self.critic = equinox.nn.MLP(
            obs_size,
            1,
            width_size=hidden_size,
            depth=depth,
            activation=jax.nn.tanh,
            final_activation=equinox.nn.Identity(),
            key=critic_key,
        )
        self.log_std = jnp.full((action_size,), -0.5, dtype=jnp.float32)

    def mean(self, obs: chex.Array) -> chex.Array:
        """Policy mean for observations of shape (..., obs_size)."""
        leading = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        out = jax.vmap(self.actor)(flat)
        return out.reshape(leading + (out.shape[-1],))

    def value(self, obs: chex.Array) -> chex.Array:
        """State value for observations of shape (..., obs_size)."""
        leading = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])
        out = jax.vmap(lambda o: self.critic(o)[0])(flat)
        return out.reshape(leading)

    def log_std_bounded(self) -> chex.Array:
        return jnp.clip(self.log_std, LOG_STD_MIN, LOG_STD_MAX)


def gaussian_log_prob(z: chex.Array, mean: chex.Array, log_std: chex.Array) -> chex.Array:
    """Log density of a diagonal Gaussian, summed over the action dimension."""
    var = jnp.exp(2.0 * log_std)
    log_p = -0.5 * (((z - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return jnp.sum(log_p, axis=-1)


def squashed_log_prob(
    action: chex.Array, z: chex.Array, mean: chex.Array, log_std: chex.Array
) -> chex.Array:
    """Log density of the tanh-squashed Gaussian policy (`action = tanh(z)`)."""
    log_p = gaussian_log_prob(z, mean, log_std)
    # Jacobian of tanh; clip so that |action| == 1 does not produce -inf.
    log_det = jnp.sum(jnp.log(1.0 - action**2 + 1e-6), axis=-1)
    return log_p - log_det


def gaussian_entropy(log_std: chex.Array) -> chex.Array:
    """Differential entropy of the pre-tanh Gaussian, summed over actions."""
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e))


def select_action(
    model: ActorCritic, obs: chex.Array, key: chex.PRNGKey
) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
    """Sample a tanh-squashed action.

    Returns (action, pre_tanh_z, log_prob, value).
    """
    mean = model.mean(obs)
    log_std = model.log_std_bounded()
    value = model.value(obs)
    z = mean + jnp.exp(log_std) * random.normal(key, mean.shape)
    action = jnp.tanh(z)
    log_prob = squashed_log_prob(action, z, mean, log_std)
    return action, z, log_prob, value


def greedy_action(model: ActorCritic, obs: chex.Array) -> chex.Array:
    """Deterministic action used for evaluation."""
    return jnp.tanh(model.mean(obs))

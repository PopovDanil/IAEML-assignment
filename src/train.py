"""Train a PPO agent to drive the robotaxi to its goal.

Everything is seeded from `--seed` (default 42) for reproducibility; the final
policy is serialised with equinox into `<out>/model.eqx` together with
`config.json` describing the run.

The released checkpoint (`checkpoints/robotaxi_ppo`) was produced by a two
stage run with seed 42 (goal discovery needs an exploratory warm-up before the
main phase converges); `--log-every` only affects logging and best-model
checkpointing, not the weights:

    python src/train.py --seed 42 --updates 400 --log-every 50 --out /tmp/iaeml_scaled_pilot
    python src/train.py --seed 42 --updates 2000 --log-every 100 \
        --resume /tmp/iaeml_scaled_pilot/model.eqx --out checkpoints/robotaxi_ppo

Usage:
    python src/train.py --seed 42 --updates 2000
"""

import argparse
import json

# Deterministic GPU kernels so that runs with the same seed are reproducible.
# Must be set before jax/XLA initialise, hence before importing jax.
import os
import random as pyrandom
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from algorithms.networks import ActorCritic, select_action
from algorithms.ppo import PPOConfig, make_optimizer, make_update
from env.robotaxi import RobotaxiEnv
from jax import random

SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--updates", type=int, default=2000, help="number of PPO updates")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-steps", type=int, default=64, help="rollout length per update")
    p.add_argument("--epochs", type=int, default=4, help="optimization epochs per rollout")
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    # environment
    p.add_argument("--map-id", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=900)
    p.add_argument("--path-length", type=int, default=100)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--num-rays", type=int, default=32)
    p.add_argument("--perception-radius", type=float, default=8.0)
    # bookkeeping
    p.add_argument("--out", type=str, default="checkpoints/robotaxi_ppo")
    p.add_argument("--resume", type=str, default=None,
                   help="path to a model.eqx to continue training from")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=500)
    return p.parse_args()


def randomize_init_state(key, state):
    """Randomise the initial speed, steering and heading of one episode."""
    k_v, k_s, k_h = random.split(key, 3)
    velocity = random.uniform(k_v, (), minval=0.0, maxval=3.0)
    steering = random.uniform(k_s, (), minval=-0.4, maxval=0.4)
    angle = random.uniform(k_h, (), minval=-0.35, maxval=0.35)
    c, s = jnp.cos(angle), jnp.sin(angle)
    d = state.agent_forward_dir
    new_dir = jnp.stack([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    state = eqx.tree_at(lambda st: st.agent_velocity, state, velocity)
    state = eqx.tree_at(lambda st: st.steering_angle, state, steering)
    state = eqx.tree_at(lambda st: st.agent_forward_dir, state, new_dir)
    return state


def make_env_fns(env_params, init_state, cfg: PPOConfig):
    """Vectorised reset / step functions plus the jitted rollout collector."""

    def reset_one(key):
        state = randomize_init_state(key, init_state)
        obs, state = RobotaxiEnv.reset(key, env_params, state)
        return obs.policy_vector(env_params), state

    def step_one(key, state, action):
        obs, state, reward, done, info = RobotaxiEnv.step(key, state, action, env_params)
        flags = {
            "goal_reached": info["goal_reached"],
            "collision": info["collision"],
            "terminated": info["terminated"],
            "truncated": info["truncated"],
        }
        return obs.policy_vector(env_params), state, reward, done, flags

    reset_batch = jax.jit(jax.vmap(reset_one))
    step_batch = jax.jit(jax.vmap(step_one))

    def tree_where(cond, a, b):
        def f(x, y):
            return jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)

        return jax.tree.map(f, a, b)

    def collect(model, carry, rng):
        """Roll out `cfg.num_steps` transitions from every parallel env."""

        def body(carry, _):
            states, obs, ep_ret, rng = carry
            rng, k_policy, k_env, k_reset = random.split(rng, 4)
            action, z, logp, value = select_action(model, obs, k_policy)
            env_keys = random.split(k_env, cfg.num_envs)
            next_obs, next_states, reward, env_done, env_info = step_batch(
                env_keys, states, action
            )
            goal = env_info["goal_reached"]
            coll = env_info["collision"]
            terminal = env_info["terminated"]

            ep_ret = ep_ret + reward
            timeout = env_info["truncated"]
            metrics = {
                "ep_ret": jnp.where(env_done, ep_ret, jnp.float32(0.0)),
                "ep_len": jnp.where(env_done, next_states.time, jnp.int32(0)),
                "success": goal.astype(jnp.float32),
                "collision": coll.astype(jnp.float32),
                "timeout": timeout.astype(jnp.float32),
                "done": env_done.astype(jnp.float32),
            }

            # Auto-reset finished episodes (the stored `next_obs` above keeps the
            # raw terminal observation so that GAE can bootstrap correctly).
            reset_keys = random.split(k_reset, cfg.num_envs)
            reset_obs, reset_states = reset_batch(reset_keys)
            new_states = tree_where(env_done, reset_states, next_states)
            new_obs = tree_where(env_done, reset_obs, next_obs)
            new_ep_ret = jnp.where(env_done, jnp.float32(0.0), ep_ret)

            traj = {
                "obs": obs,
                "next_obs": next_obs,
                "z": z,
                "logp_old": logp,
                "reward": reward,
                "value": value,
                # Bootstrap through timeouts (the state is still valid), but
                # never through goal/collision states.
                "bootstrap_mask": jnp.logical_not(terminal).astype(jnp.float32),
                # Stop the GAE recursion at *every* episode boundary,
                # including timeouts; the next transition already belongs to
                # the auto-reset episode.
                "recursion_mask": jnp.logical_not(env_done).astype(jnp.float32),
            }
            return (new_states, new_obs, new_ep_ret, rng), (traj, metrics)

        carry, (traj, metrics) = jax.lax.scan(
            body, carry, xs=None, length=cfg.num_steps
        )
        return carry, traj, metrics

    return reset_batch, step_batch, eqx.filter_jit(collect)


def main():
    args = parse_args()

    # --- reproducibility -------------------------------------------------
    pyrandom.seed(args.seed)
    np.random.seed(args.seed)
    root_key = random.PRNGKey(args.seed)

    # --- environment -----------------------------------------------------
    env_params, init_state = RobotaxiEnv.init_params(
        key=root_key,
        map_id=args.map_id,
        max_steps=args.max_steps,
        path_length=args.path_length,
        discretization_scale=1,
        fps=args.fps,
        perception_radius=args.perception_radius,
        num_ray_sensors=args.num_rays,
    )
    probe = RobotaxiEnv.get_observation(init_state, env_params)
    obs_size = int(probe.policy_vector(env_params).shape[0])
    action_size = 2

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        num_epochs=args.epochs,
        num_minibatches=args.minibatches,
        gamma=args.gamma,
        lam=args.lam,
        lr=args.lr,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        hidden_size=args.hidden_size,
        depth=args.depth,
    )

    # --- policy ----------------------------------------------------------
    k_model, k_rollout, k_update = random.split(root_key, 3)
    model = ActorCritic(
        k_model, obs_size, action_size, hidden_size=cfg.hidden_size, depth=cfg.depth
    )
    if args.resume is not None:
        with open(args.resume, "rb") as f:
            model = eqx.tree_deserialise_leaves(f, model)
        print(f"resumed weights from {args.resume}")
    optimizer = make_optimizer(cfg)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    update_fn = make_update(cfg, optimizer)

    reset_batch, step_batch, collect = make_env_fns(env_params, init_state, cfg)

    # initial states of the parallel environments
    k_init, rng = random.split(k_rollout)
    init_keys = random.split(k_init, cfg.num_envs)
    init_obs, init_states = reset_batch(init_keys)
    carry = (init_states, init_obs, jnp.zeros((cfg.num_envs,), jnp.float32), rng)

    steps_per_update = cfg.num_envs * cfg.num_steps
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"obs_size={obs_size} | envs={cfg.num_envs} x steps={cfg.num_steps} "
        f"| updates={args.updates} | seed={args.seed}"
    )

    history = []
    best_success = -1.0
    t_start = time.time()
    t_last_log = t_start
    window = {"steps": 0, "done": 0, "success": 0, "collision": 0, "timeout": 0,
              "ret_sum": 0.0, "len_sum": 0.0}
    window_updates = 0

    for update_i in range(1, args.updates + 1):
        k_rollout, rk = random.split(k_rollout)
        carry, traj, batch_metrics = collect(model, carry, rk)
        k_update, uk = random.split(k_update)
        model, opt_state, k_update, u_metrics = update_fn(model, opt_state, traj, uk)

        bm = jax.device_get(batch_metrics)
        done = np.asarray(bm["done"]) > 0
        n_ep = int(done.sum())
        window["steps"] += steps_per_update
        window["done"] += n_ep
        window["success"] += int(np.asarray(bm["success"]).sum())
        window["collision"] += int(np.asarray(bm["collision"]).sum())
        window["timeout"] += int(np.asarray(bm["timeout"]).sum())
        window["ret_sum"] += float(np.asarray(bm["ep_ret"])[done].sum())
        window["len_sum"] += float(np.asarray(bm["ep_len"])[done].sum())
        window_updates += 1

        if update_i % args.log_every == 0 or update_i == args.updates:
            um = jax.device_get(u_metrics)
            n_ep = window["done"]
            success_rate = window["success"] / max(n_ep, 1)
            mean_ret = window["ret_sum"] / max(n_ep, 1)
            mean_len = window["len_sum"] / max(n_ep, 1)
            total_steps = update_i * steps_per_update
            t_now = time.time()
            window_fps = window["steps"] / max(t_now - t_last_log, 1e-9)
            overall_fps = total_steps / max(t_now - t_start, 1e-9)

            record = {
                "update": update_i,
                "total_steps": int(total_steps),
                "episodes": n_ep,
                "mean_return": mean_ret,
                "mean_length": mean_len,
                "success_rate": success_rate,
                "collision_rate": window["collision"] / max(n_ep, 1),
                "timeout_rate": window["timeout"] / max(n_ep, 1),
                "pg_loss": float(um["pg_loss"]),
                "vf_loss": float(um["vf_loss"]),
                "entropy": float(um["entropy"]),
                "approx_kl": float(um["approx_kl"]),
                "clip_frac": float(um["clip_frac"]),
                "fps": window_fps,
            }
            history.append(record)
            print(
                f"upd {update_i:5d}/{args.updates} | steps {total_steps/1e6:6.2f}M"
                f" | fps {window_fps:7.0f} | ep {n_ep:4d} | ret {mean_ret:8.2f}"
                f" | len {mean_len:6.1f}"
                f" | succ {success_rate:5.2f}"
                f" coll {record['collision_rate']:5.2f}"
                f" t/o {record['timeout_rate']:5.2f}"
                f" | pg {record['pg_loss']:7.3f} vf {record['vf_loss']:8.2f}"
                f" ent {record['entropy']:6.3f} kl {record['approx_kl']:6.4f}"
            )

            if n_ep > 0 and success_rate > best_success:
                best_success = success_rate
                eqx.tree_serialise_leaves(out_dir / "best_model.eqx", model)

            window = {"steps": 0, "done": 0, "success": 0, "collision": 0,
                      "timeout": 0, "ret_sum": 0.0, "len_sum": 0.0}
            window_updates = 0
            t_last_log = t_now

        if args.save_every > 0 and update_i % args.save_every == 0:
            eqx.tree_serialise_leaves(out_dir / "model.eqx", model)

    # --- save ------------------------------------------------------------
    eqx.tree_serialise_leaves(out_dir / "model.eqx", model)

    config = {
        "seed": args.seed,
        "algorithm": "PPO",
        "obs_size": obs_size,
        "action_size": action_size,
        "updates": args.updates,
        "resume": args.resume,
        **{k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "env": {
            "map_id": args.map_id,
            "max_steps": args.max_steps,
            "path_length": args.path_length,
            "fps": args.fps,
            "num_ray_sensors": args.num_rays,
            "perception_radius": args.perception_radius,
            "map_scale": env_params.map_scale,
            "object_radius": env_params.object_radius,
            "collision_distance": env_params.collision_distance,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    total_steps = args.updates * steps_per_update
    elapsed = time.time() - t_start
    print(
        f"done: {total_steps / 1e6:.2f}M env steps in {elapsed:.1f}s "
        f"({total_steps / elapsed:.0f} steps/s)"
    )
    print(f"model saved to {out_dir / 'model.eqx'}")
    print(f"best model saved to {out_dir / 'best_model.eqx'} (success={best_success:.2f})")


if __name__ == "__main__":
    main()

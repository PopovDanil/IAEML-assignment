# IAEML — Assignment 2: ML

**Student:** Popov Danil
**E-mail:** da.popov@innopolis.university
**Date:** 03.10.2026

**Files belonging to this deliverable**

| what | where |
| --- | --- |
| PPO update (GAE, clipped objective) | `src/algorithms/ppo.py` |
| actor-critic networks | `src/algorithms/networks.py` |
| training loop / rollout collector | `src/train.py` |
| evaluation | `src/eval.py` |
| **checkpoint** | `checkpoints/robotaxi_ppo/` (`model.eqx`, `best_model.eqx`, `config.json`, `history.json`, `eval_results.json`) |
| result video | `results/assignment_2_ppo.mp4` |
| training curve | `results/learning_curve.png` |
| curve plot script | `src/plot_history.py` |

---

## 1. Experimental setup and the RL model

### Problem formulation

Single-agent MDP, continuous actions:

* **State / observation** — the 71-dimensional `policy_vector()` from Assignment 1
  (path terms + 32 ray hits + speed + steering + relative goal, all in the agent frame
  and normalised).
* **Action** — `a ∈ [−1,1]²`, `[acceleration_cmd, steering_angle_cmd]`, produced by the environment
  dynamics from `src/env/robotaxi.py`.
* **Episode** — ends on goal, collision, or `max_steps = 900`.
* **Reward** — the function described in Assignment 1; successful evaluation episodes
  currently return about 259 on average.
* **Discount** — `γ = 0.995`, chosen because an episode can be up to 900 steps long;
  with `γ = 0.99` the effective horizon would be ~100 steps and the value function would
  barely see the goal bonus.

### Algorithm: PPO

Clipped surrogate policy gradient (Schulman et al., 2017), implemented from scratch in
JAX + equinox (`src/algorithms/ppo.py`):

```
ratio  = exp(log π_θ(a|s) − log π_old(a|s))
L_policy = −E[ min(ratio·Â, clip(ratio, 1−ε, 1+ε)·Â) ]   ε = 0.2
L_v    = 0.5·E[ max((V−R)², (V_clip−R)²) ]               value clipping, ε_v = 0.2
L      = L_policy + 0.5·L_v − 0.005·H[π_θ]
```

* **Advantages** — GAE(λ = 0.95), computed with a reverse `lax.scan` over the 64-step
  rollout. Two separate masks are used. The **bootstrap** mask is zero only for true
  terminals (goal / collision), so a timeout still bootstraps from the value of the
  state at the time limit. The **recursion** mask is zero for *every* episode boundary,
  including timeouts, so the advantage cannot leak into the auto-reset episode.
* **Exploration** — a diagonal Gaussian in pre-tanh space, squashed with `tanh` into
  `(−1,1)`; the log-probability includes the change-of-variables correction. The policy
  standard deviation is a learned parameter clipped to `log σ ∈ [−1.2, 0]`: the floor
  keeps enough exploration alive to still discover the goal early in training, the
  ceiling stops the initial policy from being pure noise.
* **Optimiser** — Adam (`lr = 3e-4`) with global-norm gradient clipping at 0.5,
  4 epochs × 4 minibatches over each rollout.

### Network

`ActorCritic` (`src/algorithms/networks.py`), about 52 k trainable parameters total
(about 26 k in each head, plus the two policy log-standard-deviation parameters):

```
actor:  MLP(71 → 128 → 128 → 2), tanh activations, identity output
critic: MLP(71 → 128 → 128 → 1), tanh activations, identity output
```

Two hidden layers of 128 with `tanh` (not ReLU) — the observations are all normalised to
roughly `[-1,1]` and `tanh` keeps the Lipschitz behaviour smooth, which helped the value
fit more than ReLU did in my earlier runs.

### Rollout shape and initial-state distribution

| | |
| --- | --- |
| parallel environments | 128 |
| steps per env per update | 64 |
| steps per update | 8 192 |
| updates (warm-up + main) | 400 + 2 000 |
| total environment steps | 19.66 M |
| wall-clock (RTX 4060, jax 0.11.2) | 317.3 s ≈ 62 k steps/s after compilation |
| seed | 42 (python, numpy and jax all seeded; `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) |

At reset the initial state is randomised (`randomize_init_state`): speed `U(0,3)`,
steering `U(−0.4,0.4)`, heading perturbed by `U(−0.35,0.35)` rad. Without it the policy
only ever sees one initial condition and the evaluation numbers are meaningless.

**Two-stage run.** The released checkpoint is the result of

```bash
python src/train.py --seed 42 --updates 400 --log-every 50 --out /tmp/iaeml_scaled_pilot
python src/train.py --seed 42 --updates 2000 --log-every 100 \
    --resume /tmp/iaeml_scaled_pilot/model.eqx --out checkpoints/robotaxi_ppo
```

The short first phase is a warm-up: until the car has discovered the goal at least a few
times, the advantage estimates around the goal bonus are mostly noise. It reached 99 %
success in its final window and supplied stable weights for the main phase; the resume
path is recorded in `config.json`.

### Results

| measurement | value |
| --- | --- |
| success rate over the last training window | **0.97** (update 2000) |
| best training window | **0.99** (update 100 → `best_model.eqx`) |
| collision rate at the end | 0.03 |
| mean return at the end | 249.2 |
| eval, standard initial state (`eval.py`) | success, return 261.5, length 552 |
| eval, 50 randomised episodes | **success 1.00, collision 0.00, timeout 0.00**, return 258.5, length 530 |

![training curve](../results/learning_curve.png)

Across the main phase the stochastic policy remains in the 0.95–0.99 success range.
Each point contains roughly 1,300–1,600 completed episodes, so the curve also exposes the
effect of continuing exploration: sampled actions still collide occasionally, whereas
the greedy evaluation policy completed all 50 episodes.

`results/assignment_2_ppo.mp4` — one full greedy episode (`greedy_action`, no sampling)
from seed 7. The car accelerates, slows before the corner, passes between the static and
the moving obstacles and stops on the goal in **552 steps** with no collision.

**Scope.** All results are on map 1. Training randomises speed, steering and heading, but
not the start position or the moving-obstacle phase. These numbers are therefore a
measure of learning on this map and this initial-condition distribution, not a claim of
generalisation to unseen maps or unseen traffic phases.

---

## 2. How I optimised the computations

The whole point of doing this in JAX is that the expensive parts never come back to
Python. Concretely:

1. **The simulation path is compiled.** `RobotaxiEnv.step`, `reset`, `_apply_dynamics`
   and the planner are jitted with `env_params` static; `get_observation` is traced as
   part of those calls, and the rollout collector is `eqx.filter_jit`-ed. Nothing in the inner loop is
   recompiled: shapes are fixed by design (`path_array` is a fixed 100×2 buffer, every
   map has the same shape), which is the "forced recompilation on every task" problem
   mentioned in the original readme, avoided.
2. **128 environments in one kernel.** `reset_batch` / `step_batch` are
   `jit(vmap(...))` over the env axis, so a single call advances 128 cars. No Python
   loop over environments, and no `for` over the 64 rollout steps either — the rollout is
   a `jax.lax.scan`, so the loop lives inside the compiled graph.
3. **Auto-reset on device.** Finished episodes are replaced by fresh states inside the
   jitted collector with `jnp.where` over the state tree, instead of being detected and
   reset from the host. The raw terminal observation is still what gets stored in the
   trajectory, so GAE bootstraps correctly through the reset boundary.
4. **The PPO update is one compiled function.** GAE, advantage normalisation, the 4
   epochs × 4 minibatches, gradient computation and the optimizer step are nested
   `lax.scan`s. There is no host-side minibatch loop, and metrics are accumulated on
   device. Compact episode metrics are transferred once per update for accumulation,
   while optimizer metrics are transferred only at logging intervals.
5. **Static/dynamic partitioning.** equinox leaves the non-array parts of the module
   (activations) out of the scan carry — they cannot travel through `lax.scan` — via
   `eqx.partition` / `eqx.combine`, which avoids a recompile per update and keeps
   `optimizer.update` operating on filtered arrays only.
6. **Host/device separation.** The training loop keeps only running sums for logging;
   every per-step array stays on the GPU.
7. **Reproducible kernels.** `XLA_FLAGS=--xla_gpu_deterministic_ops=true` is set before
   `jax` is imported, so two runs with seed 42 produce the same numbers — this made the
   reward debugging in §3 possible in the first place (an unreliable environment cannot
   be A/B-tested).
8. **Route refresh at 6 Hz, not every frame.** The collision-aware planner runs every
   `fps / 6` steps (10 steps at 60 fps). It plans through the scaled static topology;
   moving traffic stays in the ray observation, so an instantaneous traffic position
   cannot disconnect the global route.

**Measured effect.** The first working version, with a Python loop around `step()` and
one environment at a time, ran in the low thousands of steps/s. The version above does
about **63 000 steps/s** after compilation. The 19.66 M-step two-stage run took 317.3 s,
so the complete retraining fits in about 5.5 minutes on the RTX 4060.

---

## 3. Difficulties encountered and how I resolved them (reflection)

**1. The reward, not the algorithm, was the actual blocker.**
My first complete pipeline - PPO, hyperparameters above, jitted rollou, trained for 4 000 updates (everything was almost perfect) - finished at **0 % success** - every episode a timeout. However, instead of blaming PPO, i dumped the episode traces and looked at what the policy was actually doing: zero speed in 86 % of the steps, distance to goal frozen, but positive return. The agent had found the parking spot that the Euclidean progress term rewards.

I rewrote the reward as dense progress along the DP route, re-ran the identical 400-update warm-up, and got 93 %. The lesson I took from this is that a dense reward which does not correspond to the task is a stronger constraint on the final performance than any hyperparameter.

**2. Value targets were unstable at the beginning.**
The goal bonus of 150 was much larger than the per-step rewards, and the critic could not learn from it until the agent started reaching the goal. I addressed this with two-stage training and value clipping (value_clip_eps = 0.2) to prevent large critic updates when successful episodes first appeared. I also used an entropy coefficient of 0.005 and a minimum log(sigma) of −1.2 to maintain exploration while reaching the goal was still rare.

**3. Timeouts versus true terminals.**
I spent a while with a subtly wrong GAE (this issue was almost impossible to find). The bootstrap mask and the GAE recursion mask are not the same thing: at a 900-step timeout the next state is still a valid state, so the value must bootstrap (bootstrap mask 1), but the next *stored transition* belongs to the auto-reset episode, so the recursion must stop (recursion mask 0).

The rollout collector now stores both `bootstrap_mask = ~(goal | collision)` and `recursion_mask = ~done`. Using one mask for both leaks the next episode's advantage into the timeout step.

**4. Nondeterminism while debugging.**
The first A/B comparison of two reward functions gave conflicting results because the seeds were not all set (numpy was, jax was not) and XLA was free to pick non-deterministic GPU reductions. Interestingly, this was the first time I noticed the seeding issue, even though there were plenty of instances where it played a critically important role, but everything was wroking and i simply skipped them.

Seeding `pyrandom`, `np.random` and `random.PRNGKey(seed)` together and enabling deterministic XLA ops made runs repeatable. Afterwards the same seed always produced the same curve, and the 0 -> 93 % comparison above is an honest comparison of the reward only. 

---

## 4. Results, checkpoint and local reproduction

**Checkpoint:** `checkpoints/robotaxi_ppo/`

* `model.eqx` — the weights used for the video and for `eval.py`;
* `best_model.eqx` — the weights saved at the best stochastic training window (success 0.99);
* `config.json` — seed, hyper-parameters and environment settings of the run;
* `history.json` — 20 training records (success/collision/return/fps per 100 updates);
* `eval_results.json` — the evaluation printed below.

**Reproducing locally**

```bash
# 0. setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, for GPU speed: pip install -U "jax[cuda12]"

# 1. train (two stages, seed 42; ~5.5 min on the tested RTX 4060, slower on CPU)
python src/train.py --seed 42 --updates 400 --log-every 50 --out /tmp/iaeml_scaled_pilot
python src/train.py --seed 42 --updates 2000 --log-every 100 \
    --resume /tmp/iaeml_scaled_pilot/model.eqx --out checkpoints/robotaxi_ppo

# 2. evaluate the checkpoint
python src/eval.py --ckpt checkpoints/robotaxi_ppo --episodes 50 --seed 42
#    -> standard init: success (return 261.5, length 552)
#    -> randomised init (50 eps): success=1.00 collision=0.00 timeout=0.00

# 3. reproduce the video and the training curve
python src/record.py --policy ppo --ckpt checkpoints/robotaxi_ppo --seed 7 \
    --out results/assignment_2_ppo.mp4
python src/plot_history.py --ckpt checkpoints/robotaxi_ppo \
    --out results/learning_curve.png
```

Skipping step 1 is fine — the checkpoint is committed — but steps 2 and 3 must work
straight after `pip install -r requirements.txt`. `record.py` runs headlessly
(`SDL_VIDEODRIVER=dummy`), so it works over SSH; use `JAX_PLATFORM_NAME=cpu` on a
machine without a GPU.

---

*Popov Danil, da.popov@innopolis.university, 03.10.2026*

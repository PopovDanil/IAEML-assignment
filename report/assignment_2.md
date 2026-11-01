# IAEML — Assignment 2: ML

**Student:** Popov Danil
**E-mail:** popovlfybk@yandex.ru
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
* **Action** — `a ∈ [−1,1]²`, `[throttle, steer_cmd]`, produced by the environment
  dynamics from `src/env/robotaxi.py`.
* **Episode** — ends on goal, collision, or `max_steps = 600`.
* **Reward** — the function described in Assignment 1; roughly `−12 … +175` per episode.
* **Discount** — `γ = 0.995`, chosen because an episode can be up to 600 steps long;
  with `γ = 0.99` the effective horizon would be ~100 steps and the value function would
  barely see the goal bonus.

### Algorithm: PPO

Clipped surrogate policy gradient (Schulman et al., 2017), implemented from scratch in
JAX + equinox (`src/algorithms/ppo.py`):

```
ratio  = exp(log π_θ(a|s) − log π_old(a|s))
L_clip = E[ min(ratio·Â, clip(ratio, 1−ε, 1+ε)·Â) ]      ε = 0.2
L_v    = 0.5·E[ max((V−R)², (V_clip−R)²) ]               value clipping, ε_v = 0.2
L      = L_clip + 0.5·L_v − 0.005·H[π_θ]
```

* **Advantages** — GAE(λ = 0.95), computed with a reverse `lax.scan` over the 64-step
  rollout. Terminal states (goal / collision) are masked so the bootstrap value is zero
  there; *timeouts* are not masked, because at a timeout the state is not terminal and
  the value estimate must still bootstrap.
* **Exploration** — a diagonal Gaussian in pre-tanh space, squashed with `tanh` into
  `(−1,1)`; the log-probability includes the change-of-variables correction. The policy
  standard deviation is a learned parameter clipped to `log σ ∈ [−1.2, 0]`: the floor
  keeps enough exploration alive to still discover the goal early in training, the
  ceiling stops the initial policy from being pure noise.
* **Optimiser** — Adam (`lr = 3e-4`) with global-norm gradient clipping at 0.5,
  4 epochs × 4 minibatches over each rollout.

### Network

`ActorCritic` (`src/algorithms/networks.py`), ~71·128·2 + 128·128·2 ≈ 50 k parameters
per head:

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
| updates (main phase) | 4 000 |
| total environment steps | 32.77 M |
| wall-clock (RTX, jax 0.11.2) | 412.6 s ≈ 80 k steps/s |
| seed | 42 (python, numpy and jax all seeded; `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) |

At reset the initial state is randomised (`randomize_init_state`): speed `U(0,3)`,
steering `U(−0.4,0.4)`, heading perturbed by `U(−0.35,0.35)` rad. Without it the policy
only ever sees one initial condition and the evaluation numbers are meaningless.

**Two-stage run.** The released checkpoint is the result of

```bash
python src/train.py --seed 42 --updates 400  --log-every 100 --out /tmp/pilot
python src/train.py --seed 42 --updates 4000 --log-every 200 \
    --resume /tmp/pilot/model.eqx --out checkpoints/robotaxi_ppo
```

The short first phase is a warm-up: until the car has discovered the goal at least a few
times, the advantage estimates around the goal bonus are pure noise, and restarting from
those weights converges noticeably faster and more reliably than training 4 000 updates
from scratch (this is recorded in `config.json` as `"resume"`).

### Results

| measurement | value |
| --- | --- |
| success rate over the last training windows | **0.97** (best window 1.00 → `best_model.eqx`) |
| collision rate at the end | 0.03 |
| mean return at the end | ≈ 193 |
| eval, standard initial state (`eval.py`) | success, return 199.5, length 246 |
| eval, 50 randomised episodes | **success 1.00, collision 0.00, timeout 0.00**, return 200.2, length 225 |

![training curve](../results/learning_curve.png)

The curve is flat at ~0.97 from about 15 M steps onwards; it wobbles between 0.88 and
1.00 because each point is a window of only ~50 episodes, which is expected variance
rather than a divergence.

`results/assignment_2_ppo.mp4` — one full greedy episode (`greedy_action`, no sampling)
from seed 7. The car accelerates, slows before the corner, passes between the static and
the moving obstacles and stops on the goal in **246 steps** with no collision.

---

## 2. How I optimised the computations

The whole point of doing this in JAX is that the expensive parts never come back to
Python. Concretely:

1. **Everything is jitted, once.** `RobotaxiEnv.step`, `reset`, `_apply_dynamics` and
   `get_observation` are all `@jax.jit` with `env_params` as a static argument; the
   rollout collector is `eqx.filter_jit`-ed as well. Nothing in the inner loop is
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
   device; the host only does `jax.device_get` once per logging interval.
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

**Measured effect.** The first working version, with a Python loop around `step()` and
one environment at a time, ran in the low thousands of steps/s. The version above does
**80 167 steps/s** (32.77 M steps in 412.6 s), i.e. two orders of magnitude more
environment experience per minute, and a full training run fits in ~7 minutes.

---

## 3. Difficulties encountered and how I resolved them (reflection)

**1. The reward, not the algorithm, was the actual blocker.** My first complete
pipeline — PPO, hyperparameters above, jitted rollout — trained for 4 000 updates and
finished at **0 % success**, every episode a timeout. It is tempting at that point to
blame PPO, so instead I dumped the episode traces and looked at what the policy was
actually doing: speed ≈ 0 in 86 % of the steps, distance to goal frozen, positive
return. The agent had found the parking spot that the Euclidean progress term rewards.
I rewrote the reward as potential differences of the DP route length (§Assignment 1),
re-ran the identical 400-update warm-up, and got 93 %. The lesson I took from this is
that a dense reward which does not correspond to the task is a stronger constraint on
the final performance than any hyperparameter.

**2. Value targets were unstable at the beginning.** The goal bonus (150) is two orders
of magnitude above the per-step reward, and until the car reaches the goal the critic
never sees it. Two-stage training (§1) fixed the practical side, and the value-clipped
loss (`value_clip_eps = 0.2`) kept the critic from taking a huge step as soon as those
returns started appearing. Entropy coefficient 0.005 plus the `log σ ≥ −1.2` floor stop
the Gaussian from collapsing to a deterministic policy while the goal is still rare.

**3. Timeouts versus true terminals.** I spent a while with a subtly wrong GAE: masking
*every* `done` flag meant that at a 600-step timeout the advantage was computed as if the
value of the state were zero, which systematically penalises states near the time limit
— the agent learned to hurry for no real reason. The fix is the one line in the rollout
collector: `mask = ~(goal | collision)` for the bootstrap, and the timeout is handled
separately in the metrics.

**4. Nondeterminism while debugging.** The first A/B comparison of two reward functions
gave conflicting results because the seeds were not all set (numpy was, jax was not) and
XLA was free to pick non-deterministic GPU reductions. Seeding `pyrandom`, `np.random`
and `random.PRNGKey(seed)` together and enabling deterministic XLA ops made runs
repeatable; afterwards the same seed always produced the same curve, and the 0 % → 93 %
comparison above is an honest comparison of the reward only.

**5. Practical environment issues.** Only one process can hold the GPU: a second one
fails inside cuBLAS with `the resource allocation failed`, so I train on the GPU alone
and record videos with `JAX_PLATFORM_NAME=cpu` (recording at 60 fps of pygame rendering
does not need the GPU anyway). Also, no `ffmpeg` binary is installed on the machine, so
`record.py` writes through `imageio-ffmpeg`, which ships its own ffmpeg — that is why it
is in `requirements.txt`.

**6. Making a baseline for Assignment 1.** I needed a video of the environment that does
not depend on the learned policy. The straightforward idea — inflate obstacles, run
Dijkstra, steer — failed: on map 1 the corridors are exactly one unit wide, so any hard
clearance threshold above 1.0 disconnects the map and the planner returns *no route*,
and the controller just sits there. Replacing the binary occupancy test with a soft cost
map (a cell is always legal, but a step costs more when it is close to an obstacle) gave
a route that uses the narrow passages only where they are unavoidable, and pure pursuit
then tracks it reliably (450 steps to the goal, no collision). A useful reminder that
"no path" often means "my cost function is wrong", not "the map is impossible".

---

## 4. Results, checkpoint and local reproduction

**Checkpoint:** `checkpoints/robotaxi_ppo/`

* `model.eqx` — the weights used for the video and for `eval.py`;
* `best_model.eqx` — the weights of the best training window (success 1.00);
* `config.json` — seed, hyper-parameters and environment settings of the run;
* `history.json` — 20 training records (success/collision/return/fps per 200 updates);
* `eval_results.json` — the evaluation printed below.

**Reproducing locally**

```bash
# 0. setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, for GPU speed: pip install -U "jax[cuda12]"

# 1. train (two stages, seed 42; ~7 min on a GPU, slower on CPU)
python src/train.py --seed 42 --updates 400  --log-every 100 --out /tmp/pilot
python src/train.py --seed 42 --updates 4000 --log-every 200 \
    --resume /tmp/pilot/model.eqx --out checkpoints/robotaxi_ppo

# 2. evaluate the checkpoint
python src/eval.py --ckpt checkpoints/robotaxi_ppo --episodes 50 --seed 42
#    -> standard init: success (return 199.5, length 246)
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

*Popov Danil, popovlfybk@yandex.ru, 03.10.2026*

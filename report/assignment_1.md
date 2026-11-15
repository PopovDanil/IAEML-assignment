# IAEML — Assignment 1: Environment

**Student:** Popov Danil
**E-mail:** da.popov@innopolis.university
**Date:** 03.10.2026

**Files belonging to this deliverable**

| what | where |
| --- | --- |
| environment (dynamics, observation, reward) | `src/env/robotaxi.py` |
| interactive test / renderer | `src/main.py` |
| scripted demo controller (used for the video) | `src/record.py` |
| result video | `results/assignment_1_environment.mp4` |

`robotaxi.py` inherits from `BaseEnv`, so perception (`_collision_ray_intersections`) and
navigation (`_find_path`) come from `base.py` untouched; I only added the vehicle, the
observation wrapper and the reward.

---

## 1. Dynamics model

### State space

The environment state extends `BaseEnvState` with the vehicle internals
(`RobotaxiEnvState`):

| component | shape | meaning |
| --- | --- | --- |
| `agent_pos` | (2,) | position of the vehicle centre, world frame, map units |
| `agent_forward_dir` | (2,) | unit forward vector, i.e. the heading `ψ` in disguise |
| `agent_velocity` | () | scalar speed `v ≥ 0` along the forward direction |
| `steering_angle` | () | current front-wheel angle `δ`, rad |
| `static_obstacles` | (K, 2) | obstacle centres, radius fixed at `r = 1` |
| `kinematic_obstacles`, `kinematic_obst_velocities` | (K, 2) | moving obstacles and their velocities |
| `goal_pos` | (2,) | target centre |
| `path_array` | (100, 2) | reference route returned by the DP planner |
| `time` | () | step counter |

The agent, obstacles, and goal are radius-1 discs. Since the original maps have narrow corridors, I scaled each cell to 3 x 3 simulation units (map 1 becomes 28 x 58) to preserve the topology while allowing proper collision detection. Collisions occur when the distance between centers is less than 2. The planner uses the same clearance, perception rays check radius-2 expanded obstacles, and swept collision detection accounts for movement during each step. Everything was implemented in RobotaxiEnv without modifying base.py.

### Action space

Two continuous actions, both bounded to `[-1, 1]`:

```
a = [acceleration_cmd, steering_angle_cmd]
```

* `acceleration_cmd` is scaled by `MAX_ACCEL = 4.0` and maps continuously to
  acceleration: zero coasts under linear drag, positive values accelerate, and negative
  values brake. There is deliberately no
  special exact-zero engine-brake case: a continuous policy cannot reliably emit an
  exact zero, so such a case would be unreachable in practice and would create a
  discontinuity in the action-to-acceleration map.
* `steering_angle_cmd` directly selects a target in `[-π/6, π/6]`, as requested in
  the assignment. The steering rack tracks that target with a physical rate limit of
  `3 rad/s`; therefore the action means an angle, while the state cannot jump
  discontinuously.

### Integration (one step, `dt = 1/fps = 1/60`)

```python
a_t      = acceleration_cmd * 4.0
v'       = clip(v + (a_t - 0.5 * v) * dt, 0.0, 8.0)
δ_target = steering_angle_cmd * (π/6)
δ'       = δ + clip(δ_target - δ, -3dt, +3dt)
ψ'       = ψ + (v' / L) * tan(δ') * dt
p'       = p + v' * [cos ψ', sin ψ'] * dt
```

**Justification of each term**

* **Kinematic bicycle model** `ψ̇ = v/L · tan δ` is the no-slip geometric
  approximation discussed in the linked vehicle-dynamics material. With `L = 1.0` (wheelbase in map units, the same
  scale as the obstacle radius) one full-lock turn at cruise speed has a turning radius
  of about `L/tan(π/6) ≈ 1.7` units, i.e. the car can go around an obstacle but cannot
  turn on the spot. That is exactly the constraint I wanted the agent to learn.
* **Linear drag** `f·v` with `f = MAX_ACCEL / MAX_SPEED = 0.5` is chosen so that full
  throttle balances out exactly at `MAX_SPEED = 8.0` (`4.0 − 0.5·8.0 = 0`). So the top
  speed is an equilibrium of the physics rather than a hard `clip` the agent can feel —
  the clip on `v'` is then only a safety net against reverse driving.
* **Braking** is the negative half of the throttle range: `throttle = −1` gives
  `−4.0` acceleration, and the linear drag adds to it. Coasting (`throttle = 0`) is
  intentionally weaker, so the policy has a meaningful choice between easing off and
  actively braking instead of relying on an unreachable exact-zero special case.
* **Steering actuator.** The action is the requested angle, but the rack can change by at
  most `3dt = 0.05 rad` per frame. A zero command therefore returns the wheels smoothly
  to straight, and `MAX_STEERING_ANGLE = π/6 ≈ 0.524` is the hard stop.
* **No reverse gear**: `v` is clipped at 0. A robotaxi that backs up is a different
  (harder) task and the map does not need it.

Everything above is pure `jnp` arithmetic inside functions decorated with
`@jax.jit(static_argnames=("env_params",))`, so the whole step is one XLA kernel — no
Python branching on data. The one data-dependent branch — the route refresh, which runs
at `REPLAN_HZ = 6` (every 10 steps at 60 fps), see §2 — is a `jax.lax.cond`.

### Observation space

`RobotaxiObservation` carries `distance_to_path`, `direction_of_path`, 32 ray hit
vectors, `velocity`, `steering_angle`, `heading` and `goal_rel`. The flat vector fed to
the policy is `policy_vector()`, 71 numbers, all in the **agent frame** and all divided
by a physical scale:

| block | dims | normalisation |
| --- | --- | --- |
| distance to the reference path | 1 | `/ map diagonal` |
| direction of the path at the closest point | 2 | already a unit vector |
| ray hit vectors (32 rays over the full 360°; `FOV = π` is the half-angle) | 64 | `/ perception_radius (8.0)` |
| speed | 1 | `/ MAX_SPEED` |
| steering angle | 1 | `/ MAX_STEERING_ANGLE` |
| goal vector `goal_pos − agent_pos` | 2 | `/ map diagonal` |
| **total** | **71** | |

Two choices worth justifying:

1. **Agent frame.** `heading` itself is not part of the vector — the path direction, the
   rays and the goal vector are rotated into the frame of the car instead. The policy
   then sees "the wall is on my left" rather than "there is something to the north-east",
   so one policy works no matter which way it starts facing. It also removes a
   symmetry that would otherwise have to be learned.
2. **Almost-Markov.** `base.py` only exposed geometry, which is a partially observable
   problem: from position alone you cannot tell whether you are moving or how far the
   wheels are turned. Adding `velocity`, `steering_angle` and `goal_rel` closes that
   gap; together with the rays and the path terms the observation is a reasonable state
   approximation, which is what PPO in the second assignment needs.

---

## 2. Reward function

The route is refreshed at `REPLAN_HZ = 6` (every `fps / 6 = 10` simulation steps at
60 fps) rather than on every frame: the full DP planner is the most expensive part of
`step()`, and a route that is at most about 0.17 s old follows the advancing vehicle on the
static layout. Moving obstacles are handled through the collision rays rather than
being allowed to temporarily disconnect a narrow global route. The shaping terms are
always computed against the route stored at the beginning of the step, so refreshing
the route cannot itself create a reward jump.

```
r = 2.0  * (progress(t+1) − progress(t))  progress along the stored DP route
  + 3.0  * (dev(t) − dev(t+1))             stay on the planned path
  + 0.01 * v(t+1) / 8.0                    keep driving
  + 150.0 * 𝟙[goal]                        terminal success
  − 60.0  * 𝟙[collision]                   terminal failure
  − 0.02                                   per step
  − 1e-3  * ||a||²                         smooth controls
```

| term | weight | what it does | why this value |
| --- | --- | --- | --- |
| route progress | 2.0 | `progress` is the arc length from the start of `path_array` to the closest point on the route | dense progress signal along the route the agent is actually following. Kept moderate so it does not dominate the terminal bonus |
| path deviation | 3.0 | true point-to-segment distance from the car to the planned path | kept stronger than route progress so the car hugs the reference instead of cutting corners |
| speed | 0.01 | small per-step bonus proportional to `v/8` | anti-parking nudge only; large enough to break the "sit still" tie, small enough that driving in circles does not pay |
| goal | +150 | once, on success | ~15× a typical per-step shaping reward, so reaching the goal always dominates any shaping hack |
| collision | −60 | once, on failure | deliberately *not* −1000. An overwhelming penalty makes the agent prefer to park safely forever; at −60 attempting the task still has positive expected value |
| time | −0.02 | every step | 900 steps → −18 worst case, enough to prefer the shorter of two successful routes without outweighing the goal bonus |
| action | −1e-3·‖a‖² | every step | removes twitchy control; at full deflection it costs 2e-3/step, i.e. noise level |

**Why the progress term uses the planned route and not the Euclidean distance.**
The straight line from start to goal on map 1 runs *through* a wall. With the usual
`‖p − goal‖` progress term the agent quickly discovers that the highest immediate
reward is obtained by pressing against that wall: the Euclidean distance is almost
constant there, the collision penalty is only paid once (and only if it actually
overlaps), and doing nothing costs `−0.02` per step. That is a local optimum with
**zero** chance of success, and it is exactly what I observed first (see §3). Route
progress only increases by going *around* obstacles, so it gives the correct gradient
everywhere. On scaled map 1 the initial route is 58.87 simulation units long.

The two progress terms are dense shaping terms, not a strict potential-based
transformation: the route is refreshed during the episode and `γ = 0.995`, so the
policy-invariance guarantee of Ng et al. does not formally apply. The terminal bonuses
are one-shot outcomes; the speed bonus, time cost and action cost are small absolute
per-step terms that only break ties. The shaping is there to provide a gradient at every
step instead of only at the end of a 900-step episode, and the small absolute terms
slightly bias the optimal policy towards *faster, smoother* routes, which is intended.

---

## 3. Difficulties encountered and how I resolved them (reflection)

**1. The first reward produced a 0 % agent.**
My first reward function used Euclidean distance to measure progress toward the goal.
The problem wasn't obvious from the reward itself (actually, at the very first glance it seemed to be well designed). I only noticed it after looked at the episode traces of the trained policy. During evaluation the car's speed was approximately zero in 86% of the steps, and its distance to the goal stayed at 13.1 for hundreds of steps. Despite this, the agent was still receiving a positive return. Essentially, it had learned to collect rewards without actually moving.

To fix this i replaced Euclidean progress with arc-length progress along the DP route (PLAN_WEIGHT = 2.0) while keeping the path-deviation penalty.
I then repeated the same 400-update warm-up with seed 42. The success rate increased from 0% to 93%. This gave me a concrete reason to keep the new reward weights rather than continuing to adjust them through trial and error.


**2. Deciding how bad a collision should be.**
Initially, i made the collision penalty too large. As the result, the agent learned that staying at the starting position was safer than attempting to reach the goal. Given the reward function, this was actually reasonable behavior, even though it was clearly not what I wanted.

I eventually reduced the collision penalty to −60. This was enough to make collisions undesirable compared to successful episodes, but not so large that a few crashes during exploration would completely dominate the reward. I applied similar reasoning to the speed bonus and settled on 0.01. With larger values, the agent could earn more reward by driving around aimlessly for hundreds of steps than by reaching the goal.

**3. Partial observability.**
The original observations from base.py only contained geometric information. This caused problems because the policy had no way to distinguish between a stationary car and one moving at high speed, even though these situations require very different actions.

I extended the observations with velocity, steering angle, and heading, and transformed the relevant information into the car's local coordinate frame. This made the observations more consistent from the agent's perspective. I also normalized each observation block using an appropriate physical scale. Without normalization, the ray distances (0-8) and the larger scaled goal vector had quite different magnitudes, which made optimization harder from the beginning.

**4. JAX-specific problems.**
Two of them cost me time:

* the re-plan is a real `if` inside `step()`, and a Python `if` on a traced value breaks `jax.jit`. It became `jax.lax.cond(new_time % replan_every == 0, re_plan, keep_old, ...)`.

* any code path that touches the environment must be pure `jnp`. i kept numpy out of `robotaxi.py` entirely, otherwise the step would silently fall back to host execution and the training loop would drop from ~80 k steps/s to something unusable.

**5. Giving a radius-one car enough geometric resolution.**
One difficulty was that the original map used a unit grid, while the car and obstacles had radius one. Applying a center-to-center collision threshold of 2 directly to this grid would make one cell wide corridors impossible to navigate.

I solved this by scaling the map so that each original cell corresponded to three simulation units. The obstacles still had radius one, and the planner in my subclass treated positions with less than 2 units of clearance as blocked. This preserved the original map topology while making the collision geometry consistent with the specified radii. I did not need to modify base.py.

For the stage-1 controller, I implemented a separate soft-clearance Dijkstra planner with pure-pursuit tracking. I used a lookahead distance of 5.0 and replanned every 8 steps. With this setup, the controller reached the goal in 853 steps without any collisions.


**6. Making terminal outcomes unambiguous.**
I also encountered an issue with terminal states. In some cases, the car could overlap both the goal and an obstacle during the same transition. Initially, this could be counted as both a success and a collision, causing the reported outcome rates to add up to more than 100%.

I fixed this by giving collisions priority over reaching the goal. The `step()` function now produces three mutually exclusive flags: `goal_reached`, `collision`, and `truncated`. I use these same flags during training, evaluation, and recording, so the reported results are consistent across the entire pipeline.


---

## 4. Results and local reproduction

### Result

`results/assignment_1_environment.mp4` — a full episode of the environment from
`--seed 7`, driven by the scripted controller described above. It shows the bicycle
dynamics (speed builds up, the car slows down before corners), the 32 perception rays,
the two moving obstacle groups, and the car parking itself on the goal in **853 steps**
(outcome: `success`, no collision). The rendering is the same `PygameFrontend` that
`src/main.py` uses, recorded headlessly at 30 fps (the environment runs at 60 steps/s,
so the video plays at half speed).

### Reproducing locally

```bash
# 1. environment (python 3.11+, ubuntu tested)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional GPU jax: pip install -U "jax[cuda12]"

# 2. play it yourself (keyboard control, real window)
python src/main.py
# on macOS / over SSH without a display:
JAX_PLATFORM_NAME=cpu python src/main.py

# 3. record the exact same video as results/assignment_1_environment.mp4
python src/record.py --policy path --seed 7 --max-steps 900 \
    --out results/assignment_1_environment.mp4
```

`record.py` sets `SDL_VIDEODRIVER=dummy`, so it works over SSH; `--policy path` uses the
planner + pure-pursuit controller (no checkpoint needed), `--policy ppo` uses the trained
network from Assignment 2. It prints `policy=path seed=7 outcome=success steps=853`, which
is the number quoted above.

Requirements: `pip install -r requirements.txt` (jax, chex, optax, equinox, numpy,
pygame, imageio, imageio-ffmpeg, matplotlib). Tested on python 3.12, Ubuntu, with jax
0.11.2 (CUDA) — CPU-only jax works as well, just slower.

### Tests

The deterministic regression suite is:

```bash
JAX_PLATFORM_NAME=cpu python -m unittest discover -s tests -v
```

It covers point-to-segment path geometry, forward/braking dynamics, target-angle
steering, radius-sum collision, collision/goal precedence, the exact timeout length,
the GAE timeout mask, obstacle motion, scaling, and route completeness on all three maps.

### Scope

All training, evaluation and videos use map 1. The initial speed, steering angle and
heading are randomised during training, but the start position and the moving-obstacle
phase are fixed; the agent is therefore not claimed to generalise to unseen maps or
unseen obstacle phases.

---

## References

* J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy
  Optimization Algorithms.* arXiv:1707.06347, 2017.
* J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous
  Control Using Generalized Advantage Estimation.* arXiv:1506.02438, 2016.
* A. Y. Ng, D. Harada, S. Russell. *Policy Invariance Under Reward Transformations:
  Theory and Application to Reward Shaping.* ICML, 1999.

---

*Popov Danil, da.popov@innopolis.university, 03.10.2026*

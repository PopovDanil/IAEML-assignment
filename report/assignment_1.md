# IAEML — Assignment 1: Environment

**Student:** Popov Danil
**E-mail:** popovlfybk@yandex.ru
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

The car is modelled as a single circle of radius 1, which matches how `base.py` does
collision and goal checks (`_check_collisions`, `_check_goal`), so I did not have to
change any of the base code.

### Action space

Two continuous actions, both bounded to `[-1, 1]`:

```
a = [throttle, steer_cmd]
```

* `throttle` — acceleration command. It is scaled by `MAX_ACCEL = 4.0`; releasing it
  (`throttle == 0` exactly) applies an engine brake of `8.0` instead of coasting, so
  the car actually slows down when the policy stops asking for speed. Note that a
  continuous policy almost never outputs an exact zero — in practice the linear drag
  below does the deceleration, and the engine brake mostly matters for scripted
  controllers that emit exact zeros.
* `steer_cmd` — **steering-rate** command, not a steering-angle command. It is scaled by
  `MAX_STEERING_RATE = 6.0` rad/s.

I deliberately did not expose the steering angle directly, even though the assignment
says "actions: acceleration and steering angle". A road vehicle cannot teleport its
wheels to an arbitrary angle; the angle is a state that evolves under an actuator with
finite rate. Commanding the rate (with self-centering, below) keeps the action space
meaningful for the policy while still letting it choose any angle it wants, just not
instantaneously.

### Integration (one step, `dt = 1/fps = 1/60`)

```python
a_t   = throttle * 4.0               if throttle != 0 else -8.0        # drag/engine brake
v'    = clip(v + (a_t - 0.5 * v) * dt, 0.0, 8.0)                        # linear drag
δ'    = clip(δ + (steer_cmd * 6.0 - 10.0 * δ) * dt, -π/6, +π/6)        # actuator + self-centering
ψ'    = ψ + (v' / L) * tan(δ') * dt                                     # bicycle kinematics, L = 1.0
p'    = p + v' * [cos ψ', sin ψ'] * dt                                  # position
```

**Justification of each term**

* **Bicycle kinematics** `ψ̇ = v/L · tan δ` is the standard dynamic bicycle model from
  the lecture the assignment links to. With `L = 1.0` (wheelbase in map units, the same
  scale as the obstacle radius) one full-lock turn at cruise speed has a turning radius
  of about `L/tan(π/6) ≈ 1.7` units, i.e. the car can go around an obstacle but cannot
  turn on the spot. That is exactly the constraint I wanted the agent to learn.
* **Linear drag** `f·v` with `f = MAX_ACCEL / MAX_SPEED = 0.5` is chosen so that full
  throttle balances out exactly at `MAX_SPEED = 8.0` (`4.0 − 0.5·8.0 = 0`). So the top
  speed is an equilibrium of the physics rather than a hard `clip` the agent can feel —
  the clip on `v'` is then only a safety net against reverse driving.
* **Engine brake** (`throttle == 0 → −8.0`) is stronger than the drag alone; without it
  the car coasts for a long time and overshoots corners. (See the note above: it only
  triggers on an exact zero throttle command.)
* **Steering self-centering** `−10.0·δ` pulls the wheels back to straight when the policy
  outputs zero, which is what a real steering rack does. It also makes `δ` a stable
  first-order system: with `steer_cmd = 1` the angle settles near `6.0/10.0 = 0.6 rad`,
  and `MAX_STEERING_ANGLE = π/6 ≈ 0.524` is the hard stop.
* **No reverse gear**: `v` is clipped at 0. A robotaxi that backs up is a different
  (harder) task and the map does not need it.

Everything above is pure `jnp` arithmetic inside functions decorated with
`@jax.jit(static_argnames=("env_params",))`, so the whole step is one XLA kernel — no
Python branching on data (the one conditional — the re-plan, which runs on every step
except once per second when `new_time % fps == 0`, see §2 — is a `jax.lax.cond`).

### Observation space

`RobotaxiObservation` carries `distance_to_path`, `direction_of_path`, 32 ray hit
vectors, `velocity`, `steering_angle`, `heading` and `goal_rel`. The flat vector fed to
the policy is `policy_vector()`, 71 numbers, all in the **agent frame** and all divided
by a physical scale:

| block | dims | normalisation |
| --- | --- | --- |
| distance to the reference path | 1 | `/ map diagonal` |
| direction of the path at the closest point | 2 | already a unit vector |
| ray hit vectors (32 rays over `FOV = π`) | 64 | `/ perception_radius (5.0)` |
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

The reward is assembled in `RobotaxiEnv.step()` **after** the DP planner has re-planned
from the new position (the re-plan runs on every step except when
`new_time % fps == 0` — once per second the freshly planned route is skipped and the
previous one is kept, mirroring `base.py`'s behaviour), so
the reward can compare the route before and after the move.

```
r = 2.0  * (L(t) − L(t+1))                 plan progress (cost-to-go)
  + 3.0  * (dev(t) − dev(t+1))             stay on the planned path
  + 0.01 * v(t+1) / 8.0                    keep driving
  + 150.0 * 𝟙[goal]                        terminal success
  − 60.0  * 𝟙[collision]                   terminal failure
  − 0.02                                   per step
  − 1e-3  * ||a||²                         smooth controls
```

| term | weight | what it does | why this value |
| --- | --- | --- | --- |
| plan progress | 2.0 | `L` is the polyline length of `path_array`, i.e. the length of the route the DP planner just produced from the current position to the goal | it is a *potential* (`L(t) − L(t+1)`), so it does not change the optimal policy, it only removes the gradient problem. `L ≈ 14` at start → the term is worth up to ~28 per successful run |
| path deviation | 3.0 | distance from the car to the closest segment of the planned path | also a potential difference. Kept slightly stronger than plan progress so the car hugs the reference instead of cutting corners |
| speed | 0.01 | small per-step bonus proportional to `v/8` | anti-parking nudge only; large enough to break the "sit still" tie, small enough that driving in circles does not pay |
| goal | +150 | once, on success | ~15× a typical per-step shaping reward, so reaching the goal always dominates any shaping hack |
| collision | −60 | once, on failure | deliberately *not* −1000. An overwhelming penalty makes the agent prefer to park safely forever; at −60 attempting the task still has positive expected value |
| time | −0.02 | every step | 600 steps → −12 worst case, enough to prefer the shorter of two successful routes without outweighing the goal bonus |
| action | −1e-3·‖a‖² | every step | removes twitchy control; at full deflection it costs 2e-3/step, i.e. noise level |

**Why the progress term uses the planned path and not the Euclidean distance.**
The straight line from start to goal on map 1 runs *through* a wall. With the usual
`‖p − goal‖` progress term the agent quickly discovers that the highest immediate
reward is obtained by pressing against that wall: the Euclidean distance is almost
constant there, the collision penalty is only paid once (and only if it actually
overlaps), and doing nothing costs `−0.02` per step. That is a local optimum with
**zero** chance of success, and it is exactly what I observed first (see §3). The length
of the DP route `L` only shrinks by going *around* obstacles, so it gives the correct
gradient everywhere, and because the DP planner already runs on device, `L` costs
nothing extra to obtain.

The two progress terms are potential differences and the terminal bonuses are
one-shot outcomes; the speed bonus, time cost and action cost are small absolute
per-step terms (tens of `−0.02`s) that only break ties. The shaping terms keep the
optimal policy unchanged (Ng et al. style reward shaping) while giving a dense signal
at every step instead of only at the end of a 600-step episode — the small absolute
terms slightly bias the optimal policy towards *faster, smoother* routes, which is a
feature here, not a bug.

---

## 3. Difficulties encountered and how I resolved them (reflection)

**1. The first reward produced a 0 % agent.** My initial version used Euclidean
progress to the goal, exactly as described above. I did not discover it by staring at
the reward but by logging the episode traces of the trained policy: over an evaluation
run the speed was `≈ 0` in 86 % of the steps and the distance to the goal was frozen at
13.1 for hundreds of steps while the return was *positive*. The reward was being
"earned" without moving. I rewrote the progress term as the change of the DP route
length (`PLAN_WEIGHT = 2.0`), kept the path-deviation term, and re-ran the same 400-update
warm-up with seed 42: success went from **0 % to 93 %**. That experiment is what made me
keep the current weights rather than guessing them.

**2. Deciding how bad a collision should be.** My first collision penalty was large
enough to dominate everything. The agent then learned to never leave the start: that is
a *rational* policy under that reward, so the bug was mine, not the agent's. I reduced it
to −60, which is large enough that failure is never preferred to a successful run and
small enough that the exploration noise can still afford a few crashes per episode. The
same argument set the speed bonus to 0.01: any bigger and the policy starts driving
aimlessly, because 600 steps of bonus outweigh the goal.

**3. Partial observability.** `base.py` gives geometry only. The first policy versions
behaved erratically because the network could not tell a stopped car from a fast one.
Adding velocity, steering angle and heading to the observation (and rotating everything
into the agent frame) fixed the inconsistency. I also normalised every block by a
physical scale; without it the ray distances (0–5) and the goal vector (0–20) put the
network in a bad conditioning regime from the start.

**4. JAX-specific problems.** Two of them cost me time:

* the re-plan is a real `if` inside `step()`, and a Python `if` on a traced value breaks
  `jax.jit`. It became `jax.lax.cond(new_time % fps, re_plan, keep_old, ...)`.
* any code path that touches the environment must be pure `jnp`; I kept numpy out of
  `robotaxi.py` entirely, otherwise the step would silently fall back to host execution
  and the training loop would drop from ~80 k steps/s to something unusable.

**5. Producing a video of *stage 1* (no learning involved).** The environment's own DP
planner treats the car as a point, so its reference route runs exactly 1.0 units from
obstacle centres — the collision threshold itself. Any tracking error collides. My first
attempt at a demo controller inflated obstacles by 1.5 units and found **no route at
all** (the corridors of map 1 are genuinely one unit wide, I verified that a grid
clearance of 1.05 already disconnects start from goal). Instead of forbidding cells, I
switched to a soft cost map: every cell is legal, but a step costs
`1 + 6·max(0, 2.0 − clearance)²`, so Dijkstra stays in open space and only squeezes
past an obstacle where there is no alternative. The controller tracks that route with
pure pursuit (lookahead 3.0, replan every 8 steps because the obstacles move) and reaches
the goal in 450 steps without touching anything.

---

## 4. Results and local reproduction

### Result

`results/assignment_1_environment.mp4` — a full episode of the environment from
`--seed 7`, driven by the scripted controller described above. It shows the bicycle
dynamics (speed builds up, the car slows down before corners), the 32 perception rays,
the two moving obstacle groups, and the car parking itself on the goal in **450 steps**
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
python src/record.py --policy path --seed 7 --max-steps 600 \
    --out results/assignment_1_environment.mp4
```

`record.py` sets `SDL_VIDEODRIVER=dummy`, so it works over SSH; `--policy path` uses the
planner + pure-pursuit controller (no checkpoint needed), `--policy ppo` uses the trained
network from Assignment 2. It prints `policy=path seed=7 outcome=success steps=450`, which
is the number quoted above.

Requirements: `pip install -r requirements.txt` (jax, chex, optax, equinox, numpy,
pygame, imageio, imageio-ffmpeg, matplotlib). Tested on python 3.12, Ubuntu, with jax
0.11.2 (CUDA) — CPU-only jax works as well, just slower.

---

*Popov Danil, popovlfybk@yandex.ru, 03.10.2026*

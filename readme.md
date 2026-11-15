# IAEML - Assignment

This repository was specifically designed to practice and implement the concepts covered in IAEML course at Innopolis University. [Vehicular automation](https://en.wikipedia.org/wiki/Vehicular_automation) is a notable challenging domain where these concepts can be applied.

Specifically, in this repository we have a simple 2D environment with an agent, destination and obstacles to avoid. The obstacles can be either static or moving. For simplicity, all objects are modeled as circles with radius $r=1$.

`base.py` defines an environment which models core elements required in self-driving cars:

- Perception is modeled as $M$ evenly fanned rays casted from the center of the agent.
- Navigation is solved using a dynamic programming algorithm fully executed on a device.

The environment has the following interface

- `init_params()` prepares `env_params` and `init_state`.
- `reset()` can be used to set `env_state` back to `env_state`.
- `step()` executes one step of the simulation.
- `get_observation()` returns the "point-of-view" of the agent.

Notably, `BaseEnv` is just a struct with functions that operates on `BaseEnvState` and takes `BaseEnvParams` as static arguments. Static arguments are "baked" into a function using `jax.jit()` decorator.

## What is in this repo

| path | what it is |
| --- | --- |
| `src/env/base.py` | the original environment: perception, DP navigation, renderer glue |
| `src/env/robotaxi.py` | **Assignment 1** - vehicle dynamics, observation space, reward |
| `src/algorithms/ppo.py` | **Assignment 2** - PPO with GAE, clipped objective |
| `src/algorithms/networks.py` | actor-critic networks (equinox) |
| `src/train.py` | training loop (128 parallel envs, jitted rollout) |
| `src/eval.py` | checkpoint evaluation |
| `src/record.py` | headless `.mp4` recording (PPO or scripted controller) |
| `src/plot_history.py` | training-curve figure from `history.json` |
| `src/main.py` | interactive play (keyboard, real window) |
| `checkpoints/robotaxi_ppo/` | **the model**: `model.eqx`, `config.json`, `history.json`, `eval_results.json` |
| `report/assignment_1.md` | **Deliverable 1** (signed report) |
| `report/assignment_2.md` | **Deliverable 2** (signed report) |
| `results/` | result videos and the training curve |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, for GPU speed (the numbers below were measured on CUDA):
pip install -U "jax[cuda12]"
```

Tested with python 3.12, Ubuntu 24.04 amd64, jax 0.11.2.

## Play it

```bash
python src/main.py
```

There are some issues with JAX on OSX / headless machines. This solves it

```bash
JAX_PLATFORM_NAME=cpu python src/main.py
```

## Assignment 1 - Environment

Report: [`report/assignment_1.md`](report/assignment_1.md)
Video: [`results/assignment_1_environment.mp4`](results/assignment_1_environment.mp4)

The vehicle model, the observation space and the reward live in
`src/env/robotaxi.py` and inherit from `BaseEnv`. To see the environment being
driven around (bicycle dynamics, perception rays, moving obstacles) without any
learning involved:

```bash
python src/record.py --policy path --seed 7 --max-steps 900 \
    --out results/assignment_1_environment.mp4
# -> policy=path seed=7 outcome=success steps=853
```

## Assignment 2 - ML

Report: [`report/assignment_2.md`](report/assignment_2.md)
Video: [`results/assignment_2_ppo.mp4`](results/assignment_2_ppo.mp4)
Curve: [`results/learning_curve.png`](results/learning_curve.png)

Train, evaluate and record (about 5.5 minutes on an RTX 4060 for the two training
stages):

```bash
# train: warm-up + main phase, seed 42
python src/train.py --seed 42 --updates 400 --log-every 50 --out /tmp/iaeml_scaled_pilot
python src/train.py --seed 42 --updates 2000 --log-every 100 \
    --resume /tmp/iaeml_scaled_pilot/model.eqx --out checkpoints/robotaxi_ppo

# evaluate: 1.00 success over 50 randomised episodes
python src/eval.py --ckpt checkpoints/robotaxi_ppo --episodes 50 --seed 42

# reproduce the result video and the training curve
python src/record.py --policy ppo --ckpt checkpoints/robotaxi_ppo --seed 7 \
    --out results/assignment_2_ppo.mp4
python src/plot_history.py --ckpt checkpoints/robotaxi_ppo \
    --out results/learning_curve.png

# deterministic regression tests
JAX_PLATFORM_NAME=cpu python -m unittest discover -s tests -v
```

The final stochastic training window reaches 0.97 success (best window 0.99);
`eval.py` reports `success=1.00 collision=0.00 timeout=0.00` on 50 greedy episodes with
randomised initial states. Skipping the training step is fine - the checkpoint
is committed - but evaluation and recording must work right after
`pip install -r requirements.txt`.

`record.py` is headless (`SDL_VIDEODRIVER=dummy`), so it works over SSH. Only
one process can hold the GPU: train first, and record with
`JAX_PLATFORM_NAME=cpu` if the GPU is busy.

---

Tested with python 3.12, Ubuntu 24.04 amd64 on Oct 3, 2026.

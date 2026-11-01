"""Plot the training curve stored in <ckpt>/history.json.

Usage:
    python src/plot_history.py --ckpt checkpoints/robotaxi_ppo --out results/learning_curve.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, default="checkpoints/robotaxi_ppo")
    p.add_argument("--out", type=str, default="results/learning_curve.png")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = Path(args.ckpt)
    history = json.loads((ckpt / "history.json").read_text())

    steps = [r["total_steps"] / 1e6 for r in history]
    success = [r["success_rate"] for r in history]
    collision = [r["collision_rate"] for r in history]
    timeout = [r["timeout_rate"] for r in history]
    returns = [r["mean_return"] for r in history]
    lengths = [r["mean_length"] for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.plot(steps, success, label="success", linewidth=2)
    ax.plot(steps, collision, label="collision")
    ax.plot(steps, timeout, label="timeout")
    ax.set_xlabel("environment steps (M)")
    ax.set_ylabel("episode fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Episode outcomes")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    ax.plot(steps, returns, label="mean return", linewidth=2, color="tab:blue")
    ax.set_xlabel("environment steps (M)")
    ax.set_ylabel("mean return", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(steps, lengths, label="mean episode length", color="tab:orange")
    ax2.set_ylabel("mean episode length", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    ax.set_title("Return and episode length")

    fig.suptitle(f"PPO training on {ckpt.name} (seed 42)")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

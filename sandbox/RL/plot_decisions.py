"""
Plot when each method samples, and what interval it chooses, over video time.

Run from sandbox/RL (next to main.py), with the same PYTHONPATH you used for caching:
  PYTHONPATH=../baselines python plot_decisions.py --cache cache/v1.pkl --policy policy.pt
"""

import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np

from main import (INTERVALS, Env, fixed_policy, rl_policy, rules_policy)


def rollout(cache, policy):
    """Run one full-video episode; return sample times, chosen intervals, present times."""
    env = Env([cache])
    s, done = env.reset(cache=cache, full=True), False
    sample_t, chosen = [], []
    while not done:
        sample_t.append(env.steps[env.i]["t"])      # time of the sample just taken
        a = policy(s, env.raw)
        chosen.append(INTERVALS[a])                 # interval picked after it
        s, _, done = env.step(a)
    present_t = {n: env.steps[i]["t"] for n, i in env.present.items()}
    return np.array(sample_t), np.array(chosen), present_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/v1.pkl")
    ap.add_argument("--policy", default="policy.pt")
    ap.add_argument("--out", default="decision_comparison.png")
    a = ap.parse_args()

    with open(a.cache, "rb") as f:
        cache = pickle.load(f)
    steps = cache["steps"]
    t = np.array([s["t"] for s in steps])
    faces = np.array([len(s["dets"]) for s in steps])
    motion = np.array([s["motion"] for s in steps])

    methods = {
        "fixed_1s": fixed_policy(1.0),
        "fixed_5s": fixed_policy(5.0),
        "rules": rules_policy,
        "RL": rl_policy(a.policy),
    }
    res = {name: rollout(cache, pol) for name, pol in methods.items()}

    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1.2, 2]})

    # 1) scene context
    ax[0].plot(t, faces, color="tab:blue", label="faces detected")
    ax[0].set_ylabel("faces")
    ax0b = ax[0].twinx()
    ax0b.plot(t, motion, color="tab:orange", alpha=0.6, label="motion")
    ax0b.set_ylabel("motion")
    ax[0].set_title("Scene context (from cache)")

    # 2) chosen interval over time
    for name in ("rules", "RL"):
        st, ch, _ = res[name]
        ax[1].step(st, ch, where="post", label=name,
                   linestyle="--" if name == "rules" else "-")
    ax[1].set_ylabel("chosen interval (s)")
    ax[1].set_yticks(INTERVALS)
    ax[1].legend(loc="upper right")
    ax[1].set_title("Interval chosen after each sample")

    # 3) sample times per method + attendance events
    names = list(res.keys())
    for row, name in enumerate(names):
        st, _, present_t = res[name]
        ax[2].vlines(st, row - 0.35, row + 0.35, linewidth=1)
        for pt in present_t.values():
            ax[2].plot(pt, row + 0.45, marker="v", color="green", markersize=7)
    ax[2].set_yticks(range(len(names)))
    ax[2].set_yticklabels([f"{n} ({len(res[n][0])})" for n in names])
    ax[2].set_title("Sample times (ticks) and people marked present (green triangles)")
    ax[2].set_xlabel("Video time (s)")

    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"saved {a.out}")
    for name in names:
        print(f"{name:<9} samples={len(res[name][0]):>4}  present={len(res[name][2])}")


if __name__ == "__main__":
    main()
"""
Plot when each method samples, and what interval it chooses, over video time.

Run from sandbox/RL (next to main.py):
  python plot_decisions.py --cache ../../cache/v1.pkl --policy policy.pt
  python plot_decisions.py --cache ../../cache/v1.pkl --policy policy.pt --rules-motion 15 --rules-lowsim 0.5
(use the tuned thresholds printed by `main.py train` / `eval`)
"""

import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np

from rl_sampling import INTERVALS, Env, fixed_policy, make_rules, rl_policy

def rollout(cache, policy):
    """Run one full-video episode; return sample times, chosen intervals, present times."""
    env = Env([cache])
    s, done = env.reset(cache=cache, full=True), False
    sample_t, chosen = [], []
    while not done:
        sample_t.append(env.steps[env.i]["t"])       # time of the sample just taken
        a = policy(s, env.raw)
        chosen.append(INTERVALS[a])                  # interval picked after it
        s, _, done = env.step(a)
    present_t = {n: env.steps[i]["t"] for n, i in env.present.items()}
    return np.array(sample_t), np.array(chosen), present_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="../../cache/v1.pkl")
    ap.add_argument("--policy", default="policy.pt")
    ap.add_argument("--out", default="decision_comparison.png")
    ap.add_argument("--rules-motion", type=float, default=None)
    ap.add_argument("--rules-lowsim", type=float, default=None)
    a = ap.parse_args()

    with open(a.cache, "rb") as f:
        cache = pickle.load(f)
    steps = cache["steps"]
    t = np.array([s["t"] for s in steps])
    faces = np.array([len(s["dets"]) for s in steps])
    motion = np.array([s["motion"] for s in steps])

    rules_label = "rules" if a.rules_motion is None else f"rules(tuned {a.rules_motion:g}/{a.rules_lowsim:g})"
    methods = {
        "fixed_1s": fixed_policy(1.0),
        "fixed_5s": fixed_policy(5.0),
        rules_label: make_rules(a.rules_motion, a.rules_lowsim),
        "RL": rl_policy(a.policy),
    }
    res = {name: rollout(cache, pol) for name, pol in methods.items()}

    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1.2, 2]})

    # scene context
    ax[0].plot(t, faces, color="tab:blue")
    ax[0].set_ylabel("faces")
    ax0b = ax[0].twinx()
    ax0b.plot(t, motion, color="tab:orange", alpha=0.6)
    ax0b.set_ylabel("motion")
    ax[0].set_title("Scene context (from cache)")

    # chosen interval over time
    for name in (rules_label, "RL"):
        st, ch, _ = res[name]
        ax[1].step(st, ch, where="post", label=name,
                   linestyle="--" if name != "RL" else "-")
    ax[1].set_ylabel("chosen interval (s)")
    ax[1].set_yticks(INTERVALS)
    ax[1].legend(loc="upper right")
    ax[1].set_title("Interval chosen after each sample")

    # sample times per method + attendance events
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
        print(f"{name:<28} samples={len(res[name][0]):>4}  present={len(res[name][2])}")


if __name__ == "__main__":
    main()
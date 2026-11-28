"""
RL-based adaptive sampling for face-recognition attendance.  (updated)

  cache  : run YOLOv8-face + FaceNet every GRID seconds, save to .pkl
  train  : Double DQN (optionally several seeds) + final comparison table
  eval   : comparison table for an existing policy
  pareto : sweep the compute-cost weight, save a recall/delay-vs-compute plot

Run from sandbox/RL:
  python main.py cache  --video video.mov --out ../../cache/v1.pkl
  python main.py train  --caches "../../cache/*.pkl" --episodes 2000 --out policy.pt --seeds 3
  python main.py eval   --caches "../../cache/*.pkl" --policy policy.pt --seeds 3
  python main.py pareto --caches "../../cache/*.pkl" --episodes 1000

Rules baseline is tuned on the TRAIN split only, then reported on the TEST split.
"""

import argparse
import collections
import csv
import glob
import os
import pickle
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

# make baseline_rules importable without setting PYTHONPATH
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))

# ---------------- config ----------------
GRID = 0.5
INTERVALS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
K_HITS = 3
MATCH_THRESHOLD = 0.65
LOW_SIM = 0.70
MOTION_TRIGGER = 8.0
STATE_DIM = 9

NEW_REW = 1.0
LAMBDA_COST = 0.05
MU_LAT = 0.02
MISS_PEN = 3.0

GAMMA, LR, BATCH, BUF = 0.95, 1e-3, 64, 50000
RULE_GRID_MOTION = (8.0, 15.0, 25.0)
RULE_GRID_LOWSIM = (0.5, 0.6, 0.7)
# ----------------------------------------


# =============== 1. CACHE ===============
def build_cache(video_path, out_path):
    from baseline_rules import resolve_paths, load_gallery
    from ultralytics import YOLO
    from facenet_pytorch import InceptionResnetV1
    from torchvision import transforms
    from PIL import Image

    _, _, model_path, _, db_path, _ = resolve_paths()
    device = torch.device("cpu")
    model = YOLO(model_path)
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)])
    names, emb = load_gallery(db_path, device)
    if emb is None:
        raise SystemExit("Empty gallery")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(GRID * fps)))
    idx, prev_small, steps = 0, None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            fr = cv2.resize(frame, (960, 540))
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90))
            motion = 0.0 if prev_small is None else float(np.mean(cv2.absdiff(prev_small, small)))
            prev_small = small
            dets = []
            for res in model.predict(source=fr, conf=0.5, verbose=False):
                if res.boxes is None:
                    continue
                for b in res.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(959, x2), min(539, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    roi = rgb[y1:y2, x1:x2]
                    with torch.no_grad():
                        e = facenet(tf(Image.fromarray(roi)).unsqueeze(0)).numpy()[0]
                    e /= (np.linalg.norm(e) + 1e-8)
                    s = emb @ e
                    j = int(np.argmax(s))
                    dets.append((names[j], float(s[j])))
            steps.append({"t": idx / fps, "motion": motion, "dets": dets})
            if len(steps) % 50 == 0:
                print(f"cached {len(steps)} steps (t={idx / fps:.0f}s)")
        idx += 1
    cap.release()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"steps": steps, "gallery": len(set(names)), "video": video_path}, f)
    print(f"saved {out_path} ({len(steps)} steps)")


# =============== 2. STATE / ENV ===============
def build_state(n, prev_n, sims, motion, n_partial, n_present, gallery, since_new, last_int):
    mean_s = float(np.mean(sims)) if sims else 0.0
    min_s = float(np.min(sims)) if sims else 0.0
    return np.array([
        min(n, 10) / 10.0,
        np.clip(n - prev_n, -3, 3) / 3.0,
        mean_s,
        min_s,
        min(motion, 30.0) / 30.0,
        min(n_partial, 5) / 5.0,
        n_present / max(gallery, 1),
        min(since_new, 60.0) / 60.0,
        last_int / max(INTERVALS),
    ], dtype=np.float32)


def matched_names(dets):
    best = {}
    for name, sim in dets:
        if sim >= MATCH_THRESHOLD:
            best[name] = max(best.get(name, 0.0), sim)
    return best


def oracle_attendance(steps, offset=0):
    hits, first = {}, {}
    for i, s in enumerate(steps):
        for n in matched_names(s["dets"]):
            hits[n] = hits.get(n, 0) + 1
            if hits[n] >= K_HITS and n not in first:
                first[n] = i + offset
    return first


class Env:
    def __init__(self, caches, seg_len=120.0, seed=0):
        self.caches = caches
        self.seg = int(seg_len / GRID)
        self.rng = random.Random(seed)

    def reset(self, cache=None, full=False):
        self.c = cache or self.rng.choice(self.caches)
        self.steps = self.c["steps"]
        n = len(self.steps)
        if full:
            self.i0, self.end = 0, n
        else:
            seg = min(self.seg, n)
            self.i0 = self.rng.randint(0, n - seg)
            self.end = self.i0 + seg
        self.i = self.i0
        self.oracle = oracle_attendance(self.steps[self.i0:self.end], self.i0)
        self.hits, self.present = {}, {}
        self.prev_n, self.last_int, self.n_inf = 0, 1.0, 0
        self.t_new = self.steps[self.i]["t"]
        self._sample()
        return self.state

    def _sample(self):
        s = self.steps[self.i]
        self.n_inf += 1
        new = []
        for name in matched_names(s["dets"]):
            self.hits[name] = self.hits.get(name, 0) + 1
            if self.hits[name] >= K_HITS and name not in self.present:
                self.present[name] = self.i
                new.append(name)
                self.t_new = s["t"]
        sims = [d[1] for d in s["dets"]]
        self.partial = sum(1 for n, h in self.hits.items() if n not in self.present and 0 < h < K_HITS)
        n = len(s["dets"])
        self.raw = {"n": n, "prev_n": self.prev_n, "sims": sims, "motion": s["motion"]}
        self.state = build_state(n, self.prev_n, sims, s["motion"], self.partial,
                                 len(self.present), self.c["gallery"],
                                 s["t"] - self.t_new, self.last_int)
        self.prev_n = n
        return new

    def step(self, a):
        dt = INTERVALS[a]
        r = -MU_LAT * dt * self.partial
        self.last_int = dt
        self.i += int(round(dt / GRID))
        if self.i >= self.end:
            missed = [n for n in self.oracle if n not in self.present]
            r -= MISS_PEN * len(missed)
            return self.state, r, True
        r -= LAMBDA_COST
        new = self._sample()
        r += NEW_REW * len(new)
        return self.state, r, False

    def metrics(self):
        m = [n for n in self.oracle if n in self.present]
        recall = len(m) / max(1, len(self.oracle))
        delay = float(np.mean([(self.present[n] - self.oracle[n]) * GRID for n in m])) if m else float("nan")
        dur = (self.end - self.i0) * GRID
        return recall, delay, self.n_inf, self.n_inf / dur * 60.0


# =============== 3. POLICIES ===============
def fixed_policy(sec):
    a = INTERVALS.index(sec)
    return lambda s, raw: a


def make_rules(motion_trigger=None, low_sim=None, short=1.0, long_=5.0):
    """Rule-based baseline. Thresholds default to the module globals."""
    sh, lg = INTERVALS.index(short), INTERVALS.index(long_)

    def pol(s, raw):
        mt = MOTION_TRIGGER if motion_trigger is None else motion_trigger
        ls = LOW_SIM if low_sim is None else low_sim
        mean_s = float(np.mean(raw["sims"])) if raw["sims"] else None
        low = (mean_s < ls) if mean_s is not None else True
        if raw["n"] == 0 and raw["motion"] < mt:
            return lg
        if raw["n"] > raw["prev_n"] or raw["motion"] >= mt or low:
            return sh
        return lg
    return pol


rules_policy = make_rules()


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, len(INTERVALS)))

    def forward(self, x):
        return self.net(x)


def rl_policy(path):
    q = QNet()
    q.load_state_dict(torch.load(path, map_location="cpu"))
    q.eval()

    def pol(s, raw):
        with torch.no_grad():
            return int(q(torch.from_numpy(s)).argmax())
    return pol


# =============== 4. TRAIN ===============
def train(caches, episodes, out, seed=0, verbose=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = Env(caches, seed=seed)
    q, tgt = QNet(), QNet()
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=LR)
    buf = collections.deque(maxlen=BUF)
    A, total, rets = len(INTERVALS), 0, []

    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        s, done, R = env.reset(), False, 0.0
        while not done:
            if random.random() < eps:
                a = random.randrange(A)
            else:
                with torch.no_grad():
                    a = int(q(torch.from_numpy(s)).argmax())
            s2, r, done = env.step(a)
            buf.append((s, a, r, s2, float(done)))
            s, R, total = s2, R + r, total + 1

            if len(buf) >= 1000 and total % 4 == 0:
                b = random.sample(buf, BATCH)
                S = torch.from_numpy(np.stack([x[0] for x in b]))
                Aa = torch.tensor([x[1] for x in b])
                Rr = torch.tensor([x[2] for x in b], dtype=torch.float32)
                S2 = torch.from_numpy(np.stack([x[3] for x in b]))
                D = torch.tensor([x[4] for x in b])
                with torch.no_grad():
                    a2 = q(S2).argmax(1, keepdim=True)
                    y = Rr + GAMMA * (1 - D) * tgt(S2).gather(1, a2).squeeze(1)
                pred = q(S).gather(1, Aa.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y)
                opt.zero_grad(); loss.backward(); opt.step()
            if total % 500 == 0:
                tgt.load_state_dict(q.state_dict())

        rets.append(R)
        if verbose and (ep + 1) % 100 == 0:
            print(f"[seed {seed}] ep {ep + 1}/{episodes}  eps={eps:.2f}  "
                  f"mean_return(last100)={np.mean(rets[-100:]):.2f}")

    torch.save(q.state_dict(), out)
    print(f"saved policy -> {out}")


def seed_paths(out, n):
    return [out if s == 0 else out.replace(".pt", f"_s{s}.pt") for s in range(n)]


# =============== 5. EVALUATION ===============
def run_policy(caches, pol):
    env = Env(caches)
    rows = []
    for c in caches:
        s, done = env.reset(cache=c, full=True), False
        while not done:
            s, _, done = env.step(pol(s, env.raw))
        rows.append(env.metrics() + (len(env.oracle),))
    a = np.array(rows, dtype=float)
    return {"recall": a[:, 0].mean(), "delay": float(np.nanmean(a[:, 1])) if not np.all(np.isnan(a[:, 1])) else float("nan"),
            "ninf": a[:, 2].mean(), "rate": a[:, 3].mean(), "oracle": int(a[:, 4].mean())}


def print_table(rows):
    print(f"\n{'method':<16} {'recall':>7} {'delay(s)':>9} {'#infer':>7} {'infer/min':>10}")
    for name, r in rows.items():
        print(f"{name:<16} {r['recall']:7.2f} {r['delay']:9.2f} {r['ninf']:7.0f} {r['rate']:10.1f}")


def evaluate(caches, policies):
    rows = {name: run_policy(caches, pol) for name, pol in policies.items()}
    print_table(rows)
    first = next(iter(rows.values()))
    print(f"\n(people in oracle for this split: {first['oracle']}. "
          f"If this is 0 or 1, recall cannot tell methods apart.)")
    return rows


def tune_rules(train_caches):
    """Grid-search rules thresholds on the TRAIN split only."""
    ref = run_policy(train_caches, fixed_policy(1.0))
    results = []
    print("\nTuning rules baseline on TRAIN split:")
    print(f"{'motion':>7} {'low_sim':>8} {'recall':>7} {'delay':>7} {'infer/min':>10}")
    for mt in RULE_GRID_MOTION:
        for ls in RULE_GRID_LOWSIM:
            r = run_policy(train_caches, make_rules(mt, ls))
            results.append((mt, ls, r))
            print(f"{mt:7.1f} {ls:8.2f} {r['recall']:7.2f} {r['delay']:7.2f} {r['rate']:10.1f}")
    best_recall = max(r["recall"] for _, _, r in results)
    ok = [x for x in results if x[2]["recall"] >= best_recall - 1e-9
          and (np.isnan(ref["delay"]) or x[2]["delay"] <= ref["delay"] + 1.0)]
    pool = ok or [x for x in results if x[2]["recall"] >= best_recall - 1e-9]
    mt, ls, _ = min(pool, key=lambda x: x[2]["rate"])
    return mt, ls


def load_caches(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        with open(p, "rb") as f:
            out.append(pickle.load(f))
    if not out:
        raise SystemExit(f"No caches match {pattern}")
    return out


def split(caches):
    if len(caches) >= 3:
        k = max(1, len(caches) // 5)
        return caches[:-k], caches[-k:]
    c = caches[0]
    cut = int(0.7 * len(c["steps"]))
    return [{**c, "steps": c["steps"][:cut]}], [{**c, "steps": c["steps"][cut:]}]


def final_report(tr, te, policy_path, seeds):
    mt, ls = tune_rules(tr)
    print(f"\n=> tuned rules: motion_trigger={mt}, low_sim={ls} (chosen on TRAIN)")
    pols = {"fixed_1s": fixed_policy(1.0), "fixed_5s": fixed_policy(5.0),
            "rules(default)": rules_policy, "rules(tuned)": make_rules(mt, ls)}
    paths = [p for p in seed_paths(policy_path, seeds) if os.path.isfile(p)]
    if paths:
        pols["RL"] = rl_policy(paths[0])
    print("\n===== TEST SPLIT RESULTS =====")
    evaluate(te, pols)
    if len(paths) > 1:
        rs = [run_policy(te, rl_policy(p)) for p in paths]
        print(f"\nRL over {len(rs)} seeds (mean +- std):")
        for k, label in (("recall", "recall"), ("delay", "delay(s)"), ("ninf", "#infer"), ("rate", "infer/min")):
            v = [r[k] for r in rs]
            print(f"  {label:<10} {np.nanmean(v):7.2f} +- {np.nanstd(v):.2f}")
    return mt, ls


# =============== 6. PARETO SWEEP ===============
def set_lambda(v):
    global LAMBDA_COST
    LAMBDA_COST = v


def pareto(tr, te, lambdas, episodes, prefix="pareto"):
    import matplotlib.pyplot as plt
    orig = LAMBDA_COST
    mt, ls = tune_rules(tr)
    pts = {}
    for lam in lambdas:
        set_lambda(lam)
        path = f"{prefix}_lam{lam}.pt"
        train(tr, episodes, path, seed=0, verbose=False)
        pts[f"RL lam={lam}"] = run_policy(te, rl_policy(path))
    set_lambda(orig)
    pts["fixed_1s"] = run_policy(te, fixed_policy(1.0))
    pts["fixed_5s"] = run_policy(te, fixed_policy(5.0))
    pts["rules(tuned)"] = run_policy(te, make_rules(mt, ls))
    print_table(pts)

    with open(f"{prefix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "recall", "delay_s", "infer_per_min"])
        for k, r in pts.items():
            w.writerow([k, f"{r['recall']:.3f}", f"{r['delay']:.3f}", f"{r['rate']:.2f}"])

    plt.figure(figsize=(7, 5))
    for k, r in pts.items():
        mk = "o" if k.startswith("RL") else "s"
        plt.scatter(r["rate"], r["delay"], marker=mk, s=70)
        plt.annotate(k, (r["rate"], r["delay"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("Inferences per minute (compute)")
    plt.ylabel("Mean detection delay (s)")
    plt.title("Compute vs. delay trade-off (lower-left is better)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{prefix}.png", dpi=150)
    print(f"saved {prefix}.png and {prefix}.csv")


# =============== CLI ===============
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cache")
    c.add_argument("--video", required=True); c.add_argument("--out", required=True)

    t = sub.add_parser("train")
    t.add_argument("--caches", required=True); t.add_argument("--episodes", type=int, default=2000)
    t.add_argument("--out", default="policy.pt"); t.add_argument("--seeds", type=int, default=1)

    e = sub.add_parser("eval")
    e.add_argument("--caches", required=True); e.add_argument("--policy", default="policy.pt")
    e.add_argument("--seeds", type=int, default=1)

    p = sub.add_parser("pareto")
    p.add_argument("--caches", required=True); p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.2])

    a = ap.parse_args()

    if a.cmd == "cache":
        build_cache(a.video, a.out)
    elif a.cmd == "train":
        tr, te = split(load_caches(a.caches))
        for sd, path in enumerate(seed_paths(a.out, a.seeds)):
            train(tr, a.episodes, path, seed=sd)
        final_report(tr, te, a.out, a.seeds)
    elif a.cmd == "eval":
        tr, te = split(load_caches(a.caches))
        final_report(tr, te, a.policy, a.seeds)
    else:
        tr, te = split(load_caches(a.caches))
        pareto(tr, te, a.lambdas, a.episodes)
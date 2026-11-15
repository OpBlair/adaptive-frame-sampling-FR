"""
RL-based adaptive sampling for face-recognition attendance.

Pipeline:
  1) cache : run YOLOv8-face + FaceNet once every GRID seconds and store results
  2) train : Double DQN learns to choose the NEXT sampling interval on the cache
  3) eval  : compare RL vs fixed_1s / fixed_5s / rules on held-out data

Usage:
  python rl_sampling.py cache --video video1.mov --out cache/v1.pkl
  python rl_sampling.py cache --video video2.mov --out cache/v2.pkl   (more videos = better)
  python rl_sampling.py train --caches "cache/*.pkl" --episodes 2000 --out policy.pt
  python rl_sampling.py eval  --caches "cache/*.pkl" --policy policy.pt

Place this file next to baseline_rules.py (cache step reuses its resolve_paths/load_gallery).
"""

import argparse
import collections
import glob
import os
import pickle
import random

import cv2
import numpy as np
import torch
import torch.nn as nn

# ---------------- config ----------------
GRID = 0.5                                  # cache resolution (s)
INTERVALS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]  # action space (multiples of GRID)
K_HITS = 3
MATCH_THRESHOLD = 0.65
LOW_SIM = 0.70
MOTION_TRIGGER = 8.0       # on 160x90 gray, diff vs frame GRID seconds earlier (tune!)
STATE_DIM = 9

# reward weights
NEW_REW = 1.0              # per newly marked present
LAMBDA_COST = 0.05         # per inference
MU_LAT = 0.02              # per second of waiting per partially-confirmed person
MISS_PEN = 3.0             # per oracle person never marked

# DQN
GAMMA, LR, BATCH, BUF = 0.95, 1e-3, 64, 50000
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
    return best  # at most one hit per person per sample


def oracle_attendance(steps, offset=0):
    """Reference: same k-hit rule applied on every grid step (densest sampling)."""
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
        r = -MU_LAT * dt * self.partial          # latency cost while people are pending
        self.last_int = dt
        self.i += int(round(dt / GRID))
        if self.i >= self.end:
            missed = [n for n in self.oracle if n not in self.present]
            r -= MISS_PEN * len(missed)
            return self.state, r, True
        r -= LAMBDA_COST                          # compute cost of one inference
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


def rules_policy(s, raw):
    """Re-implementation of baseline_rules.choose_interval (short=1s, long=5s)."""
    short, long_ = INTERVALS.index(1.0), INTERVALS.index(5.0)
    mean_s = float(np.mean(raw["sims"])) if raw["sims"] else None
    low = (mean_s < LOW_SIM) if mean_s is not None else True
    if raw["n"] == 0 and raw["motion"] < MOTION_TRIGGER:
        return long_
    if raw["n"] > raw["prev_n"] or raw["motion"] >= MOTION_TRIGGER or low:
        return short
    return long_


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
def train(caches, episodes, out, seed=0):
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
                with torch.no_grad():                       # Double DQN target
                    a2 = q(S2).argmax(1, keepdim=True)
                    y = Rr + GAMMA * (1 - D) * tgt(S2).gather(1, a2).squeeze(1)
                pred = q(S).gather(1, Aa.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y)
                opt.zero_grad(); loss.backward(); opt.step()
            if total % 500 == 0:
                tgt.load_state_dict(q.state_dict())

        rets.append(R)
        if (ep + 1) % 100 == 0:
            print(f"ep {ep + 1}/{episodes}  eps={eps:.2f}  mean_return(last100)={np.mean(rets[-100:]):.2f}")

    torch.save(q.state_dict(), out)
    print(f"saved policy -> {out}")


# =============== 5. EVAL ===============
def evaluate(test_caches, policies):
    env = Env(test_caches)
    print(f"\n{'method':<10} {'recall':>7} {'delay(s)':>9} {'#infer':>7} {'infer/min':>10}")
    for name, pol in policies.items():
        rec, dly, ninf, rate = [], [], [], []
        for c in test_caches:
            s, done = env.reset(cache=c, full=True), False
            while not done:
                s, _, done = env.step(pol(s, env.raw))
            r, d, n, pm = env.metrics()
            rec.append(r); dly.append(d); ninf.append(n); rate.append(pm)
        print(f"{name:<10} {np.mean(rec):7.2f} {np.nanmean(dly):9.2f} {np.mean(ninf):7.0f} {np.mean(rate):10.1f}")


def load_caches(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        with open(p, "rb") as f:
            out.append(pickle.load(f))
    if not out:
        raise SystemExit(f"No caches match {pattern}")
    return out


def split(caches):
    if len(caches) >= 3:                       # split by video (best)
        k = max(1, len(caches) // 5)
        return caches[:-k], caches[-k:]
    c = caches[0]                              # single video: split by time
    cut = int(0.7 * len(c["steps"]))
    return [{**c, "steps": c["steps"][:cut]}], [{**c, "steps": c["steps"][cut:]}]


def all_policies(path):
    p = {"fixed_1s": fixed_policy(1.0), "fixed_5s": fixed_policy(5.0), "rules": rules_policy}
    if path and os.path.isfile(path):
        p["RL"] = rl_policy(path)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache"); c.add_argument("--video", required=True); c.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--caches", required=True)
    t.add_argument("--episodes", type=int, default=2000); t.add_argument("--out", default="policy.pt")
    e = sub.add_parser("eval"); e.add_argument("--caches", required=True); e.add_argument("--policy", default="policy.pt")
    a = ap.parse_args()

    if a.cmd == "cache":
        build_cache(a.video, a.out)
    elif a.cmd == "train":
        tr, te = split(load_caches(a.caches))
        train(tr, a.episodes, a.out)
        evaluate(te, all_policies(a.out))
    else:
        _, te = split(load_caches(a.caches))
        evaluate(te, all_policies(a.policy))
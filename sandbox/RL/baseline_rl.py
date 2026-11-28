"""
Live demo: the trained RL policy chooses when to sample.

Same pipeline as the baselines (YOLOv8-face + FaceNet + cosine match + k-hit rule),
but the next sampling interval comes from the trained Double DQN (policy.pt).
Scheduling uses VIDEO time (like the simulator), so behaviour does not depend on CPU speed.

Run from sandbox/RL (needs the NEW main.py, policy.pt and video.mov in this folder):
    python baseline_rl.py
    python baseline_rl.py --video video.mov --policy policy.pt

Keys: q = quit, space = pause/resume
"""

import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

import main as rl                                   # adds ../baselines to sys.path
from baseline_rules import resolve_paths, load_gallery

INFER_W, INFER_H = 960, 540
YOLO_CONF = 0.5
PLAYBACK_SPEED = 1.0
HERE = os.path.dirname(os.path.abspath(__file__))


def draw_strip(img, vt, duration, sample_t, present_t):
    """Bottom timeline: ticks = samples, green marks = people marked present."""
    h, w = img.shape[:2]
    y0 = h - 36
    cv2.rectangle(img, (0, y0), (w, h), (30, 30, 30), -1)
    for t in sample_t:
        x = int(t / duration * (w - 1))
        cv2.line(img, (x, y0 + 8), (x, h - 8), (200, 200, 200), 1)
    for t in present_t:
        x = int(t / duration * (w - 1))
        cv2.drawMarker(img, (x, y0 + 4), (0, 220, 0), cv2.MARKER_TRIANGLE_DOWN, 12, 2)
    cx = int(min(vt / duration, 1.0) * (w - 1))
    cv2.line(img, (cx, y0), (cx, h), (0, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.join(HERE, "video.mov"))
    ap.add_argument("--policy", default=os.path.join(HERE, "policy.pt"))
    args = ap.parse_args()

    device = torch.device("cpu")
    _, _, model_path, default_video, db_path, _ = resolve_paths()
    video = args.video if os.path.isfile(args.video) else default_video
    if not os.path.isfile(args.policy):
        raise SystemExit(f"Policy not found: {args.policy} (train first)")
    print(f"video:  {video}\npolicy: {args.policy}\nmodel:  {model_path}\ngallery: {db_path}")

    policy = rl.rl_policy(args.policy)
    model = YOLO(model_path)
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((160, 160)), transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)])
    names, emb = load_gallery(db_path, device)
    if emb is None:
        raise SystemExit("Empty gallery")
    gallery_n = len(set(names))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = max(cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps, 1.0)
    delay_ms = max(1, int(round(1000.0 / (fps * PLAYBACK_SPEED))))

    hits, present = {}, {}
    last_det = []                       # [(x1, y1, x2, y2, label, sim)]
    hist = deque()                      # (video_time, small gray frame)
    sample_t, present_t = [], []
    prev_n, t_new, last_int, next_t = 0, 0.0, 1.0, 0.0
    frames, paused = 0, False

    log_path = os.path.join(HERE, "log_rl.csv")
    with open(log_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wall_time", "video_time", "mode", "event", "name",
                     "similarity", "interval_chosen"])
        print("Running... q = quit, space = pause")
        while True:
            t_loop = time.time()
            ret, frame = cap.read()
            if not ret:
                break
            vt = frames / fps
            frames += 1
            fr = cv2.resize(frame, (INFER_W, INFER_H))
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90))
            hist.append((vt, small))
            while hist and hist[0][0] < vt - 1.0:
                hist.popleft()

            ran = False
            if vt >= next_t:
                ran = True
                # motion vs the frame ~GRID seconds earlier (same definition as the cache)
                motion = 0.0
                if vt >= rl.GRID:
                    tgt = vt - rl.GRID
                    _, ref = min(hist, key=lambda x: abs(x[0] - tgt))
                    motion = float(np.mean(cv2.absdiff(ref, small)))

                dets, last_det = [], []
                for res in model.predict(source=fr, conf=YOLO_CONF, verbose=False):
                    if res.boxes is None:
                        continue
                    for b in res.boxes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(INFER_W - 1, x2), min(INFER_H - 1, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        try:
                            with torch.no_grad():
                                e = facenet(tf(Image.fromarray(rgb[y1:y2, x1:x2])).unsqueeze(0)).numpy()[0]
                            e /= (np.linalg.norm(e) + 1e-8)
                            s = emb @ e
                            j = int(np.argmax(s))
                            dets.append((names[j], float(s[j])))
                            lab = names[j] if s[j] >= rl.MATCH_THRESHOLD else "Unknown"
                            last_det.append((x1, y1, x2, y2, lab, float(s[j])))
                        except Exception as ex:
                            print("embed error:", ex)

                for name, sim in rl.matched_names(dets).items():
                    hits[name] = hits.get(name, 0) + 1
                    if hits[name] >= rl.K_HITS and name not in present:
                        present[name] = vt
                        present_t.append(vt)
                        t_new = vt
                        wr.writerow([datetime.now().isoformat(timespec="seconds"), f"{vt:.2f}",
                                     "rl", "PRESENT", name, f"{sim:.3f}", ""])
                        f.flush()
                        print(f"[PRESENT] {name} at t={vt:.1f}s")

                sims = [d[1] for d in dets]
                partial = sum(1 for n, h in hits.items() if n not in present and 0 < h < rl.K_HITS)
                state = rl.build_state(len(dets), prev_n, sims, motion, partial,
                                       len(present), gallery_n, vt - t_new, last_int)
                a = policy(state, None)
                last_int = rl.INTERVALS[a]
                next_t = vt + last_int
                prev_n = len(dets)
                sample_t.append(vt)
                wr.writerow([datetime.now().isoformat(timespec="seconds"), f"{vt:.2f}",
                             "rl", "SAMPLE", "", f"{np.mean(sims) if sims else 0:.3f}", f"{last_int:.1f}"])
                f.flush()

            for x1, y1, x2, y2, lab, sim in last_det:
                col = (0, 255, 0) if lab != "Unknown" else (0, 0, 255)
                cv2.rectangle(fr, (x1, y1), (x2, y2), col, 2)
                cv2.putText(fr, f"{lab} {sim:.2f}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            cv2.putText(fr, f"RL policy | samples={len(sample_t)} | present={len(present)} | t={vt:.0f}s",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(fr, f"interval chosen: {last_int:.1f}s   next sample in {max(0.0, next_t - vt):.1f}s"
                        + ("   [SAMPLED]" if ran else ""),
                        (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if ran else (200, 200, 200), 2)
            draw_strip(fr, vt, duration, sample_t, present_t)
            cv2.imshow("RL adaptive sampling (demo)", fr)

            delay = max(1, int(delay_ms - (time.time() - t_loop) * 1000.0))
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                while cv2.waitKey(50) & 0xFF != ord(" "):
                    pass

    cap.release()
    cv2.destroyAllWindows()
    mins = max(frames / fps / 60.0, 1e-6)
    print("---- SUMMARY ----")
    print(f"Mode:             rl")
    print(f"Video time:       {frames / fps:.1f}s")
    print(f"Samples:          {len(sample_t)}  ({len(sample_t) / mins:.1f} per min)")
    print(f"Unique present:   {len(present)} -> {sorted(present)}")
    print(f"Log:              {log_path}")


if __name__ == "__main__":
    main()
"""
Live CAMERA demo: the trained RL policy chooses when to run recognition.

Same pipeline and same state/action as training (YOLOv8-face + FaceNet + cosine match
+ k-hit rule), but frames come from a webcam and time is the wall clock.

Run from sandbox/RL (needs the NEW main.py and policy.pt in this folder):
    python baseline_rl_cam.py                    # default webcam (index 0)
    python baseline_rl_cam.py --camera 1         # another webcam
    python baseline_rl_cam.py --camera rtsp://user:pass@ip/stream

Keys: q = quit, r = reset attendance (hits + present), space = pause

PRIVACY: nothing is saved except log_rl_cam.csv (names + times). No video is recorded.
Only run this on consenting, enrolled volunteers.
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

INFER_W = 960
YOLO_CONF = 0.5
WINDOW_S = 120.0                                    # timeline strip shows the last 2 minutes
HERE = os.path.dirname(os.path.abspath(__file__))


def draw_strip(img, now, sample_t, present_t):
    h, w = img.shape[:2]
    y0 = h - 36
    cv2.rectangle(img, (0, y0), (w, h), (30, 30, 30), -1)
    lo = now - WINDOW_S
    for t in sample_t:
        if t >= lo:
            x = int((t - lo) / WINDOW_S * (w - 1))
            cv2.line(img, (x, y0 + 8), (x, h - 8), (200, 200, 200), 1)
    for t in present_t:
        if t >= lo:
            x = int((t - lo) / WINDOW_S * (w - 1))
            cv2.drawMarker(img, (x, y0 + 4), (0, 220, 0), cv2.MARKER_TRIANGLE_DOWN, 12, 2)
    cv2.line(img, (w - 2, y0), (w - 2, h), (0, 255, 255), 2)
    cv2.putText(img, "last 2 min", (8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="0", help="webcam index, file path or stream URL")
    ap.add_argument("--policy", default=os.path.join(HERE, "policy.pt"))
    ap.add_argument("--hold", type=float, default=1.0,
                    help="seconds a sampled box stays on screen before it is cleared")
    args = ap.parse_args()
    if not os.path.isfile(args.policy) and os.path.isfile(os.path.join(HERE, args.policy)):
        args.policy = os.path.join(HERE, args.policy)
    if not os.path.isfile(args.policy):
        raise SystemExit(f"Policy not found: {args.policy}")

    device = torch.device("cpu")
    _, _, model_path, _, db_path, _ = resolve_paths()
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

    src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)             # avoid stale buffered frames
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera: {args.camera}")
    print(f"camera: {args.camera} | policy: {args.policy} | gallery identities: {gallery_n}")

    hits, present = {}, {}
    last_det = []
    det_time = -1e9
    hist = deque()
    sample_t, present_t = [], []
    prev_n, t_new, last_int, next_t = 0, 0.0, 1.0, 0.0
    t0, paused = None, False

    log_path = os.path.join(HERE, "log_rl_cam.csv")
    with open(log_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wall_time", "elapsed_s", "event", "name", "similarity", "interval_chosen"])
        print("Running... q = quit, r = reset attendance, space = pause")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed; stopping.")
                break
            if t0 is None:
                t0 = time.time()
            now = time.time() - t0

            h0, w0 = frame.shape[:2]
            fr = cv2.resize(frame, (INFER_W, int(round(h0 * INFER_W / w0))))
            H, W = fr.shape[:2]
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90))
            hist.append((now, small))
            while hist and hist[0][0] < now - 1.5:
                hist.popleft()

            ran = False
            if now >= next_t:
                ran = True
                motion = 0.0
                if now >= rl.GRID and len(hist) > 1:
                    tgt = now - rl.GRID
                    _, ref = min(hist, key=lambda x: abs(x[0] - tgt))
                    motion = float(np.mean(cv2.absdiff(ref, small)))

                dets, last_det = [], []
                det_time = now
                for res in model.predict(source=fr, conf=YOLO_CONF, verbose=False):
                    if res.boxes is None:
                        continue
                    for b in res.boxes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(W - 1, x2), min(H - 1, y2)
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
                        present[name] = now
                        present_t.append(now)
                        t_new = now
                        wr.writerow([datetime.now().isoformat(timespec="seconds"),
                                     f"{now:.2f}", "PRESENT", name, f"{sim:.3f}", ""])
                        f.flush()
                        print(f"[PRESENT] {name} at t={now:.1f}s")

                sims = [d[1] for d in dets]
                partial = sum(1 for n, h in hits.items() if n not in present and 0 < h < rl.K_HITS)
                state = rl.build_state(len(dets), prev_n, sims, motion, partial,
                                       len(present), gallery_n, now - t_new, last_int)
                last_int = rl.INTERVALS[policy(state, None)]
                # inference itself takes time; never schedule the next sample in the past
                next_t = max(now + last_int, time.time() - t0)
                prev_n = len(dets)
                sample_t.append(now)
                wr.writerow([datetime.now().isoformat(timespec="seconds"), f"{now:.2f}",
                             "SAMPLE", "", f"{np.mean(sims) if sims else 0:.3f}", f"{last_int:.1f}"])
                f.flush()

            for x1, y1, x2, y2, lab, sim in (last_det if now - det_time <= args.hold else []):
                col = (0, 255, 0) if lab != "Unknown" else (0, 0, 255)
                cv2.rectangle(fr, (x1, y1), (x2, y2), col, 2)
                cv2.putText(fr, f"{lab} {sim:.2f}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            cv2.putText(fr, f"RL LIVE | samples={len(sample_t)} | present={len(present)} | t={now:.0f}s",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(fr, f"interval chosen: {last_int:.1f}s   next sample in {max(0.0, next_t - now):.1f}s"
                        + ("   [SAMPLED]" if ran else ""),
                        (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if ran else (200, 200, 200), 2)
            draw_strip(fr, now, sample_t, present_t)
            cv2.imshow("RL adaptive sampling - live camera", fr)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                hits.clear(); present.clear(); present_t.clear()
                t_new = time.time() - t0
                print("attendance reset")
            if key == ord(" "):
                while cv2.waitKey(50) & 0xFF != ord(" "):
                    pass
                next_t = max(next_t, time.time() - t0)      # don't fire a burst after pausing

    cap.release()
    cv2.destroyAllWindows()
    el = (time.time() - t0) if t0 else 0.0
    print("---- SUMMARY ----")
    print(f"Elapsed:        {el:.1f}s")
    print(f"Samples:        {len(sample_t)}  ({len(sample_t) / max(el / 60.0, 1e-6):.1f} per min)")
    print(f"Unique present: {len(present)} -> {sorted(present)}")
    print(f"Log:            {log_path}")


if __name__ == "__main__":
    main()
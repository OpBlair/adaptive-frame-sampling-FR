"""
Baseline 3: Rule-based adaptive sampling.
Short interval when scene is busy; long interval when stable.
Shared pipeline: YOLOv8-face + FaceNet + cosine match + k-hit attendance.
"""

"""
Baseline 3: Rule-based adaptive sampling.
Boxes persist between samples; video plays near realtime.
"""

import cv2
import os
import pickle
import csv
import time
from datetime import datetime

import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

MODE = "rules"
INTERVAL_SHORT = 1.0
INTERVAL_LONG = 5.0
K_HITS = 3
MATCH_THRESHOLD = 0.65
LOW_SIM_THRESHOLD = 0.70
INFER_W, INFER_H = 960, 540
YOLO_CONF = 0.5
MOTION_TRIGGER = 12.0
PLAYBACK_SPEED = 1.0


def resolve_paths():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    found = False
    for _ in range(8):
        if os.path.isfile(os.path.join(project_root, "models", "yolov8n-face.pt")):
            found = True
            break
        parent = os.path.dirname(project_root)
        if parent == project_root:
            break
        project_root = parent
    if not found:
        project_root = os.path.dirname(os.path.dirname(script_dir))

    model_path = os.path.join(project_root, "models", "yolov8n-face.pt")
    db_path = os.path.join(project_root, "trained_faces_facenet.pkl")
    video_path = os.path.join(script_dir, "video.mov")

    if not os.path.isfile(model_path):
        for alt in (
            os.path.join(script_dir, "yolov8n-face.pt"),
            os.path.join(os.path.dirname(script_dir), "models", "yolov8n-face.pt"),
        ):
            if os.path.isfile(alt):
                model_path = alt
                break

    if not os.path.isfile(video_path):
        for name in ("video.mov", "video.mp4"):
            for base in (script_dir, os.path.dirname(script_dir), project_root):
                p = os.path.join(base, name)
                if os.path.isfile(p):
                    video_path = p
                    break
            else:
                continue
            break

    if not os.path.isfile(db_path):
        for alt in (
            os.path.join(script_dir, "trained_faces_facenet.pkl"),
            os.path.join(os.path.dirname(script_dir), "trained_faces_facenet.pkl"),
        ):
            if os.path.isfile(alt):
                db_path = alt
                break

    log_path = os.path.join(script_dir, f"log_{MODE}.csv")
    return script_dir, project_root, model_path, video_path, db_path, log_path


def load_gallery(db_path, device):
    database = {}
    if os.path.exists(db_path):
        with open(db_path, "rb") as f:
            database = pickle.load(f)
    else:
        print(f"[WARNING] Gallery not found: {db_path}")

    names, embeds = [], []
    for name, encs in database.items():
        for e in encs:
            names.append(name)
            embeds.append(np.asarray(e, dtype=np.float32))

    if not embeds:
        return names, None

    emb = np.stack(embeds, axis=0)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return names, emb


def motion_score(prev_gray, gray):
    if prev_gray is None:
        return 999.0
    return float(np.mean(cv2.absdiff(prev_gray, gray)))


def choose_interval(n_faces, mean_sim, motion, prev_n_faces):
    new_faces = n_faces > prev_n_faces
    low_conf = mean_sim < LOW_SIM_THRESHOLD if mean_sim is not None else True
    if n_faces == 0 and motion < MOTION_TRIGGER:
        return INTERVAL_LONG, "empty_stable"
    if new_faces or motion >= MOTION_TRIGGER or low_conf:
        return INTERVAL_SHORT, "busy"
    return INTERVAL_LONG, "stable"


def main():
    device = torch.device("cpu")
    script_dir, project_root, model_path, video_path, db_path, log_path = resolve_paths()

    print(f"project_root: {project_root}")
    print(f"model:        {model_path}")
    print(f"video:        {video_path}")
    print(f"gallery:      {db_path}")
    print(f"MODE={MODE} short={INTERVAL_SHORT}s long={INTERVAL_LONG}s k={K_HITS}")

    model = YOLO(model_path)
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    transform = transforms.Compose(
        [
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    known_names, known_emb = load_gallery(db_path, device)
    print(f"Gallery identities: {len(set(known_names))}, embeddings: {len(known_names)}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    if not vid_fps or vid_fps < 1:
        vid_fps = 25.0
    frame_delay_ms = max(1, int(round(1000.0 / (vid_fps * PLAYBACK_SPEED))))
    print(f"Video FPS={vid_fps:.2f} | display delay={frame_delay_ms} ms")

    hit_counts = {}
    present = set()
    last_detections = []
    frames_read = 0
    frames_processed = 0
    next_t = 0.0
    t0 = time.time()
    prev_gray = None
    prev_n_faces = 0
    last_reason = "init"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "wall_time",
                "video_time",
                "mode",
                "event",
                "name",
                "similarity",
                "frames_processed",
                "interval",
                "reason",
            ]
        )

        print("Running... press q to quit")
        while True:
            loop_start = time.time()
            ret, frame = cap.read()
            if not ret:
                break
            frames_read += 1
            video_time = frames_read / vid_fps
            now = time.time() - t0

            frame_r = cv2.resize(frame, (INFER_W, INFER_H))
            h, w = frame_r.shape[:2]
            rgb = cv2.cvtColor(frame_r, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
            mot = motion_score(prev_gray, gray)
            prev_gray = gray

            ran_inference = False
            if now >= next_t:
                ran_inference = True
                frames_processed += 1
                last_detections = []

                results = model.predict(source=frame_r, conf=YOLO_CONF, verbose=False)
                n_faces = 0
                sims_this = []

                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        n_faces += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w - 1, x2), min(h - 1, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        name = "Unknown"
                        sim = 0.0
                        face_roi = rgb[y1:y2, x1:x2]
                        if face_roi.size > 0 and known_emb is not None:
                            try:
                                face_pil = Image.fromarray(face_roi)
                                tensor = transform(face_pil).unsqueeze(0).to(device)
                                with torch.no_grad():
                                    emb = facenet(tensor).cpu().numpy()[0]
                                emb = emb / (np.linalg.norm(emb) + 1e-8)
                                s = known_emb @ emb
                                idx = int(np.argmax(s))
                                sim = float(s[idx])
                                sims_this.append(sim)
                                if sim >= MATCH_THRESHOLD:
                                    name = known_names[idx]
                                    hit_counts[name] = hit_counts.get(name, 0) + 1
                                    if hit_counts[name] >= K_HITS and name not in present:
                                        present.add(name)
                                        writer.writerow(
                                            [
                                                datetime.now().isoformat(timespec="seconds"),
                                                f"{video_time:.2f}",
                                                MODE,
                                                "PRESENT",
                                                name,
                                                f"{sim:.3f}",
                                                frames_processed,
                                                "",
                                                last_reason,
                                            ]
                                        )
                                        f.flush()
                                        print(f"[PRESENT] {name} at t={video_time:.1f}s")
                            except Exception as ex:
                                print("embed error:", ex)

                        last_detections.append((x1, y1, x2, y2, name, sim))

                mean_sim = float(np.mean(sims_this)) if sims_this else 0.0
                interval, last_reason = choose_interval(
                    n_faces, mean_sim, mot, prev_n_faces
                )
                prev_n_faces = n_faces
                next_t = now + interval

                writer.writerow(
                    [
                        datetime.now().isoformat(timespec="seconds"),
                        f"{video_time:.2f}",
                        MODE,
                        "SAMPLE",
                        "",
                        f"{mean_sim:.3f}",
                        frames_processed,
                        f"{interval:.1f}",
                        last_reason,
                    ]
                )
                f.flush()

            for x1, y1, x2, y2, name, sim in last_detections:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame_r, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame_r,
                    f"{name} {sim:.2f}",
                    (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            status = (
                f"{MODE} | proc={frames_processed} read={frames_read} | "
                f"present={len(present)} | {last_reason}"
            )
            cv2.putText(
                frame_r, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
            )
            if not ran_inference:
                cv2.putText(
                    frame_r,
                    "HOLD (next sample soon)",
                    (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (180, 180, 180),
                    1,
                )

            cv2.imshow(f"Baseline {MODE}", frame_r)
            elapsed_ms = (time.time() - loop_start) * 1000.0
            delay = max(1, int(frame_delay_ms - elapsed_ms))
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    print("---- SUMMARY ----")
    print(f"Mode:              {MODE}")
    print(f"Frames read:       {frames_read}")
    print(f"Frames processed:  {frames_processed}")
    print(f"Unique present:    {len(present)} -> {sorted(present)}")
    print(f"Log:               {log_path}")


if __name__ == "__main__":
    main()

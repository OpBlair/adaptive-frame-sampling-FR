import cv2
import os
import pickle
import numpy as np
import time
import torch
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

def main():
    # Setup device (CPU-optimized for HP EliteBook 840 G2)
    device = torch.device('cpu')
    print("Running offline video evaluation on CPU at 960x540...")

    # Get script directory and project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Resolve paths
    model_path = os.path.join(project_root, 'models/yolov8n-face.pt')
    video_path = os.path.join(script_dir, 'video.mov')
    db_path = os.path.join(project_root, 'trained_faces_facenet.pkl')

    # Load YOLO face detection model
    print(f"Loading YOLO model: {model_path}...")
    model = YOLO(model_path)

    # Load FaceNet model pretrained on VGGFace2
    print("Loading FaceNet (InceptionResnetV1)...")
    facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    # Preprocessing transform for FaceNet (160x160, normalized)
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Load face database
    database = {}
    if os.path.exists(db_path):
        print(f"Loading face database: {db_path}...")
        with open(db_path, "rb") as f:
            database = pickle.load(f)
    else:
        print(f"[WARNING] Database not found at {db_path}! Everyone will show as Unknown.")

    known_names = []
    known_embeddings = []
    for name, encs in database.items():
        for e in encs:
            known_names.append(name)
            known_embeddings.append(e)
    
    known_embeddings_np = np.array(known_embeddings) if known_embeddings else None

    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}.")
        return

    # Target smaller resolution for efficient CPU processing and display
    infer_width, infer_height = 960, 540

    print("Starting video processing... Press 'q' to exit.")

    prev_time = time.time()
    fps = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video stream reached.")
            break

        # 1. Resize the entire frame down right away
        frame_resized = cv2.resize(frame, (infer_width, infer_height))
        h, w, _ = frame_resized.shape

        rgb_frame = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        # 2. Run YOLO directly on the resized frame (No back-and-forth coordinate scaling needed!)
        results = model.predict(source=frame_resized, conf=0.5, verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence_yolo = float(box.conf[0])

                # Keep bounds safe within the 960x540 canvas
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                name = "Unknown"
                confidence_str = f" ({confidence_yolo:.2f})"

                if x2 > x1 and y2 > y1:
                    # Extract face crop directly from the resized RGB frame
                    face_roi = rgb_frame[y1:y2, x1:x2]
                    try:
                        if face_roi.size > 0:
                            face_pil = Image.fromarray(face_roi)
                            face_tensor = transform(face_pil).unsqueeze(0).to(device)

                            with torch.no_grad():
                                embedding = facenet(face_tensor).numpy()[0]

                            if known_embeddings_np is not None and len(known_embeddings_np) > 0:
                                # Cosine Similarity matching
                                embedding_norm = embedding / np.linalg.norm(embedding)
                                known_norms = known_embeddings_np / np.linalg.norm(known_embeddings_np, axis=1, keepdims=True)
                                similarities = np.dot(known_norms, embedding_norm)

                                best_match_idx = np.argmax(similarities)
                                best_similarity = similarities[best_match_idx]
                                confidence_pct = max(0.0, best_similarity * 100)

                                if best_similarity > 0.65:
                                    name = known_names[best_match_idx]
                                    confidence_str = f" ({confidence_pct:.1f}%)"
                                else:
                                    confidence_str = f" (Unknown, {confidence_pct:.1f}%)"
                    except Exception as ex:
                        print(f"Embedding error: {ex}")

                # Draw bounding box and label on the resized frame
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame_resized, f"{name}{confidence_str}", (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 3. Stable Smooth FPS Calculation
        current_time = time.time()
        time_diff = current_time - prev_time
        if time_diff > 0:
            instant_fps = 1.0 / time_diff
            fps = (fps * 0.9) + (instant_fps * 0.1) if fps > 0 else instant_fps
        prev_time = current_time

        # Display FPS overlay
        cv2.putText(frame_resized, f"FPS: {fps:.1f} (960x540 CPU)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Offline Video Recognition Benchmark', frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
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
    # Setup device (GPU if available, else CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Get script directory and project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Resolve paths
    model_path = os.path.join(project_root, 'models/yolov8n-face.pt')
    db_path = os.path.join(project_root, 'trained_faces_facenet.pkl') # Dedicated FaceNet database
    if not os.path.exists(db_path):
        db_path = os.path.join(project_root, 'trained_faces.pkl') # Fallback

    # Load YOLO face detection model
    print(f"Loading YOLO model: {model_path}...")
    yolo_model = YOLO(model_path)

    # Load FaceNet model pretrained on VGGFace2
    print("Loading FaceNet (InceptionResnetV1)...")
    facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    # Preprocessing transform for FaceNet (expects 160x160, normalized to [-1, 1])
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Load trained face database (.pkl)
    database = {}
    if os.path.exists(db_path):
        print(f"Loading face database: {db_path}...")
        with open(db_path, "rb") as f:
            database = pickle.load(f)
    else:
        print(f"[WARNING] Face database not found at {db_path}! Everyone will show as Unknown.")

    known_names = []
    known_embeddings = []
    for name, encs in database.items():
        for e in encs:
            known_names.append(name)
            known_embeddings.append(e)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream or camera.")
        return

    print("Starting video stream with YOLOv8 + FaceNet... Press 'q' to exit.")

    # FPS tracking variables
    prev_time = 0
    fps = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        # Run YOLOv8 for bounding boxes
        results = yolo_model.predict(source=frame, conf=0.5, verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence_yolo = float(box.conf[0])

                # Ensure box coordinates are inside frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                name = "Unknown"
                confidence_str = f" ({confidence_yolo:.2f})"

                if x2 > x1 and y2 > y1:
                    # Extract crop and pass through FaceNet
                    face_roi = rgb_frame[y1:y2, x1:x2]
                    try:
                        face_pil = Image.fromarray(face_roi)
                        face_tensor = transform(face_pil).unsqueeze(0).to(device)

                        with torch.no_grad():
                            embedding = facenet(face_tensor).cpu().numpy()[0]

                        if known_embeddings:
                            # Compute Cosine Similarity
                            known_embeddings_np = np.array(known_embeddings)
                            
                            embedding_norm = embedding / np.linalg.norm(embedding)
                            known_norms = known_embeddings_np / np.linalg.norm(known_embeddings_np, axis=1, keepdims=True)
                            similarities = np.dot(known_norms, embedding_norm)

                            best_match_idx = np.argmax(similarities)
                            best_similarity = similarities[best_match_idx]

                            # Cosine similarity threshold (0.60 to 0.70 is standard for FaceNet matching)
                            confidence_pct = max(0.0, best_similarity * 100)
                            
                            if best_similarity > 0.65:
                                name = known_names[best_match_idx]
                                confidence_str = f" ({confidence_pct:.1f}%)"
                            else:
                                confidence_str = f" (Unknown, {confidence_pct:.1f}%)"
                    except Exception as ex:
                        print(f"Embedding extraction error: {ex}")

                # Draw YOLO bounding box and label
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name}{confidence_str}", (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Calculate smooth rolling average FPS
        current_time = time.time()
        time_diff = current_time - prev_time
        if time_diff > 0:
            instant_fps = 1.0 / time_diff
            fps = (fps * 0.9) + (instant_fps * 0.1) if fps > 0 else instant_fps
        prev_time = current_time

        # Draw FPS overlay on the top-left or top-right corner
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('YOLOv8 + FaceNet Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
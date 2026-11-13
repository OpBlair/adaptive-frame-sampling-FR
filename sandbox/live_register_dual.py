import cv2
import os
import pickle
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO
import face_recognition
from facenet_pytorch import InceptionResnetV1

def main():
    name = input("Enter the name of the person to register: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Models
    model_path = os.path.join(project_root, 'models/yolov8n-face.pt')
    yolo_model = YOLO(model_path)
    
    print("Loading FaceNet model...")
    facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Database paths
    db_dlib_path = os.path.join(project_root, 'trained_faces_dlib.pkl')
    db_facenet_path = os.path.join(project_root, 'trained_faces_facenet.pkl')

    # Load existing databases if they exist
    dlib_db = {}
    if os.path.exists(db_dlib_path):
        with open(db_dlib_path, "rb") as f:
            dlib_db = pickle.load(f)

    facenet_db = {}
    if os.path.exists(db_facenet_path):
        with open(db_facenet_path, "rb") as f:
            facenet_db = pickle.load(f)

    if name not in dlib_db:
        dlib_db[name] = []
    if name not in facenet_db:
        facenet_db[name] = []

    cap = cv2.VideoCapture(0)
    print(f"\nRegistering images for '{name}'.")
    print("Look at the camera. Press 's' to capture a sample, and 'q' when finished (aim for 10-15 samples).")

    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        # Run YOLO to find face
        results = yolo_model.predict(source=frame, conf=0.5, verbose=False)
        face_box = None

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face_box = (x1, y1, x2, y2)
                
                # Draw preview box
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                break

        cv2.putText(display_frame, f"Captured: {count} | Press 's' to save, 'q' to quit", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow('Dual Registration', display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and face_box is not None:
            x1, y1, x2, y2 = face_box
            if x2 > x1 and y2 > y1:
                # 1. Extract Dlib (128-d) embedding
                face_location = [(y1, x2, y2, x1)]
                dlib_encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=face_location)

                # 2. Extract FaceNet (512-d) embedding
                face_roi = rgb_frame[y1:y2, x1:x2]
                try:
                    face_pil = Image.fromarray(face_roi)
                    face_tensor = transform(face_pil).unsqueeze(0).to(device)
                    with torch.no_grad():
                        facenet_embedding = facenet(face_tensor).cpu().numpy()[0]

                    if dlib_encodings:
                        dlib_db[name].append(dlib_encodings[0])
                        facenet_db[name].append(facenet_embedding)
                        count += 1
                        print(f"Successfully captured sample {count} for {name} (Both Dlib & FaceNet vectors saved).")
                    else:
                        print("Dlib failed to parse landmarks from this crop. Try adjusting angle/lighting.")
                except Exception as e:
                    print(f"Error extracting FaceNet embedding: {e}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save both databases
    with open(db_dlib_path, "wb") as f:
        pickle.dump(dlib_db, f)
    with open(db_facenet_path, "wb") as f:
        pickle.dump(facenet_db, f)

    print(f"\nRegistration complete! Saved {count} samples for '{name}'.")
    print(f"-> Dlib DB saved to: {db_dlib_path}")
    print(f"-> FaceNet DB saved to: {db_facenet_path}")

if __name__ == "__main__":
    main()
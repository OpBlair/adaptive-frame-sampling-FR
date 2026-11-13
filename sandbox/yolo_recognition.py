import cv2
import os
import pickle
import numpy as np
from ultralytics import YOLO
import face_recognition

def main():
    # Get script directory and project root directory for reliable paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Resolve paths relative to project root
    model_path = os.path.join(project_root, 'models/yolov8n-face.pt')
    db_path = os.path.join(project_root, 'trained_faces.pkl')
    if not os.path.exists(db_path):
        db_path = 'trained_faces.pkl'

    # Load the YOLO face detection model
    print(f"Loading model: {model_path}...")
    model = YOLO(model_path)

    # Load trained face database (.pkl) for recognition
    database = {}
    if os.path.exists(db_path):
        print(f"Loading face database: {db_path}...")
        with open(db_path, "rb") as f:
            database = pickle.load(f)
    else:
        print(f"[WARNING] Face database not found at {db_path}!")

    # Prepare known face encodings and names lists
    known_face_names = []
    known_face_encodings = []
    for name, encs in database.items():
        for e in encs:
            known_face_encodings.append(e)
            known_face_names.append(name)

    # Initialize webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open video stream or camera.")
        return

    print("Starting video stream at native resolution with YOLO boxes... Press 'q' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Convert frame to RGB for face_recognition
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run YOLOv8 for fast, accurate native bounding boxes
        results = model.predict(source=frame, conf=0.5, verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get YOLO bounding box coordinates (x1, y1, x2, y2)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence_yolo = float(box.conf[0])

                # Ensure coordinates are within frame bounds
                h, w, _ = frame.shape
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                name = "Unknown"
                confidence_str = f" ({confidence_yolo:.2f})"

                if x2 > x1 and y2 > y1:
                    # face_recognition expects locations as (top, right, bottom, left) -> (y1, x2, y2, x1)
                    face_location = [(y1, x2, y2, x1)]

                    # Pass YOLO's precise box into face_recognition for embedding & matching
                    encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=face_location)

                    if encodings and known_face_encodings:
                        face_encoding = encodings[0]
                        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.4)
                        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                        if len(face_distances) > 0:
                            best_match_index = np.argmin(face_distances)
                            best_distance = face_distances[best_match_index]

                            if matches[best_match_index]:
                                name = known_face_names[best_match_index]
                                fr_confidence = max(0.0, (1.0 - (best_distance / 0.4)) * 100)
                                confidence_str = f" ({name}, {fr_confidence:.1f}%)"
                            else:
                                fr_confidence = max(0.0, (1.0 - best_distance) * 100)
                                confidence_str = f" (Unknown, {fr_confidence:.1f}%)"

                # Draw YOLO bounding box and label
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, name + confidence_str, (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow('YOLOv8 + Face Recognition (Native)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
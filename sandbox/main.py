import cv2, os
from ultralytics import YOLO

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, '../models/model.pt')
    video_path = os.path.join(script_dir, 'video.mov')

    print(f"Loading model: {model_path}...")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video stream or camera.")
        return

    # Define your target smaller resolution
    infer_width, infer_height = 960, 540

    print("Starting video stream... Press 'q' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # 1. Resize frame for fast inference AND fast display
        frame_resized = cv2.resize(frame, (infer_width, infer_height))

        # 2. Perform inference on the small frame
        results = model.predict(source=frame_resized, conf=0.5, verbose=False)

        # 3. Process results directly on the small frame (no scaling math needed!)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])

                # Draw bounding box on the resized frame
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add label text
                label = f"Face: {confidence:.2f}"
                cv2.putText(
                    frame_resized, 
                    label, 
                    (x1, max(y1 - 10, 10)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 255, 0), 
                    2
                )

        # Display the smaller, lightweight frame
        cv2.imshow('YOLOv8 Face Detection', frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
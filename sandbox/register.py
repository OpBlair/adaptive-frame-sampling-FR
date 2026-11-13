import cv2
import pickle
import os
import sandbox.main_1 as main_1

def register_face(name, image_path):
    # Get the directory where this script lives (sandbox/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get the project root directory (adaptive-frame-sampling-FR/)
    project_root = os.path.dirname(script_dir)
    
    # Anchor the database path to the root or sandbox folder
    db_file = os.path.join(project_root, "trained_faces.pkl")
    
    if os.path.exists(db_file):
        with open(db_file, "rb") as f:
            database = pickle.load(f)
    else:
        database = {}

    # Anchor the image path safely to the project root
    abs_image_path = os.path.join(project_root, image_path)

    # 2. Load the image and encode it
    print(f"Encoding {name} from {abs_image_path}...")
    
    if not os.path.exists(abs_image_path):
        print(f"Error: Image file not found at {abs_image_path}")
        return

    image = main_1.load_image_file(abs_image_path)
    encodings = main_1.face_encodings(image)

    if len(encodings) == 0:
        print(f"Error: No face found in {image_path}")
        return

    # 3. Add to the database
    if name not in database:
        database[name] = []
    
    database[name].append(encodings[0])

    # 4. Save the updated database
    with open(db_file, "wb") as f:
        pickle.dump(database, f)

    print(f"Success! {name} has been registered/updated.")

# Usage:
if __name__ == "__main__":
    register_face("Blair", "known_faces/me.jpg")
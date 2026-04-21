import face_recognition
import numpy as np
import os

DB_PATH = "face_db"

def initialize_db():
    """Ensure face database directory exists"""
    if not os.path.exists(DB_PATH):
        os.makedirs(DB_PATH)

initialize_db()

def load_known_faces():
    """Load all known face encodings and names from database"""
    known_encodings, known_names = [], []
    for file in os.listdir(DB_PATH):
        if file.endswith(".npy"):
            known_encodings.append(np.load(os.path.join(DB_PATH, file)))
            known_names.append(file.replace(".npy", ""))
    return known_encodings, known_names

def recognize_face(face_encoding, known_encodings, known_names, tolerance=0.5):
    """
    Recognize a face encoding against known faces.
    Returns: (name, is_recognized) tuple
    - name: Matched name or "UNKNOWN"
    - is_recognized: Boolean indicating if face was recognized
    """
    if not known_encodings:
        return "UNKNOWN", False
    
    matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance)
    if True in matches:
        name = known_names[matches.index(True)]
        return name, True
    return "UNKNOWN", False

def add_face_embedding(name, face_encoding):
    """Save a new face embedding to the database"""
    if not name or face_encoding is None:
        return False
    
    filepath = os.path.join(DB_PATH, f"{name}.npy")
    np.save(filepath, face_encoding)
    return True

def get_face_info_text(name, is_recognized):
    """Format face recognition info for VLM context"""
    if is_recognized:
        return f"🟢 **Recognized Person**: {name}"
    else:
        return f"🔴 **Unknown Person**: Face detected but not in database"


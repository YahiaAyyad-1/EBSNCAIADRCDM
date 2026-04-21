import cv2
import face_recognition

# Initialize cascade classifier once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces(frame):
    """
    Detect faces in a frame and return their locations and encodings.
    
    Args:
        frame: OpenCV frame (BGR)
    
    Returns:
        face_locations: List of (top, right, bottom, left) tuples
        face_encodings: List of face encoding arrays
        num_faces: Number of faces detected
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    return face_locations, face_encodings, len(face_locations)

def draw_faces_on_frame(frame, face_locations, face_names_and_status):
    """
    Draw face rectangles and labels on frame for visualization.
    
    Args:
        frame: OpenCV frame (BGR)
        face_locations: List of (top, right, bottom, left) tuples
        face_names_and_status: List of (name, is_recognized) tuples
    
    Returns:
        frame: Modified frame with drawn boxes and labels
    """
    for (top, right, bottom, left), (name, is_recognized) in zip(face_locations, face_names_and_status):
        color = (0, 255, 0) if is_recognized else (0, 0, 255)  # Green if recognized, red if not
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame


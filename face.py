import cv2
import os
import time
from datetime import datetime

# Configuration
DATA_DIR = "emotion_dataset"  # Main dataset directory
IMAGE_SIZE = (48, 48)        # Image dimensions (width, height)
SAMPLE_DELAY = 0.5           # Delay between captures (seconds)
MIN_FACE_SIZE = (100, 100)   # Minimum face size to detect

# Emotion categories
EMOTIONS = {
    '1': 'happy',
    '2': 'sad',
    '3': 'angry',
    '4': 'surprised',
    '5': 'neutral',
    '6': 'fearful',
    '7': 'disgusted'
}

def setup_directories():
    """Create directories for each emotion if they don't exist"""
    os.makedirs(DATA_DIR, exist_ok=True)
    for emotion in EMOTIONS.values():
        os.makedirs(os.path.join(DATA_DIR, emotion), exist_ok=True)

def get_next_filename(emotion):
    """Generate the next filename for an emotion category"""
    emotion_dir = os.path.join(DATA_DIR, emotion)
    existing_files = [f for f in os.listdir(emotion_dir) if f.startswith(emotion)]
    return f"{emotion}_{len(existing_files) + 1}.jpg"

def main():
    setup_directories()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Load face detection classifier
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    current_emotion = None
    last_capture_time = 0
    collection_active = False
    
    print("\n=== Face Emotion Data Collection ===")
    print("Instructions:")
    print("1-7: Select emotion to collect")
    print("  s: Start/stop collecting for selected emotion")
    print("  q: Quit program")
    print("\nEmotion keys:")
    for key, emotion in EMOTIONS.items():
        print(f" {key}: {emotion.capitalize()}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Couldn't read frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=MIN_FACE_SIZE)
        
        # Process keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        # Set current emotion with number keys
        if chr(key) in EMOTIONS:
            current_emotion = EMOTIONS[chr(key)]
            collection_active = False
            print(f"\nSelected emotion: {current_emotion.capitalize()}")
        
        # Start/stop collection with 's'
        elif key == ord('s') and current_emotion:
            collection_active = not collection_active
            status = "STARTED" if collection_active else "PAUSED"
            print(f"{status} collecting for {current_emotion.capitalize()}")
        
        # Quit with 'q'
        elif key == ord('q'):
            break
        
        # Draw UI information on frame
        cv2.putText(frame, f"Emotion: {current_emotion.capitalize() if current_emotion else 'None'}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        status_color = (0, 255, 0) if collection_active else (0, 0, 255)
        cv2.putText(frame, f"Status: {'COLLECTING' if collection_active else 'PAUSED'}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, "Press 1-7: Select Emotion | s: Toggle Capture | q: Quit", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Process faces in frame
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Automatic capture when collection is active
            if collection_active and current_emotion and time.time() - last_capture_time > SAMPLE_DELAY:
                face_roi = gray[y:y+h, x:x+w]
                resized_face = cv2.resize(face_roi, IMAGE_SIZE)
                
                # Save image
                filename = os.path.join(DATA_DIR, current_emotion, get_next_filename(current_emotion))
                cv2.imwrite(filename, resized_face)
                print(f"Saved: {filename}")
                last_capture_time = time.time()
        
        cv2.imshow('Emotion Data Collector', frame)
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection complete. Images saved to:", os.path.abspath(DATA_DIR))

if __name__ == "__main__":
    main()
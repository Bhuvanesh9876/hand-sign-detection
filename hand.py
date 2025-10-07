import cv2
import os
import time
import mediapipe as mp
import numpy as np
import pickle

# Configuration
DATA_DIR = "hand_emotion_dataset"  # Main dataset directory
IMAGE_SIZE = (224, 224)            # Image dimensions for CNN models
SAMPLE_DELAY = 1.0                 # Delay between captures (seconds)
MIN_DETECTION_CONFIDENCE = 0.7     # Minimum hand detection confidence

# Extended Emotion categories
EMOTIONS = {
    '1': 'happy',
    '2': 'sad',
    '3': 'angry',
    '4': 'surprised',
    '5': 'neutral',
    '6': 'fearful',
    '7': 'disgusted',
    '8': 'wave'  # New greeting/wave gesture
}

def setup_directories():
    """Create directories for each emotion if they don't exist"""
    os.makedirs(DATA_DIR, exist_ok=True)
    for emotion in EMOTIONS.values():
        dir_path = os.path.join(DATA_DIR, emotion)
        os.makedirs(dir_path, exist_ok=True)
        
        # Create subdirectory for landmark data
        os.makedirs(os.path.join(dir_path, "landmarks"), exist_ok=True)

def get_next_filename(emotion, data_type="image"):
    """Generate the next filename for an emotion category"""
    base_dir = os.path.join(DATA_DIR, emotion)
    if data_type == "landmark":
        base_dir = os.path.join(base_dir, "landmarks")
    
    existing_files = [f for f in os.listdir(base_dir) if f.endswith('.jpg' if data_type == "image" else '.pkl')]
    return len(existing_files) + 1

def extract_hand_landmarks(hand_landmarks, image_shape):
    """Convert hand landmarks to normalized coordinates"""
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.append([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)

def main():
    setup_directories()
    
    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=0.5)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    current_emotion = None
    last_capture_time = 0
    collection_active = False
    
    print("\n=== Hand Movement Emotion Data Collection ===")
    print("Instructions:")
    print("1-8: Select emotion to collect")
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
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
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
        cv2.putText(frame, "Press 1-8: Select Emotion | s: Toggle Capture | q: Quit", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Process hand landmarks
        if results.multi_hand_landmarks and collection_active and current_emotion:
            current_time = time.time()
            if current_time - last_capture_time > SAMPLE_DELAY:
                hand_landmarks = results.multi_hand_landmarks[0]
                
                # Draw landmarks on frame
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Get hand region coordinates
                h, w, _ = frame.shape
                x_min = min([lm.x for lm in hand_landmarks.landmark]) * w
                x_max = max([lm.x for lm in hand_landmarks.landmark]) * w
                y_min = min([lm.y for lm in hand_landmarks.landmark]) * h
                y_max = max([lm.y for lm in hand_landmarks.landmark]) * h
                
                # Add padding
                padding = 20
                x_min = max(0, x_min - padding)
                x_max = min(w, x_max + padding)
                y_min = max(0, y_min - padding)
                y_max = min(h, y_max + padding)
                
                # Extract hand region
                hand_roi = frame[int(y_min):int(y_max), int(x_min):int(x_max)]
                
                if hand_roi.size > 0:
                    # Resize and save image
                    resized_hand = cv2.resize(hand_roi, IMAGE_SIZE)
                    
                    # Generate filenames
                    sample_num = get_next_filename(current_emotion)
                    img_filename = os.path.join(DATA_DIR, current_emotion, f"{current_emotion}_{sample_num}.jpg")
                    landmark_filename = os.path.join(DATA_DIR, current_emotion, "landmarks", f"{current_emotion}_{sample_num}.pkl")
                    
                    # Save image
                    cv2.imwrite(img_filename, resized_hand)
                    
                    # Save landmarks
                    landmarks = extract_hand_landmarks(hand_landmarks, frame.shape)
                    with open(landmark_filename, 'wb') as f:
                        pickle.dump(landmarks, f)
                    
                    print(f"Saved sample #{sample_num} for {current_emotion}")
                    last_capture_time = current_time
        
        cv2.imshow('Hand Emotion Data Collector', frame)
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection complete. Images saved to:", os.path.abspath(DATA_DIR))

if __name__ == "__main__":
    main()
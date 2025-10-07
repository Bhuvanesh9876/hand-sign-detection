import cv2
import numpy as np
import mediapipe as mp
import socket
import threading
from collections import deque
import pickle
import os
import pygame

# Initialize pygame for sound alerts
pygame.mixer.init()
alert_sound = pygame.mixer.Sound("alert.wav")  # Make sure you have this sound file

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Hand emotions
HAND_EMOTIONS = ['happy', 'sad', 'angry', 'surprised', 'neutral', 'fearful', 'disgusted', 'wave']

class HandEmotionRecognizer:
    def __init__(self, model_path='hand_emotion_model.pkl'):
        # Load hand model if it exists, otherwise train it
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
        else:
            print("Hand model not found. Training new model...")
            self.model = self.train_hand_model()
        
        # Emotion history buffer
        self.emotion_history = deque(maxlen=10)
        
        # Initialize WiFi alert sender
        self.alert_sender = WiFiAlertSender()
        
    def train_hand_model(self, data_dir='hand_emotion_dataset', save_path='hand_emotion_model.pkl'):
        """Train Random Forest model for hand gesture recognition"""
        X = []
        y = []
        
        for emotion_idx, emotion in enumerate(HAND_EMOTIONS):
            landmark_dir = os.path.join(data_dir, emotion, 'landmarks')
            
            if not os.path.exists(landmark_dir):
                os.makedirs(landmark_dir, exist_ok=True)
                print(f"Warning: No data found for {emotion}. Please collect data first.")
                continue
                
            for landmark_file in os.listdir(landmark_dir):
                if landmark_file.endswith('.pkl'):
                    with open(os.path.join(landmark_dir, landmark_file), 'rb') as f:
                        landmarks = pickle.load(f)
                        X.append(landmarks.flatten())
                        y.append(emotion_idx)
        
        if not X:
            raise Exception("No training data found. Please collect hand gesture data first.")
            
        X = np.array(X)
        y = np.array(y)
        
        # Simple model if we don't have much data
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model = RandomForestClassifier(n_estimators=50)
        model.fit(X_train, y_train)
        
        print(f"Hand model accuracy: {model.score(X_test, y_test):.2f}")
        
        # Save model
        with open(save_path, 'wb') as f:
            pickle.dump(model, f)
        
        return model
    
    def preprocess_hand(self, landmarks):
        """Preprocess hand landmarks for emotion prediction"""
        landmarks = landmarks.reshape(-1)
        landmarks = (landmarks - np.mean(landmarks)) / np.std(landmarks)
        return landmarks.reshape(1, -1)
    
    def predict_hand_emotion(self, landmarks):
        """Predict emotion from hand landmarks"""
        processed_hand = self.preprocess_hand(landmarks)
        prediction = self.model.predict(processed_hand)[0]
        probability = np.max(self.model.predict_proba(processed_hand))
        return HAND_EMOTIONS[prediction], probability
    
    def recognize_emotions(self, frame):
        """Process frame and recognize hand emotions"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Hand emotion detection
        hand_results = hands.process(rgb_frame)
        hand_emotion = None
        hand_confidence = 0
        
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                landmarks = np.array([[lm.x, lm.y, lm.z] 
                                    for lm in hand_landmarks.landmark]).flatten()
                
                emotion, confidence = self.predict_hand_emotion(landmarks)
                self.emotion_history.append(emotion)
                hand_emotion = max(set(self.emotion_history), 
                                 key=self.emotion_history.count)
                hand_confidence = confidence
                
                x_min = min([lm.x for lm in hand_landmarks.landmark]) * frame.shape[1]
                x_max = max([lm.x for lm in hand_landmarks.landmark]) * frame.shape[1]
                y_min = min([lm.y for lm in hand_landmarks.landmark]) * frame.shape[0]
                y_max = max([lm.y for lm in hand_landmarks.landmark]) * frame.shape[0]
                
                cv2.rectangle(frame, (int(x_min), int(y_min)), 
                              (int(x_max), int(y_max)), (255, 0, 0), 2)
                cv2.putText(frame, f"Hand: {hand_emotion} ({confidence:.2f})", 
                           (int(x_min), int(y_min) - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                # Check for sad gesture
                if hand_emotion == 'sad' and confidence > 0.7:
                    self.trigger_alert(frame)
        
        return frame, hand_emotion
    
    def trigger_alert(self, frame):
        """Trigger alert when sad gesture is detected"""
        # Play alert sound
        alert_sound.play()
        
        # Save the alert frame
        alert_time = cv2.getTickCount() / cv2.getTickFrequency()
        alert_filename = f"alert_{alert_time}.jpg"
        cv2.imwrite(alert_filename, frame)
        
        # Send alert to phone
        alert_message = f"ALERT: Fearful hand gesture detected at {alert_time}"
        self.alert_sender.send_alert(alert_message, alert_filename)
        
        print("ALERT SENT:", alert_message)

class WiFiAlertSender:
    def __init__(self, host='192.168.1.100', port=5000):
        """Initialize with your phone's IP address"""
        self.host = host
        self.port = port
    
    def send_alert(self, message, image_path=None):
        """Send alert to phone via WiFi"""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((self.host, self.port))
                s.sendall(message.encode())
                
                # If we have an image, we could send it here (more complex implementation needed)
                # For now just sending the message
                
        except Exception as e:
            print(f"Failed to send alert: {str(e)}")

def main():
    # Initialize recognizer
    recognizer = HandEmotionRecognizer()
    
    # Start camera capture
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        processed_frame, emotion = recognizer.recognize_emotions(frame)
        
        # Display instructions
        cv2.putText(processed_frame, "Show hand gestures to camera", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(processed_frame, "'sad' gesture will trigger alert", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('Hand Emotion Recognition', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    
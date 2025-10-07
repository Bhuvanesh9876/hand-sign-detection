### ------------------ COMPUTER SIDE (Sender with Auto IP Detection + Port Reuse Fix) ------------------
import socket
import time
import os
import cv2
import numpy as np
import pickle
from collections import deque
import pygame
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

HAND_EMOTIONS = ['happy', 'sad', 'angry', 'surprised', 'neutral', 'fearful', 'disgusted', 'wave']

class WiFiAlertSender:
    def __init__(self, port=5000):
        self.host = self.discover_phone_ip()
        self.port = port
        self.socket_timeout = 5

    def discover_phone_ip(self):
        print("Looking for phone broadcast...")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # Fix for WinError 10048
            s.bind(("", 5050))
            s.settimeout(5)
            try:
                while True:
                    data, addr = s.recvfrom(1024)
                    if b"PHONE_IP" in data:
                        print(f"Discovered phone at {addr[0]}")
                        return addr[0]
            except socket.timeout:
                raise Exception("Could not discover phone IP automatically")

    def send_alert(self, message, image_path=None):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(self.socket_timeout)
                s.connect((self.host, self.port))

                s.sendall(b"MSG_START" + message.encode() + b"MSG_END")

                if image_path and os.path.exists(image_path):
                    with open(image_path, 'rb') as f:
                        s.sendall(b"IMG_START")
                        while chunk := f.read(1024):
                            s.sendall(chunk)
                        s.sendall(b"IMG_END")

                print(f"Alert sent to {self.host}")
                return True

        except Exception as e:
            print(f"Failed to send alert: {str(e)}")
            return False

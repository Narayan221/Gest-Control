import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time
import platform
import json
import subprocess
try:
    import pyautogui
except ImportError:
    pyautogui = None

# === GLOBAL VARIABLES ===
GESTURE_DATA_FILE = "gesture_data.pkl"
APP_MAP_FILE = "app_map.json"
cap = None

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# =====================================
# CAMERA INITIALIZATION
# =====================================
def initialize_camera():
    global cap
    if cap is not None and cap.isOpened():
        return True

    print("Initializing camera...")

    os_name = platform.system()
    backends = []

    if os_name == "Windows":
        backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"), (cv2.CAP_ANY, "Default")]
    elif os_name == "Linux":
        backends = [(cv2.CAP_V4L2, "V4L2"), (cv2.CAP_GSTREAMER, "GStreamer"), (cv2.CAP_ANY, "Default")]
    else:
        backends = [(cv2.CAP_AVFOUNDATION, "AVFoundation"), (cv2.CAP_ANY, "Default")]

    for backend_id, backend_name in backends:
        for cam_idx in range(0, 3):
            temp_cap = cv2.VideoCapture(cam_idx, backend_id)
            if temp_cap.isOpened():
                ret, frame = temp_cap.read()
                if ret:
                    cap = temp_cap
                    print(f"Camera opened (index {cam_idx}, backend {backend_name})")
                    return True
    print("Camera initialization failed.")
    return False

# =====================================
# DATA UTILS
# =====================================
def load_gestures():
    if os.path.exists(GESTURE_DATA_FILE):
        with open(GESTURE_DATA_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def load_app_map():
    if os.path.exists(APP_MAP_FILE):
        with open(APP_MAP_FILE, "r") as f:
            return json.load(f)
    return {}  # Start empty for fully dynamic commands

def save_gesture(name, landmarks):
    data = load_gestures()
    coords = [(lm.x, lm.y, lm.z) for lm in landmarks]
    data.setdefault(name, []).append(coords)
    with open(GESTURE_DATA_FILE, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved sample for gesture: {name} ({len(data[name])} samples)")

    # Ask for dynamic command
    app_map = load_app_map()
    if name not in app_map:
        cmd = input(f"Enter system command for gesture '{name}': ").strip()

        # Auto-fix Chrome command for Windows
        if "chrome" in cmd.lower():
            if platform.system() == "Windows":
                cmd = "start chrome --disable-features=GCM"
            elif "google-chrome" not in cmd:
                cmd = "google-chrome --disable-features=GCM"

        app_map[name] = cmd
        with open(APP_MAP_FILE, "w") as f:
            json.dump(app_map, f, indent=2)
        print(f"Saved command for '{name}': {cmd}")

def normalize_landmarks(landmarks):
    arr = np.array([(lm.x, lm.y, lm.z) for lm in landmarks])
    base = arr[0]
    arr -= base
    norm = np.linalg.norm(arr)
    if norm != 0:
        arr /= norm
    return arr.flatten()

# =====================================
# GESTURE MATCHING
# =====================================
def match_gesture(current_landmarks, saved_gestures):
    current = normalize_landmarks(current_landmarks)
    best_match, best_score = None, float("inf")

    for name, samples in saved_gestures.items():
        for sample in samples:
            saved = np.array(sample)
            base = saved[0]
            saved -= base
            norm = np.linalg.norm(saved)
            if norm != 0:
                saved /= norm
            saved = saved.flatten()

            if len(saved) == len(current):
                score = np.linalg.norm(saved - current)
                if score < best_score:
                    best_match, best_score = name, score

    return best_match if best_score < 0.25 else None

# =====================================
# TRAIN MODE
# =====================================
def train_gestures():
    if not initialize_camera():
        return

    gesture_name = input("Enter gesture name to train: ").strip()
    print(f"Show gesture '{gesture_name}' to camera...")
    print("Press SPACE to capture sample, ESC to finish training.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Training: {gesture_name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Gesture Training", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    save_gesture(gesture_name, hand_landmarks.landmark)
            else:
                print("No hand detected! Try again.")

    cv2.destroyAllWindows()
    print(f"Training complete for gesture: {gesture_name}")

# =====================================
# RUN MODE
# =====================================
def launch_app(cmd):
    print(f"Launching: {cmd}")
    try:
        if cmd.startswith("CTRL+"):
            if pyautogui:
                key = cmd.split("+")[1].lower()
                pyautogui.hotkey('ctrl', key)
            else:
                print("pyautogui not installed. Run: pip install pyautogui")
        elif cmd.startswith("SEARCH_CLOSE_TAB:"):
            if pyautogui:
                search_term = cmd.split(":")[1]
                pyautogui.hotkey('ctrl', 'shift', 'a')  # Open tab search
                time.sleep(0.5)
                pyautogui.typewrite(search_term)
                time.sleep(0.5)
                pyautogui.press('enter')  # Go to tab
                time.sleep(0.5)
                pyautogui.hotkey('ctrl', 'w')  # Close tab
            else:
                print("pyautogui not installed. Run: pip install pyautogui")
        elif cmd in ["VOLUME_UP", "VOLUME_DOWN", "BRIGHTNESS_UP", "BRIGHTNESS_DOWN", "PLAY_PAUSE", "OPEN_CALC", "CLOSE_CALC", "CLOSE_APP", "OPEN_NOTEPAD", "CLOSE_NOTEPAD"]:
            if cmd == "VOLUME_UP":
                for _ in range(5):
                    if pyautogui:
                        pyautogui.press('volumeup')
            elif cmd == "VOLUME_DOWN":
                for _ in range(5):
                    if pyautogui:
                        pyautogui.press('volumedown')
            elif cmd == "BRIGHTNESS_UP":
                subprocess.run(["powershell", "-Command", "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,100)"], shell=True)
            elif cmd == "BRIGHTNESS_DOWN":
                subprocess.run(["powershell", "-Command", "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,20)"], shell=True)
            elif cmd == "PLAY_PAUSE":
                if pyautogui:
                    pyautogui.press('playpause')
            elif cmd == "OPEN_CALC":
                    subprocess.Popen("calc", shell=True)
            elif cmd == "CLOSE_CALC":
                try:
                    subprocess.run(["taskkill", "/f", "/im", "CalculatorApp.exe"], shell=True, check=False)
                    subprocess.run(["taskkill", "/f", "/im", "Calculator.exe"], shell=True, check=False)
                except:
                    pass
            elif cmd == "CLOSE_APP":
                try:
                    # Get the foreground window and kill its process
                    result = subprocess.run(["powershell", "-Command", 
                        "$proc = Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | Where-Object {$_.ProcessName -ne 'python'} | Select-Object -First 1; if($proc) { Stop-Process -Id $proc.Id -Force }"], 
                        shell=True, check=False)
                except:
                    pass
            elif cmd == "OPEN_NOTEPAD":
                subprocess.Popen("notepad", shell=True)

        elif platform.system() == "Windows":
            subprocess.Popen(cmd, shell=True)
        else:
            subprocess.Popen(cmd, shell=True)
    except Exception as e:
        print(f"Error launching command: {e}")

def run_gestures():
    if not initialize_camera():
        return

    saved_gestures = load_gestures()
    app_map = load_app_map()

    if not saved_gestures:
        print("No gestures found. Train gestures first.")
        return

    print("=== GESTURE CONTROL RUNNING ===")
    print("Press 'q' to quit.")

    last_gesture = None
    last_time = 0
    cooldown = 3.0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        gesture_name = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesture_name = match_gesture(hand_landmarks.landmark, saved_gestures)

        if gesture_name:
            cv2.putText(frame, f"Gesture: {gesture_name}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if gesture_name != last_gesture or (time.time() - last_time) > cooldown:
                if gesture_name in app_map:
                    launch_app(app_map[gesture_name])
                else:
                    print(f"⚠️ No command mapped for gesture '{gesture_name}'. Train it first.")
                last_gesture = gesture_name
                last_time = time.time()
        else:
            cv2.putText(frame, "No gesture detected", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Gesture Control", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

# =====================================
# MAIN ENTRY
# =====================================
if __name__ == "__main__":
    mode = input("Enter mode (train/run): ").strip().lower()
    if mode == "train":
        train_gestures()
    elif mode == "run":
        run_gestures()
    else:
        print("Invalid mode. Use 'train' or 'run'.")

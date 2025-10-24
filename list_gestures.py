import pickle
import json
import os

GESTURE_DATA_FILE = "gesture_data.pkl"
APP_MAP_FILE = "app_map.json"

def list_gestures():
    print("=== TRAINED GESTURES ===")
    
    # Load gesture data
    if os.path.exists(GESTURE_DATA_FILE):
        with open(GESTURE_DATA_FILE, "rb") as f:
            gestures = pickle.load(f)
    else:
        gestures = {}
    
    # Load app mappings
    if os.path.exists(APP_MAP_FILE):
        with open(APP_MAP_FILE, "r") as f:
            app_map = json.load(f)
    else:
        app_map = {}
    
    if not gestures:
        print("No gestures trained yet.")
        return
    
    print(f"Found {len(gestures)} trained gestures:\n")
    
    for gesture_name in gestures.keys():
        samples = len(gestures[gesture_name])
        command = app_map.get(gesture_name, "No command mapped")
        print(f"Gesture: {gesture_name}")
        print(f"  Samples: {samples}")
        print(f"  Command: {command}")
        
        # Show first few sample coordinates
        print(f"  Sample data (first 3 samples):")
        for i, sample in enumerate(gestures[gesture_name][:3]):
            print(f"    Sample {i+1}: {len(sample)} landmarks")
            # Show first landmark coordinates
            if sample:
                x, y, z = sample[0]
                print(f"      First landmark: x={x:.3f}, y={y:.3f}, z={z:.3f}")
        print()

if __name__ == "__main__":
    list_gestures()
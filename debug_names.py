import numpy as np
import os
import cv2

print("--- Checking names.npy ---")
if os.path.exists('names.npy'):
    try:
        names_dict = np.load('names.npy', allow_pickle=True).item()
        print(f"Names found: {names_dict}")
    except Exception as e:
        print(f"Error reading names.npy: {e}")
        names_dict = {}
else:
    print("names.npy does not exist.")
    names_dict = {}

print("\n--- Checking Dataset ---")
dataset_dir = 'dataset'
if os.path.exists(dataset_dir):
    print(f"Dataset contents: {os.listdir(dataset_dir)}")
    for name_dir in os.listdir(dataset_dir):
        print(f"Checking folder: {name_dir}")
        
        # Check matching ID
        current_id = None
        for id, name in names_dict.items():
            if name.strip() == name_dir.strip():
                current_id = id
                print(f"  -> Match found! ID: {id}")
                break
        
        if current_id is None:
            print(f"  -> NO MATCH found in names.npy for '{name_dir}'")
else:
    print("dataset directory missing.")

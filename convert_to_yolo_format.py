import os
import json
import numpy as np
import pandas as pd
import shutil
from datetime import datetime

def convert_to_yolo_format():
    """
    Convert the current dataset format to yolo_data format
    """
    # Source directories
    dataset_dir = "dataset_040925"
    temp_frames_dir = "temp_frames"
    
    # Target directory
    yolo_output_dir = "yolo_data_new"
    
    # Create output directory
    os.makedirs(yolo_output_dir, exist_ok=True)
    
    # Get all episodes from parquet files
    parquet_dir = os.path.join(dataset_dir, "data", "chunk-000")
    if not os.path.exists(parquet_dir):
        print("No parquet data found!")
        return
    
    parquet_files = [f for f in os.listdir(parquet_dir) if f.endswith('.parquet')]
    
    for parquet_file in parquet_files:
        episode_num = int(parquet_file.split('_')[1].split('.')[0])
        print(f"Converting episode {episode_num}...")
        
        # Read parquet data
        parquet_path = os.path.join(parquet_dir, parquet_file)
        df = pd.read_parquet(parquet_path)
        
        # Create episode directory
        episode_dir = os.path.join(yolo_output_dir, f"episode_{episode_num:06d}")
        os.makedirs(episode_dir, exist_ok=True)
        
        # Create subdirectories
        data_dir = os.path.join(episode_dir, "data")
        raw_images_dir = os.path.join(episode_dir, "raw_images")
        skeleton_images_dir = os.path.join(episode_dir, "skeleton_images")
        
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(raw_images_dir, exist_ok=True)
        os.makedirs(skeleton_images_dir, exist_ok=True)
        
        # Extract actions and states
        actions = []
        states = []
        
        for _, row in df.iterrows():
            # Convert action and state from string to numpy arrays
            action = np.array(row['action'], dtype=np.float32)
            state = np.array(row['state'], dtype=np.float32)
            
            actions.append(action)
            states.append(state)
        
        # Save as numpy arrays
        actions_array = np.array(actions, dtype=np.float32)
        states_array = np.array(states, dtype=np.float32)
        
        np.save(os.path.join(data_dir, "actions.npy"), actions_array)
        np.save(os.path.join(data_dir, "states.npy"), states_array)
        
        # Copy raw images
        source_frames_dir = os.path.join(temp_frames_dir, f"episode_{episode_num:06d}", "main")
        if os.path.exists(source_frames_dir):
            frame_files = sorted([f for f in os.listdir(source_frames_dir) if f.endswith('.jpg')])
            
            for i, frame_file in enumerate(frame_files):
                source_path = os.path.join(source_frames_dir, frame_file)
                target_path = os.path.join(raw_images_dir, f"frame_{i:06d}.jpg")
                shutil.copy2(source_path, target_path)
            
            print(f"Copied {len(frame_files)} frames to raw_images/")
        
        # Create metadata.json
        metadata = {
            "episode_num": episode_num,
            "num_frames": len(actions),
            "task_instruction": df.iloc[0]['task_instruction'] if 'task_instruction' in df.columns else "Robot teleoperation task",
            "fps": 30,  # Default fps
            "timestamp": datetime.now().timestamp(),
            "camera_resolution": "1280x720",
            "robot_arms": [
                "left_arm",
                "right_arm"
            ],
            "state_dimension": 14,
            "skeleton_points": {
                "r1_joints": 7,
                "r2_joints": 7,
                "r1_base": 1,
                "r2_base": 1
            }
        }
        
        with open(os.path.join(episode_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Create frame_metadata.json (simplified version)
        frame_metadata = {
            "frames": []
        }
        
        for i in range(len(actions)):
            frame_info = {
                "frame_id": i,
                "action": actions[i].tolist(),
                "state": states[i].tolist(),
                "image_path": f"raw_images/frame_{i:06d}.jpg"
            }
            frame_metadata["frames"].append(frame_info)
        
        with open(os.path.join(data_dir, "frame_metadata.json"), "w") as f:
            json.dump(frame_metadata, f, indent=2)
        
        print(f"Episode {episode_num} converted successfully!")
        print(f"  - {len(actions)} frames")
        print(f"  - Actions shape: {actions_array.shape}")
        print(f"  - States shape: {states_array.shape}")
        print(f"  - Saved to: {episode_dir}")

if __name__ == "__main__":
    convert_to_yolo_format()
    print("Conversion completed!")


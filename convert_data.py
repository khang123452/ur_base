#!/usr/bin/env python3
"""
Convert Gr00t/LeRobot format data to ACT format (HDF5).

Reads data from gr00t_data/ and converts to act_data/ with proper ACT structure.
"""

import os
import cv2
import numpy as np
import pandas as pd
import h5py
import re
from pathlib import Path
from tqdm import tqdm

# Paths
# gr00t_data is in the parent directory (Echo-Yolo/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
GR00T_DATA_DIR = os.path.join(PARENT_DIR, "gr00t_data")
ACT_DATA_DIR = os.path.join(PARENT_DIR, "act_data")
ACT_PROCESSED_DIR = os.path.join(ACT_DATA_DIR, "data", "processed")

# ACT format constants
ACT_IMAGE_SIZE = 224  # ACT requires 224x224 images
GR00T_IMAGE_SIZE = 256  # Gr00t uses 256x256

# Create output directory
os.makedirs(ACT_PROCESSED_DIR, exist_ok=True)

def extract_episode_number(filename):
    """Extract episode number from filename like 'episode_000001.parquet'."""
    match = re.search(r'episode_(\d+)', filename)
    if match:
        return int(match.group(1))
    return None

def load_episode_data(parquet_path):
    """
    Load episode data from parquet file.
    
    Returns:
        DataFrame with columns: episode_id, step_id, action, observation.state, etc.
    """
    df = pd.read_parquet(parquet_path)
    return df

def load_episode_images(episode_num, frames_dir):
    """
    Load all images for an episode from temp_frames directory.
    
    Args:
        episode_num: Episode number (int)
        frames_dir: Path to temp_frames directory
    
    Returns:
        List of images (BGR format, 256x256)
    """
    ep_str = f"episode_{episode_num:06d}"
    episode_frames_dir = os.path.join(frames_dir, ep_str, "main")
    
    if not os.path.exists(episode_frames_dir):
        print(f"Warning: Frame directory not found: {episode_frames_dir}")
        return []
    
    # Get all frame files and sort them
    frame_files = sorted([f for f in os.listdir(episode_frames_dir) if f.lower().endswith('.jpg')])
    
    images = []
    for frame_file in frame_files:
        frame_path = os.path.join(episode_frames_dir, frame_file)
        img = cv2.imread(frame_path)
        if img is not None:
            images.append(img)
        else:
            print(f"Warning: Could not read image: {frame_path}")
    
    return images

def process_image_for_act(img):
    """
    Process image for ACT format:
    1. Resize from 256x256 (or current size) to 224x224
    2. Convert BGR to RGB
    
    Args:
        img: Input image (BGR format, any size)
    
    Returns:
        Processed image (RGB format, 224x224, uint8)
    """
    # Resize to 224x224
    img_resized = cv2.resize(img, (ACT_IMAGE_SIZE, ACT_IMAGE_SIZE))
    
    # Convert BGR to RGB (OpenCV uses BGR, ACT expects RGB)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    return img_rgb

def convert_state_to_qpos(state_array):
    """
    Convert observation.state array to qpos format.
    
    Args:
        state_array: Array of shape (7,) or list with [j1, j2, j3, j4, j5, j6, gripper]
    
    Returns:
        numpy array of shape (7,) with proper format
    """
    state = np.array(state_array, dtype=np.float32)
    
    # Ensure it's the right shape
    if state.shape != (7,):
        if len(state) >= 7:
            state = state[:7]
        else:
            # Pad with zeros if needed
            padded = np.zeros(7, dtype=np.float32)
            padded[:len(state)] = state
            state = padded
    
    # Joints are already in radians (from main10.py)
    # Gripper is already normalized to 0-1 range
    return state

def convert_episode_to_act(episode_num, parquet_path, frames_dir):
    """
    Convert a single episode from Gr00t format to ACT format.
    
    Args:
        episode_num: Episode number
        parquet_path: Path to parquet file
        frames_dir: Path to temp_frames directory
    
    Returns:
        Path to created HDF5 file, or None if failed
    """
    print(f"\nConverting episode {episode_num:06d}...")
    
    # Load parquet data
    try:
        df = load_episode_data(parquet_path)
        print(f"  Loaded parquet: {len(df)} steps")
    except Exception as e:
        print(f"  Error loading parquet: {e}")
        return None
    
    # Load images
    images = load_episode_images(episode_num, frames_dir)
    print(f"  Loaded images: {len(images)} frames")
    
    if len(images) == 0:
        print(f"  Warning: No images found for episode {episode_num:06d}")
        return None
    
    # Ensure data alignment
    num_steps = min(len(df), len(images))
    if len(df) != len(images):
        print(f"  Warning: Mismatch - {len(df)} steps in parquet, {len(images)} images. Using {num_steps} steps.")
        df = df.iloc[:num_steps]
        images = images[:num_steps]
    
    if num_steps == 0:
        print(f"  Error: No valid data for episode {episode_num:06d}")
        return None
    
    # Extract states and actions
    states_list = []
    actions_list = []
    
    for idx in range(num_steps):
        row = df.iloc[idx]
        
        # Get state (observation.state)
        state = convert_state_to_qpos(row['observation.state'])
        states_list.append(state)
        
        # Get action
        action = convert_state_to_qpos(row['action'])
        actions_list.append(action)
    
    # Process images: resize to 224x224 and convert BGR to RGB
    processed_images = []
    for img in tqdm(images, desc=f"  Processing images", leave=False):
        img_processed = process_image_for_act(img)
        processed_images.append(img_processed)
    
    # Create HDF5 file
    # ACT format uses zero-based indexing: episode_0.h5, episode_1.h5, etc.
    # But we keep the original episode number for tracking
    act_episode_num = episode_num - 1  # Convert to zero-based for ACT format
    output_path = os.path.join(ACT_PROCESSED_DIR, f"episode_{act_episode_num}.h5")
    
    try:
        with h5py.File(output_path, 'w') as f:
            # Create observations group
            obs_group = f.create_group('observations')
            
            # Create images group
            images_group = obs_group.create_group('images')
            
            # Prepare images array: (N, 224, 224, 3) uint8
            images_array = np.array(processed_images, dtype=np.uint8)
            images_group.create_dataset('top', data=images_array, dtype=np.uint8)
            
            # Create qpos dataset: (N, 7) float32
            qpos_array = np.array(states_list, dtype=np.float32)
            obs_group.create_dataset('qpos', data=qpos_array, dtype=np.float32)
            
            # Create action dataset: (N, 7) float32
            actions_array = np.array(actions_list, dtype=np.float32)
            f.create_dataset('action', data=actions_array, dtype=np.float32)
        
        print(f"  ✓ Saved: {output_path} ({num_steps} timesteps)")
        return output_path
        
    except Exception as e:
        print(f"  Error saving HDF5: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main conversion function."""
    print("=" * 60)
    print("Gr00t to ACT Format Converter")
    print("=" * 60)
    
    # Paths
    gr00t_data_chunk = os.path.join(GR00T_DATA_DIR, "data", "chunk-000")
    gr00t_frames_dir = os.path.join(GR00T_DATA_DIR, "temp_frames")
    
    if not os.path.exists(gr00t_data_chunk):
        print(f"Error: Gr00t data directory not found: {gr00t_data_chunk}")
        return
    
    if not os.path.exists(gr00t_frames_dir):
        print(f"Warning: Frames directory not found: {gr00t_frames_dir}")
        print("Will try to extract from videos if available...")
    
    # Find all parquet files
    parquet_files = sorted([f for f in os.listdir(gr00t_data_chunk) if f.endswith('.parquet')])
    
    if len(parquet_files) == 0:
        print(f"Error: No parquet files found in {gr00t_data_chunk}")
        return
    
    print(f"\nFound {len(parquet_files)} episodes to convert")
    print(f"Input: {GR00T_DATA_DIR}/")
    print(f"Output: {ACT_PROCESSED_DIR}/")
    print(f"\nStarting conversion...\n")
    
    converted = 0
    failed = 0
    
    for parquet_file in tqdm(parquet_files, desc="Converting episodes"):
        episode_num = extract_episode_number(parquet_file)
        if episode_num is None:
            print(f"Warning: Could not extract episode number from {parquet_file}")
            failed += 1
            continue
        
        parquet_path = os.path.join(gr00t_data_chunk, parquet_file)
        result = convert_episode_to_act(episode_num, parquet_path, gr00t_frames_dir)
        
        if result:
            converted += 1
        else:
            failed += 1
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"Successfully converted: {converted} episodes")
    print(f"Failed: {failed} episodes")
    print(f"\nOutput directory: {ACT_PROCESSED_DIR}/")
    print("\nACT Format Structure:")
    print("  data/processed/episode_N.h5")
    print("    ├── observations/")
    print("    │   ├── images/top (N, 224, 224, 3) uint8")
    print("    │   └── qpos (N, 7) float32")
    print("    └── action (N, 7) float32")

if __name__ == "__main__":
    main()


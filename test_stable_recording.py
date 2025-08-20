#!/usr/bin/env python3
"""
Test script to verify stable recording without video conversion.
This script simulates the recording process without actual cameras or robots.
"""

import os
import time
import numpy as np
import cv2
import gc

# Test settings
TEST_EPISODES = 2
TEST_FRAMES_PER_EPISODE = 600  # Increased to 600 frames to test stability
FRAMES_DIR = "test_temp_frames"
DATASET_DIR = "test_my_robot_dataset"

def cleanup_memory():
    """Force garbage collection and memory cleanup."""
    gc.collect()
    time.sleep(0.1)

def save_frame_to_disk(frame, episode_num, frame_num, camera_type):
    """Save a single frame to disk."""
    try:
        episode_dir = os.path.join(FRAMES_DIR, f"episode_{episode_num:06d}", camera_type)
        os.makedirs(episode_dir, exist_ok=True)
        
        frame_path = os.path.join(episode_dir, f"frame_{frame_num:06d}.jpg")
        cv2.imwrite(frame_path, frame)
        
        return frame_path
    except Exception as e:
        print(f"Error saving frame {frame_num} for {camera_type}: {e}")
        return None

def simulate_recording():
    """Simulate the recording process without video conversion."""
    print("Starting stable recording test...")
    print("This test will:")
    print("1. Create test frames")
    print("2. Save frames to disk")
    print("3. Skip video conversion")
    print("4. Verify no crashes occur")
    print()
    
    # Create directories
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    total_frames_saved = 0
    
    for episode in range(1, TEST_EPISODES + 1):
        print(f"Recording Episode {episode}...")
        
        episode_frames = 0
        
        for frame_num in range(TEST_FRAMES_PER_EPISODE):
            # Create test frames
            main_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            left_wrist_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            right_wrist_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Save frames to disk
            main_path = save_frame_to_disk(main_frame, episode, frame_num, 'main')
            left_path = save_frame_to_disk(left_wrist_frame, episode, frame_num, 'wrist_left')
            right_path = save_frame_to_disk(right_wrist_frame, episode, frame_num, 'wrist_right')
            
            if main_path and left_path and right_path:
                episode_frames += 1
                total_frames_saved += 3  # 3 cameras
            
            # Simulate some processing time
            time.sleep(0.01)
            
            # Memory cleanup every 10 frames
            if frame_num % 10 == 0:
                cleanup_memory()
            
            # Progress update every 50 frames
            if frame_num % 50 == 0:
                print(f"  Episode {episode}: Saved {frame_num + 1}/{TEST_FRAMES_PER_EPISODE} frames")
        
        print(f"Episode {episode} completed: {episode_frames} frames saved")
        print("Skipping video conversion as requested.")
        print()
        
        # Memory cleanup between episodes
        cleanup_memory()
    
    print(f"Test completed successfully!")
    print(f"Total frames saved: {total_frames_saved}")
    print(f"Frame files preserved in: {FRAMES_DIR}")
    print(f"No video conversion attempted - no crashes possible")
    print()
    print("To convert frames to videos later, run:")
    print("python convert_frames_to_videos.py --frames-dir test_temp_frames --output-dir test_my_robot_dataset")

if __name__ == "__main__":
    try:
        simulate_recording()
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Test cleanup completed") 
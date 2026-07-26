#!/usr/bin/env python3
"""
Convert saved image frames to MP4 videos for LeRobot dataset format.
This script processes episodes saved by main5.py and converts them to videos.
"""

import os
import cv2
import numpy as np
import time
from pathlib import Path

def convert_frames_to_video(episode_num, camera_type, fps=15, frames_dir="temp_frames", output_dir="bimanual_data"):
    """
    Convert saved frames to MP4 video with improved memory management.

    Args:
        episode_num: Episode number
        camera_type: Type of camera ('main', 'left_wrist', 'right_wrist')
        fps: Frames per second for the video
        frames_dir: Directory containing saved frames
        output_dir: Output directory for videos

    Returns:
        str: Path to the created video file or None if failed
    """
    try:
        # Source directory with frames
        frames_dir_path = os.path.join(frames_dir, f"episode_{episode_num:06d}", camera_type)

        if not os.path.exists(frames_dir_path):
            print(f"Frames directory not found: {frames_dir_path}")
            return None

        # Get all frame files
        frame_files = sorted([f for f in os.listdir(frames_dir_path) if f.endswith('.jpg')])

        if not frame_files:
            print(f"No frame files found in {frames_dir_path}")
            return None

        print(f"Converting {len(frame_files)} frames for episode {episode_num}, camera {camera_type}...")

        # Read first frame to get dimensions
        first_frame_path = os.path.join(frames_dir_path, frame_files[0])
        first_frame = cv2.imread(first_frame_path)
        if first_frame is None:
            print(f"Could not read first frame: {first_frame_path}")
            return None

        h, w, _ = first_frame.shape
        del first_frame  # Free memory immediately

        # Create video file path
        video_path = os.path.join(output_dir, "videos", "chunk-000", f"camera_{camera_type}", f"episode_{episode_num:06d}.mp4")

        # Ensure directory exists
        os.makedirs(os.path.dirname(video_path), exist_ok=True)

        # Try different codecs in order of preference
        codecs_to_try = ['mp4v', 'avc1', 'XVID']
        out = None

        for codec in codecs_to_try:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
                if out.isOpened():
                    print(f"Using codec: {codec}")
                    break
                else:
                    out.release()
                    out = None
            except Exception as e:
                print(f"Failed to use codec {codec}: {e}")
                if out is not None:
                    out.release()
                    out = None

        if out is None:
            print(f"Could not create video writer for {video_path}")
            return None

        # Write frames to video with memory management
        frame_count = 0
        batch_size = 20  # Reduced batch size for better memory management

        try:
            for i in range(0, len(frame_files), batch_size):
                batch_files = frame_files[i:i + batch_size]

                for frame_file in batch_files:
                    frame_path = os.path.join(frames_dir_path, frame_file)

                    # Read frame
                    frame = cv2.imread(frame_path)

                    if frame is not None:
                        # Ensure frame has correct dimensions
                        if frame.shape[:2] != (h, w):
                            frame = cv2.resize(frame, (w, h))

                        out.write(frame)
                        frame_count += 1

                        # Free frame memory immediately
                        del frame

                    # Memory cleanup every few frames
                    if frame_count % 20 == 0:
                        import gc
                        gc.collect()

                # More aggressive cleanup between batches
                import gc
                gc.collect()

                # Progress update
                if frame_count % 100 == 0:
                    print(f"  Converted {frame_count}/{len(frame_files)} frames...")

            out.release()
            print(f"Successfully converted {frame_count} frames to video: {video_path}")

            return video_path

        except Exception as e:
            print(f"Error during video writing: {e}")
            if out is not None:
                out.release()
            return None

    except Exception as e:
        print(f"Error converting frames to video for episode {episode_num}, camera {camera_type}: {e}")
        return None

def process_all_episodes(frames_dir="temp_frames", output_dir="bimanual_data"):
    """
    Process all episodes and convert frames to videos.

    Args:
        frames_dir: Directory containing saved frames
        output_dir: Output directory for videos
    """
    if not os.path.exists(frames_dir):
        print(f"Frames directory not found: {frames_dir}")
        return

    # Find all episode directories
    episode_dirs = []
    for item in os.listdir(frames_dir):
        if item.startswith("episode_") and os.path.isdir(os.path.join(frames_dir, item)):
            try:
                episode_num = int(item.split('_')[1])
                episode_dirs.append(episode_num)
            except (ValueError, IndexError):
                continue

    if not episode_dirs:
        print("No episode directories found")
        return

    episode_dirs.sort()
    print(f"Found {len(episode_dirs)} episodes to process: {episode_dirs}")

    # Process each episode
    for episode_num in episode_dirs:
        print(f"\nProcessing episode {episode_num}...")

        # Convert videos for main camera only (wrist cameras disabled)
        cameras = ['main']
        success_count = 0

        for camera_type in cameras:
            video_path = convert_frames_to_video(episode_num, camera_type, frames_dir=frames_dir, output_dir=output_dir)
            if video_path:
                success_count += 1

        print(f"Episode {episode_num}: {success_count}/{len(cameras)} cameras converted successfully")

        # Optional: Clean up frame files after successful conversion
        # Uncomment the following lines if you want to delete frames after conversion
        # if success_count == len(cameras):
        #     import shutil
        #     episode_frames_dir = os.path.join(frames_dir, f"episode_{episode_num:06d}")
        #     try:
        #         shutil.rmtree(episode_frames_dir)
        #         print(f"Cleaned up frame files for episode {episode_num}")
        #     except Exception as e:
        #         print(f"Error cleaning up episode {episode_num}: {e}")

if __name__ == "__main__":
    print("Starting frame to video conversion...")
    print("This will convert all saved frames to MP4 videos for LeRobot dataset format.")
    print()

    # Process all episodes
    process_all_episodes()

    print("\nFrame to video conversion completed!")
    print("Videos are saved in bimanual_data/videos/chunk-000/")
    print("You can now use the dataset with LeRobot.")
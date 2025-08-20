#!/usr/bin/env python3
"""
Script to show the episode directory structure and count frames.
"""

import os
import glob

def show_episode_structure(frames_dir="temp_frames"):
    """Show the structure of saved episodes and count frames."""
    
    if not os.path.exists(frames_dir):
        print(f"Frames directory '{frames_dir}' not found.")
        return
    
    print(f"Episode Structure in '{frames_dir}':")
    print("=" * 50)
    
    # Find all episode directories
    episode_dirs = []
    for item in os.listdir(frames_dir):
        item_path = os.path.join(frames_dir, item)
        if os.path.isdir(item_path) and item.startswith("episode_"):
            episode_dirs.append(item)
    
    if not episode_dirs:
        print("No episodes found.")
        return
    
    episode_dirs.sort()
    
    total_frames = 0
    total_episodes = len(episode_dirs)
    
    for episode_dir in episode_dirs:
        episode_path = os.path.join(frames_dir, episode_dir)
        episode_num = episode_dir.split('_')[1]
        
        print(f"\n📁 {episode_dir}/")
        
        # Check each camera type
        camera_types = ['main', 'wrist_left', 'wrist_right']
        episode_frames = 0
        
        for camera_type in camera_types:
            camera_path = os.path.join(episode_path, camera_type)
            
            if os.path.exists(camera_path):
                # Count frames for this camera
                frame_files = glob.glob(os.path.join(camera_path, "*.jpg"))
                frame_count = len(frame_files)
                episode_frames += frame_count
                
                print(f"  📷 {camera_type}/ ({frame_count} frames)")
                
                # Show first few frame names as example
                if frame_count > 0:
                    frame_files.sort()
                    example_frames = frame_files[:3]
                    for frame_file in example_frames:
                        frame_name = os.path.basename(frame_file)
                        print(f"    - {frame_name}")
                    
                    if frame_count > 3:
                        print(f"    ... and {frame_count - 3} more frames")
            else:
                print(f"  📷 {camera_type}/ (no frames)")
        
        print(f"  📊 Total frames in episode: {episode_frames}")
        total_frames += episode_frames
    
    print("\n" + "=" * 50)
    print(f"📈 Summary:")
    print(f"  Total episodes: {total_episodes}")
    print(f"  Total frames: {total_frames}")
    print(f"  Average frames per episode: {total_frames // total_episodes if total_episodes > 0 else 0}")
    
    # Calculate disk usage
    try:
        import subprocess
        result = subprocess.run(['du', '-sh', frames_dir], capture_output=True, text=True)
        if result.returncode == 0:
            disk_usage = result.stdout.strip().split('\t')[0]
            print(f"  Disk usage: {disk_usage}")
    except:
        pass

def show_specific_episode(episode_num, frames_dir="temp_frames"):
    """Show detailed information for a specific episode."""
    
    episode_dir = f"episode_{episode_num:06d}"
    episode_path = os.path.join(frames_dir, episode_dir)
    
    if not os.path.exists(episode_path):
        print(f"Episode {episode_num} not found in '{frames_dir}'")
        return
    
    print(f"📁 Detailed view of {episode_dir}:")
    print("=" * 50)
    
    camera_types = ['main', 'wrist_left', 'wrist_right']
    total_frames = 0
    
    for camera_type in camera_types:
        camera_path = os.path.join(episode_path, camera_type)
        
        if os.path.exists(camera_path):
            frame_files = glob.glob(os.path.join(camera_path, "*.jpg"))
            frame_count = len(frame_files)
            total_frames += frame_count
            
            print(f"\n📷 {camera_type}/ ({frame_count} frames):")
            
            if frame_count > 0:
                frame_files.sort()
                # Show first 5 and last 5 frames
                if frame_count <= 10:
                    for frame_file in frame_files:
                        frame_name = os.path.basename(frame_file)
                        print(f"  - {frame_name}")
                else:
                    for frame_file in frame_files[:5]:
                        frame_name = os.path.basename(frame_file)
                        print(f"  - {frame_name}")
                    print(f"  ... ({frame_count - 10} more frames) ...")
                    for frame_file in frame_files[-5:]:
                        frame_name = os.path.basename(frame_file)
                        print(f"  - {frame_name}")
        else:
            print(f"\n📷 {camera_type}/ (no frames)")
    
    print(f"\n📊 Episode {episode_num} summary: {total_frames} total frames")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Show specific episode
        try:
            episode_num = int(sys.argv[1])
            show_specific_episode(episode_num)
        except ValueError:
            print("Please provide a valid episode number (e.g., python show_episode_structure.py 1)")
    else:
        # Show all episodes
        show_episode_structure() 
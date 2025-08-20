#!/usr/bin/env python3
"""
Standalone script to check episode status and show existing episodes.
"""

import os
import glob

def check_episode_status():
    """Check and display current episode status."""
    
    print("🔍 EPISODE STATUS CHECK")
    print("="*60)
    
    # Check temp_frames directory
    temp_frames_dir = "temp_frames"
    temp_episodes = []
    
    if os.path.exists(temp_frames_dir):
        for item in os.listdir(temp_frames_dir):
            if item.startswith("episode_") and os.path.isdir(os.path.join(temp_frames_dir, item)):
                try:
                    episode_num = int(item.split('_')[1])
                    temp_episodes.append(episode_num)
                except (ValueError, IndexError):
                    continue
    
    # Check dataset directory
    dataset_dir = "my_robot_dataset/data/chunk-000"
    dataset_episodes = []
    
    if os.path.exists(dataset_dir):
        parquet_files = [f for f in os.listdir(dataset_dir) if f.endswith('.parquet')]
        for parquet_file in parquet_files:
            try:
                episode_num = int(parquet_file.split('_')[1].split('.')[0])
                dataset_episodes.append(episode_num)
            except (ValueError, IndexError):
                continue
    
    # Display results
    print(f"📁 Episodes in temp_frames/: {len(temp_episodes)}")
    if temp_episodes:
        temp_episodes.sort()
        print(f"   Episode numbers: {temp_episodes}")
        print(f"   Last episode: {max(temp_episodes)}")
    
    print(f"📊 Episodes in dataset/: {len(dataset_episodes)}")
    if dataset_episodes:
        dataset_episodes.sort()
        print(f"   Episode numbers: {dataset_episodes}")
        print(f"   Last episode: {max(dataset_episodes)}")
    
    # Determine next episode
    all_episodes = list(set(temp_episodes + dataset_episodes))
    if all_episodes:
        next_episode = max(all_episodes) + 1
        print(f"\n🎯 Next episode to collect: Episode {next_episode}")
    else:
        print(f"\n🎯 Next episode to collect: Episode 1")
    
    # Check for missing episodes
    if all_episodes:
        all_episodes.sort()
        expected_episodes = list(range(1, max(all_episodes) + 1))
        missing_episodes = [ep for ep in expected_episodes if ep not in all_episodes]
        
        if missing_episodes:
            print(f"\n⚠️  Missing episodes: {missing_episodes}")
        else:
            print(f"\n✅ All episodes from 1 to {max(all_episodes)} are present")
    
    # Show detailed frame counts for temp_frames
    if temp_episodes:
        print(f"\n📸 Frame counts in temp_frames/:")
        for episode_num in sorted(temp_episodes):
            episode_dir = os.path.join(temp_frames_dir, f"episode_{episode_num:06d}")
            total_frames = 0
            
            for camera_type in ['main', 'wrist_left', 'wrist_right']:
                camera_dir = os.path.join(episode_dir, camera_type)
                if os.path.exists(camera_dir):
                    frame_count = len(glob.glob(os.path.join(camera_dir, "*.jpg")))
                    total_frames += frame_count
            
            print(f"   Episode {episode_num}: {total_frames} total frames")
    
    print("="*60)

def show_specific_episode_details(episode_num):
    """Show detailed information for a specific episode."""
    
    print(f"\n📁 Detailed view of Episode {episode_num}:")
    print("="*60)
    
    # Check temp_frames
    temp_episode_dir = os.path.join("temp_frames", f"episode_{episode_num:06d}")
    if os.path.exists(temp_episode_dir):
        print(f"📁 Found in temp_frames/: {temp_episode_dir}")
        
        for camera_type in ['main', 'wrist_left', 'wrist_right']:
            camera_dir = os.path.join(temp_episode_dir, camera_type)
            if os.path.exists(camera_dir):
                frame_files = glob.glob(os.path.join(camera_dir, "*.jpg"))
                print(f"   📷 {camera_type}: {len(frame_files)} frames")
                
                if frame_files:
                    frame_files.sort()
                    print(f"      First frame: {os.path.basename(frame_files[0])}")
                    print(f"      Last frame: {os.path.basename(frame_files[-1])}")
            else:
                print(f"   📷 {camera_type}: No frames found")
    else:
        print(f"📁 Not found in temp_frames/")
    
    # Check dataset
    dataset_episode_file = os.path.join("my_robot_dataset/data/chunk-000", f"episode_{episode_num:06d}.parquet")
    if os.path.exists(dataset_episode_file):
        print(f"📊 Found in dataset/: {dataset_episode_file}")
        
        # Get file size
        file_size = os.path.getsize(dataset_episode_file)
        print(f"   File size: {file_size / 1024:.1f} KB")
    else:
        print(f"📊 Not found in dataset/")
    
    print("="*60)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Show specific episode details
        try:
            episode_num = int(sys.argv[1])
            show_specific_episode_details(episode_num)
        except ValueError:
            print("Please provide a valid episode number (e.g., python check_episode_status.py 20)")
    else:
        # Show general status
        check_episode_status() 
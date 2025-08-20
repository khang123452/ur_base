#!/usr/bin/env python3
"""
Utility script to clean up temporary frame files after video conversion.
Run this script after all episodes have been converted to videos.
"""

import os
import shutil
import argparse

def cleanup_temp_frames(frames_dir="temp_frames", confirm=True):
    """
    Clean up temporary frame files after video conversion.
    
    Args:
        frames_dir: Directory containing temporary frame files
        confirm: Whether to ask for confirmation before deletion
    """
    if not os.path.exists(frames_dir):
        print(f"Frames directory '{frames_dir}' does not exist.")
        return
    
    # Count files to be deleted
    total_files = 0
    total_size = 0
    
    for root, dirs, files in os.walk(frames_dir):
        for file in files:
            if file.endswith('.jpg'):
                total_files += 1
                file_path = os.path.join(root, file)
                total_size += os.path.getsize(file_path)
    
    if total_files == 0:
        print("No frame files found to clean up.")
        return
    
    # Convert size to MB
    total_size_mb = total_size / (1024 * 1024)
    
    print(f"Found {total_files} frame files to delete ({total_size_mb:.1f} MB)")
    
    if confirm:
        response = input("Do you want to delete these temporary frame files? (y/n): ")
        if response.lower() != 'y':
            print("Cleanup cancelled.")
            return
    
    # Delete the frames directory
    try:
        shutil.rmtree(frames_dir)
        print(f"Successfully deleted {total_files} frame files ({total_size_mb:.1f} MB)")
    except Exception as e:
        print(f"Error deleting frames directory: {e}")

def main():
    parser = argparse.ArgumentParser(description="Clean up temporary frame files after video conversion")
    parser.add_argument("--frames-dir", default="temp_frames", help="Directory containing temporary frame files")
    parser.add_argument("--no-confirm", action="store_true", help="Skip confirmation prompt")
    
    args = parser.parse_args()
    
    cleanup_temp_frames(args.frames_dir, not args.no_confirm)

if __name__ == "__main__":
    main() 
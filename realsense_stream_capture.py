#!/usr/bin/env python3
"""
RealSense RGB Stream Capture
Streams RGB video from RealSense camera at 1280x720 resolution
Saves images to initial_images folder when 'S' key is pressed

Requirements:
- Intel RealSense camera connected
- pyrealsense2 library installed
- OpenCV installed
"""

import os
import cv2
import numpy as np
import glob
from cameras import RealSenseCamera

def get_latest_image_number(output_dir):
    """
    Get the latest image number from existing images in the output directory.
    Returns the next number to use for new images.
    """
    if not os.path.exists(output_dir):
        return 0
    
    # Find all existing realsense images
    pattern = os.path.join(output_dir, "realsense_image_*.jpg")
    existing_files = glob.glob(pattern)
    
    if not existing_files:
        return 0
    
    # Extract numbers from filenames and find the maximum
    max_number = 0
    for filepath in existing_files:
        filename = os.path.basename(filepath)
        # Extract number from filename like "realsense_image_000001.jpg"
        try:
            number_str = filename.replace("realsense_image_", "").replace(".jpg", "")
            number = int(number_str)
            max_number = max(max_number, number)
        except ValueError:
            continue
    
    return max_number

def main():
    print("=== RealSense RGB Stream Capture ===")
    print("Streaming RGB video at 1280x720 resolution")
    print("Press 'S' to save current frame")
    print("Press 'Q' to quit")
    print()
    
    # Create output directory
    output_dir = "initial_images"
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Images will be saved to: {os.path.abspath(output_dir)}")
    
    # Initialize RealSense camera
    try:
        camera = RealSenseCamera(capture_frequency=30, width=1280, height=720)
        print("✅ RealSense camera initialized successfully")
        print(f"   Resolution: 1280x720")
        print(f"   Frame rate: 30 FPS")
    except Exception as e:
        print(f"❌ Error initializing RealSense camera: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure RealSense camera is connected via USB")
        print("2. Install pyrealsense2: pip install pyrealsense2")
        print("3. Check camera permissions")
        print("4. Try running: sudo usermod -a -G video $USER")
        print("   Then logout and login again")
        return
    
    # Initialize frame counter from latest existing image
    frame_counter = get_latest_image_number(output_dir)
    print(f"📊 Starting frame counter from: {frame_counter + 1}")
    
    print(f"\n🎥 Starting RealSense video stream...")
    print("Controls:")
    print("  S - Save current frame")
    print("  Q - Quit")
    print()
    
    try:
        while True:
            # Get frame from camera
            frame = camera.get_frame()
            
            if frame is None:
                print("⚠️  No frame received from camera")
                continue
            
            # Display the frame
            cv2.imshow("RealSense RGB Stream (1280x720)", frame)
            
            # Check for key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                print("🛑 Quit requested by user")
                break
            elif key == ord('s') or key == ord('S'):
                # Save current frame
                frame_counter += 1
                filename = f"realsense_image_{frame_counter:06d}.jpg"
                filepath = os.path.join(output_dir, filename)
                
                # Save the frame
                success = cv2.imwrite(filepath, frame)
                
                if success:
                    print(f"💾 Saved frame {frame_counter}: {filepath}")
                    print(f"   Resolution: {frame.shape[1]}x{frame.shape[0]}")
                else:
                    print(f"❌ Failed to save frame {frame_counter}")
    
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        # Cleanup
        cv2.destroyAllWindows()
        camera.release()
        print(f"\n✅ Cleanup completed")
        print(f"📊 Total frames saved: {frame_counter}")
        if frame_counter > 0:
            print(f"📁 All images saved in: {output_dir}")

if __name__ == "__main__":
    main()
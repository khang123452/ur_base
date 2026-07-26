#!/usr/bin/env python3
"""
Simple Logitech webcam test - automatically finds and streams the camera
"""

import cv2
import numpy as np
import time
import os

def find_camera():
    """Find the working camera index"""
    print("Scanning for available cameras...")
    
    for i in range(10):
        try:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Found camera at index {i}: {frame.shape[1]}x{frame.shape[0]}")
                    cap.release()
                    return i
            cap.release()
        except:
            continue
    
    print("No working camera found!")
    return None

def stream_camera(camera_index):
    """Stream camera feed"""
    print(f"Starting camera stream from index {camera_index}...")
    
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Failed to open camera at index {camera_index}")
        return False
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Get actual properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Camera properties: {width}x{height} @ {fps} FPS")
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    save_dir = "logitech_test_frames"
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("Failed to read frame from camera")
                break
            
            # Check if frame is completely black
            if np.all(frame == 0):
                print(f"WARNING: Frame {frame_count} is completely black!")
            else:
                # Save every 10th frame for testing
                if frame_count % 10 == 0:
                    frame_path = os.path.join(save_dir, f"frame_{frame_count:06d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    print(f"Saved frame {frame_count}")
            
            # Display frame info
            frame_info = f"Frame: {frame_count} | Size: {frame.shape[1]}x{frame.shape[0]}"
            cv2.putText(frame, frame_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow(f"Logitech Camera Test (Index {camera_index})", frame)
            
            frame_count += 1
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = int(time.time())
                save_path = f"logitech_frame_{timestamp}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"Saved current frame to: {save_path}")
    
    except KeyboardInterrupt:
        print("\nStream interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Stream ended. Total frames: {frame_count}")
        print(f"Test frames saved to: {save_dir}/")
        return True

def main():
    print("Logitech Webcam Test Script")
    print("=" * 40)
    
    # Find camera
    camera_index = find_camera()
    
    if camera_index is None:
        print("No camera found!")
        return
    
    print(f"Using camera index: {camera_index}")
    
    # Start streaming
    success = stream_camera(camera_index)
    
    if success:
        print("Camera test completed successfully!")
    else:
        print("Camera test failed!")

if __name__ == "__main__":
    main()

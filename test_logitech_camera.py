#!/usr/bin/env python3
"""
Test script for Logitech webcam streaming
This script helps diagnose camera issues and test different camera indices
"""

import cv2
import numpy as np
import time
import os

def test_camera_indices():
    """Test different camera indices to find the Logitech webcam"""
    print("Testing camera indices...")
    
    for i in range(10):  # Test indices 0-9
        try:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Camera index {i}: SUCCESS - Resolution: {frame.shape[1]}x{frame.shape[0]}")
                    # Try to get camera properties
                    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    print(f"  Properties: {width}x{height} @ {fps} FPS")
                else:
                    print(f"Camera index {i}: FAILED - Cannot read frame")
            else:
                print(f"Camera index {i}: FAILED - Cannot open")
            cap.release()
        except Exception as e:
            print(f"Camera index {i}: ERROR - {e}")

def stream_camera(camera_index=0, save_frames=False):
    """Stream camera feed and optionally save frames"""
    print(f"Starting camera stream from index {camera_index}...")
    
    # Try different backends
    backends = [
        (cv2.CAP_V4L2, "V4L2"),
        (cv2.CAP_ANY, "ANY"),
        (cv2.CAP_GSTREAMER, "GStreamer"),
    ]
    
    cap = None
    backend_name = "Default"
    
    for backend, name in backends:
        try:
            cap = cv2.VideoCapture(camera_index, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    backend_name = name
                    print(f"Successfully opened camera with {name} backend")
                    break
                else:
                    cap.release()
                    cap = None
        except Exception as e:
            print(f"Failed to open with {name} backend: {e}")
            if cap:
                cap.release()
                cap = None
    
    if cap is None or not cap.isOpened():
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
    save_dir = "test_camera_frames"
    
    if save_frames:
        os.makedirs(save_dir, exist_ok=True)
        print(f"Frames will be saved to: {save_dir}/")
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("Failed to read frame from camera")
                break
            
            # Check if frame is completely black
            if np.all(frame == 0):
                print(f"WARNING: Frame {frame_count} is completely black!")
            
            # Display frame info
            frame_info = f"Frame: {frame_count} | Size: {frame.shape[1]}x{frame.shape[0]} | Backend: {backend_name}"
            cv2.putText(frame, frame_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow(f"Logitech Camera Test (Index {camera_index})", frame)
            
            # Save frame if requested
            if save_frames:
                frame_path = os.path.join(save_dir, f"frame_{frame_count:06d}.jpg")
                cv2.imwrite(frame_path, frame)
                if frame_count % 30 == 0:  # Print every 30 frames
                    print(f"Saved frame {frame_count}")
            
            frame_count += 1
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = int(time.time())
                save_path = f"camera_test_frame_{timestamp}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"Saved current frame to: {save_path}")
    
    except KeyboardInterrupt:
        print("\nStream interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Stream ended. Total frames: {frame_count}")
        return True

def main():
    print("Logitech Webcam Test Script")
    print("=" * 40)
    
    # First, test all camera indices
    test_camera_indices()
    
    print("\n" + "=" * 40)
    
    # Ask user which camera to test
    try:
        camera_index = int(input("Enter camera index to test (0-9): "))
    except ValueError:
        camera_index = 0
        print("Invalid input, using camera index 0")
    
    # Ask if user wants to save frames
    save_choice = input("Save frames during test? (y/n): ").lower().strip()
    save_frames = save_choice in ['y', 'yes']
    
    # Start streaming
    success = stream_camera(camera_index, save_frames)
    
    if success:
        print("Camera test completed successfully!")
    else:
        print("Camera test failed!")

if __name__ == "__main__":
    main()

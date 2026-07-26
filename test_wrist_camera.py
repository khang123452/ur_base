#!/usr/bin/env python3
"""
Test script specifically for the wrist camera (Logitech) used in main7.py
"""

import cv2
import numpy as np
import time
import os

def test_wrist_camera():
    """Test the wrist camera specifically"""
    print("Testing Logitech wrist camera (index 6)...")
    
    # Use the same camera ID as in main7.py
    camera_id = 6
    
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Failed to open wrist camera at index {camera_id}")
        return False
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Get actual properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Wrist camera properties: {width}x{height} @ {fps} FPS")
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    save_dir = "wrist_camera_test"
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("Failed to read frame from wrist camera")
                break
            
            # Check if frame is completely black
            if np.all(frame == 0):
                print(f"WARNING: Frame {frame_count} is completely black!")
            else:
                # Save every 5th frame for testing
                if frame_count % 5 == 0:
                    frame_path = os.path.join(save_dir, f"wrist_frame_{frame_count:06d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    print(f"Saved wrist frame {frame_count}")
            
            # Display frame info
            frame_info = f"Wrist Camera Frame: {frame_count} | Size: {frame.shape[1]}x{frame.shape[0]}"
            cv2.putText(frame, frame_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow("Logitech Wrist Camera Test", frame)
            
            frame_count += 1
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = int(time.time())
                save_path = f"wrist_camera_frame_{timestamp}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"Saved current wrist frame to: {save_path}")
    
    except KeyboardInterrupt:
        print("\nWrist camera test interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Wrist camera test ended. Total frames: {frame_count}")
        print(f"Test frames saved to: {save_dir}/")
        return True

def main():
    print("Logitech Wrist Camera Test")
    print("=" * 40)
    
    success = test_wrist_camera()
    
    if success:
        print("Wrist camera test completed successfully!")
    else:
        print("Wrist camera test failed!")

if __name__ == "__main__":
    main()

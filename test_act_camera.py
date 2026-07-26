#!/usr/bin/env python3
"""
Test script for Intel RealSense camera - streams 224x224 RGB images (ACT format)
"""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np
import time
from camera import RealSenseCamera

# ACT format requires 224x224 images
ACT_IMAGE_SIZE = 224
CROP_SIZE = 720  # Crop to 720x720 square before resizing

def check_opencv_gui():
    """Check if OpenCV GUI functions are available."""
    try:
        test_window = "test_gui"
        cv2.namedWindow(test_window, cv2.WINDOW_NORMAL)
        cv2.destroyWindow(test_window)
        return True
    except cv2.error:
        return False

def stream_realsense_act():
    """Stream RealSense camera feed resized to 224x224 (ACT format)"""
    print("Intel RealSense Camera Test - ACT Format (224x224)")
    print("=" * 60)
    
    GUI_AVAILABLE = check_opencv_gui()
    if not GUI_AVAILABLE:
        print("Warning: OpenCV GUI not available. Frames will be saved to files instead.")
    
    # Initialize RealSense camera
    # Capture at native resolution, then resize to 224x224
    print("Initializing RealSense camera...")
    try:
        # Use 1280x720 as native resolution (common for RealSense)
        camera = RealSenseCamera(
            capture_frequency=30,
            width=1280,
            height=720
        )
        print("RealSense camera initialized successfully!")
    except Exception as e:
        print(f"Error initializing RealSense camera: {e}")
        print("Please check camera connection and try again.")
        return False
    
    print(f"Camera native resolution: 1280x720")
    print(f"Crop size: {CROP_SIZE}x{CROP_SIZE} (center square)")
    print(f"Final resolution: {ACT_IMAGE_SIZE}x{ACT_IMAGE_SIZE} (ACT format)")
    print("Press 'q' to quit, 's' to save current frame")
    print("=" * 60)
    
    frame_count = 0
    save_dir = "realsense_act_test_frames"
    os.makedirs(save_dir, exist_ok=True)
    
    fps_start_time = time.time()
    fps_counter = 0
    fps = 0
    
    try:
        while True:
            # Get frame from camera (RGB/BGR format)
            try:
                frame = camera.get_frame(depth=False)
            except Exception as e:
                print(f"Error reading frame: {e}")
                try:
                    camera.recover()
                    print("Attempted camera recovery...")
                except:
                    pass
                time.sleep(0.1)
                continue
            
            if frame is None:
                print("Received None frame")
                continue
            
            # Get original frame dimensions
            orig_h, orig_w = frame.shape[:2]
            
            # Crop to center square (720x720)
            # Calculate crop coordinates to keep center point
            crop_size = min(CROP_SIZE, orig_w, orig_h)
            start_x = (orig_w - crop_size) // 2
            start_y = (orig_h - crop_size) // 2
            
            # Crop the center square
            frame_cropped = frame[start_y:start_y + crop_size, start_x:start_x + crop_size]
            
            # Resize cropped square to 224x224 (ACT format requirement)
            frame_224 = cv2.resize(frame_cropped, (ACT_IMAGE_SIZE, ACT_IMAGE_SIZE))
            
            # Calculate FPS
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()
            
            # Add info overlay
            info_text = [
                f"Original: {orig_w}x{orig_h}",
                f"Cropped: {crop_size}x{crop_size} (center)",
                f"Display: {ACT_IMAGE_SIZE}x{ACT_IMAGE_SIZE} (ACT format)",
                f"Frame: {frame_count}",
                f"FPS: {fps}"
            ]
            
            # Create display frame with info
            display_frame = frame_224.copy()
            y_offset = 20
            for i, text in enumerate(info_text):
                cv2.putText(display_frame, text, (10, y_offset + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw border to show ACT format size
            cv2.rectangle(display_frame, (0, 0), 
                         (ACT_IMAGE_SIZE - 1, ACT_IMAGE_SIZE - 1), 
                         (0, 255, 0), 2)
            
            # Display frame
            if GUI_AVAILABLE:
                cv2.imshow("RealSense Camera - ACT Format (224x224)", display_frame)
            else:
                # Save frame if GUI not available
                if frame_count % 30 == 0:  # Save every 30 frames
                    frame_path = os.path.join(save_dir, f"frame_{frame_count:06d}.jpg")
                    cv2.imwrite(frame_path, frame_224)
                    print(f"Saved frame {frame_count} to {frame_path}")
            
            frame_count += 1
            
            # Handle key presses
            if GUI_AVAILABLE:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = int(time.time())
                    save_path = os.path.join(save_dir, f"act_frame_{timestamp}.jpg")
                    cv2.imwrite(save_path, frame_224)
                    print(f"Saved current frame to: {save_path}")
            else:
                # For headless mode, check for Ctrl+C
                time.sleep(0.033)  # ~30 FPS
    
    except KeyboardInterrupt:
        print("\nStream interrupted by user (Ctrl+C)")
    
    except Exception as e:
        print(f"Error during streaming: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        try:
            camera.release()
            print("Camera released")
        except:
            pass
        
        if GUI_AVAILABLE:
            cv2.destroyAllWindows()
        
        print(f"Stream ended. Total frames: {frame_count}")
        print(f"Test frames saved to: {save_dir}/")
        return True

def main():
    """Main function"""
    try:
        success = stream_realsense_act()
        if success:
            print("\nCamera test completed successfully!")
        else:
            print("\nCamera test failed!")
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


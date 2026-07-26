#!/usr/bin/env python3
"""
RGB Stream Capture
Streams RGB video from RealSense camera (or webcam fallback) at 1280x720 resolution
Saves images to initial_images folder when 'S' key is pressed
"""

import os
import cv2
import numpy as np

def main():
    print("=== RGB Stream Capture ===")
    print("Streaming RGB video at 1280x720 resolution")
    print("Press 'S' to save current frame")
    print("Press 'Q' to quit")
    print()
    
    # Create output directory
    output_dir = "initial_images"
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Images will be saved to: {os.path.abspath(output_dir)}")
    
    # Try to initialize RealSense camera first
    camera = None
    camera_type = "Unknown"
    
    try:
        from cameras import RealSenseCamera
        camera = RealSenseCamera(capture_frequency=30, width=1280, height=720)
        camera_type = "RealSense"
        print("✅ RealSense camera initialized successfully")
    except Exception as e:
        print(f"⚠️  RealSense camera not available: {e}")
        print("🔄 Trying webcam fallback...")
        
        # Fallback to regular webcam
        try:
            # Try to open webcam
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise Exception("Could not open webcam")
            
            # Set webcam resolution to 1280x720
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Verify resolution was set
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"✅ Webcam initialized successfully")
            print(f"   Resolution: {actual_width}x{actual_height}")
            camera_type = "Webcam"
            
        except Exception as e2:
            print(f"❌ Error initializing webcam: {e2}")
            print("Please check camera connection and try again.")
            return
    
    # Frame counter for naming saved images
    frame_counter = 0
    
    print(f"\n🎥 Starting video stream with {camera_type}...")
    print("Controls:")
    print("  S - Save current frame")
    print("  Q - Quit")
    print()
    
    try:
        while True:
            # Get frame from camera
            if camera_type == "RealSense":
                frame = camera.get_frame()
            else:
                # Webcam
                ret, frame = cap.read()
                if not ret:
                    print("⚠️  No frame received from webcam")
                    continue
            
            if frame is None:
                print("⚠️  No frame received from camera")
                continue
            
            # Display the frame
            cv2.imshow(f"RGB Stream ({camera_type}) - 1280x720", frame)
            
            # Check for key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                print("🛑 Quit requested by user")
                break
            elif key == ord('s') or key == ord('S'):
                # Save current frame
                frame_counter += 1
                filename = f"image_{frame_counter:06d}.jpg"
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
        if camera_type == "RealSense":
            camera.release()
        else:
            cap.release()
        print(f"\n✅ Cleanup completed")
        print(f"📊 Total frames saved: {frame_counter}")
        if frame_counter > 0:
            print(f"📁 All images saved in: {output_dir}")

if __name__ == "__main__":
    main()

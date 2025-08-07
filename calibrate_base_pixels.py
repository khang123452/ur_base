#!/usr/bin/env python3
"""
Calibration tool for manually defining R1 and R2 base pixel coordinates.
This tool allows you to click on the image stream to set the exact pixel coordinates
for the robot bases.
"""

import numpy as np
import cv2
import json
import os
from cameras import RealSenseCamera

# Global variables for mouse callback
clicked_points = []
current_point_name = "R1_BASE"
calibration_complete = False

def mouse_callback(event, x, y, flags, param):
    """Mouse callback function to capture clicks."""
    global clicked_points, current_point_name, calibration_complete
    
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((current_point_name, x, y))
        print(f"Clicked {current_point_name} at pixel coordinates: ({x}, {y})")
        
        if current_point_name == "R1_BASE":
            current_point_name = "R2_BASE"
            print("Now click on R2_BASE location...")
        elif current_point_name == "R2_BASE":
            calibration_complete = True
            print("Calibration complete!")

def draw_instructions(frame):
    """Draw instructions on the frame."""
    instructions = [
        "CALIBRATION MODE",
        f"Click on {current_point_name} location",
        "Press 'r' to reset",
        "Press 'q' to quit"
    ]
    
    for i, instruction in enumerate(instructions):
        cv2.putText(frame, instruction, (10, 30 + i * 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def draw_clicked_points(frame):
    """Draw the clicked points on the frame."""
    for point_name, x, y in clicked_points:
        if point_name == "R1_BASE":
            color = (0, 255, 0)  # Green
        else:
            color = (255, 0, 0)  # Red
            
        cv2.circle(frame, (x, y), 10, color, -1)
        cv2.circle(frame, (x, y), 15, color, 2)
        cv2.putText(frame, point_name, (x + 20, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def save_calibration(points):
    """Save the calibration points to a JSON file."""
    calibration_data = {
        "R1_BASE_PIXELS": [points[0][1], points[0][2]],  # (x, y) for R1
        "R2_BASE_PIXELS": [points[1][1], points[1][2]],  # (x, y) for R2
        "timestamp": str(np.datetime64('now')),
        "camera_resolution": [1280, 720]
    }
    
    # Save to calibration directory
    os.makedirs("calibration", exist_ok=True)
    calibration_file = "calibration/base_pixel_coordinates.json"
    
    with open(calibration_file, 'w') as f:
        json.dump(calibration_data, f, indent=2)
    
    print(f"Calibration saved to: {calibration_file}")
    print(f"R1_BASE_PIXELS: {calibration_data['R1_BASE_PIXELS']}")
    print(f"R2_BASE_PIXELS: {calibration_data['R2_BASE_PIXELS']}")

def load_calibration():
    """Load existing calibration if available."""
    calibration_file = "calibration/base_pixel_coordinates.json"
    if os.path.exists(calibration_file):
        with open(calibration_file, 'r') as f:
            data = json.load(f)
        print(f"Loaded existing calibration:")
        print(f"R1_BASE_PIXELS: {data['R1_BASE_PIXELS']}")
        print(f"R2_BASE_PIXELS: {data['R2_BASE_PIXELS']}")
        return data
    return None

def calibrate_base_pixels():
    """Main calibration function."""
    global clicked_points, current_point_name, calibration_complete
    
    # Check for existing calibration
    existing_calibration = load_calibration()
    if existing_calibration:
        response = input("Existing calibration found. Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Using existing calibration.")
            return existing_calibration
    
    # Initialize camera
    print("Initializing camera...")
    camera = RealSenseCamera(capture_frequency=30, width=1280, height=720)
    
    # Create window and set mouse callback
    window_name = "Base Pixel Calibration"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("Calibration started!")
    print("Click on R1_BASE location (green robot base)...")
    
    while True:
        # Get frame from camera
        frame = camera.get_frame()
        if frame is None:
            print("Error: Could not get frame from camera")
            break
        
        # Draw instructions and clicked points
        draw_instructions(frame)
        draw_clicked_points(frame)
        
        # Show frame
        cv2.imshow(window_name, frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Calibration cancelled.")
            break
        elif key == ord('r'):
            # Reset calibration
            clicked_points = []
            current_point_name = "R1_BASE"
            calibration_complete = False
            print("Calibration reset. Click on R1_BASE location...")
        elif calibration_complete:
            # Save calibration and exit
            save_calibration(clicked_points)
            break
    
    # Cleanup
    camera.release()
    cv2.destroyAllWindows()
    
    if calibration_complete:
        return {
            "R1_BASE_PIXELS": [clicked_points[0][1], clicked_points[0][2]],
            "R2_BASE_PIXELS": [clicked_points[1][1], clicked_points[1][2]]
        }
    else:
        return None

if __name__ == "__main__":
    print("=== Robot Base Pixel Calibration Tool ===")
    print("This tool helps you manually define the pixel coordinates")
    print("for R1_BASE and R2_BASE by clicking on the image stream.")
    print()
    
    calibration = calibrate_base_pixels()
    
    if calibration:
        print("\n✅ Calibration completed successfully!")
        print(f"R1_BASE_PIXELS: {calibration['R1_BASE_PIXELS']}")
        print(f"R2_BASE_PIXELS: {calibration['R2_BASE_PIXELS']}")
        print("\nYou can now use these coordinates in the main script.")
    else:
        print("\n❌ Calibration was not completed.") 
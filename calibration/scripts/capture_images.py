#!/usr/bin/env python3
"""
RealSense RGB Camera Image Capture for Calibration
Captures images of calibration board for camera calibration.
"""

import cv2
import numpy as np
import os
import sys
import time
import yaml
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.calibration_utils import RealSenseCamera, CalibrationUtils
from utils.image_processing import preprocess_image, analyze_image_quality


def load_config(config_path: str = "configs/camera_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def capture_calibration_images(config: dict, camera: RealSenseCamera):
    """
    Capture calibration images with interactive feedback.
    
    Args:
        config: Configuration dictionary
        camera: RealSense camera object
    """
    # Get configuration parameters
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    num_images = config['calibration']['capture']['num_images']
    delay = config['calibration']['capture']['delay_between_captures']
    min_corners = config['calibration']['capture']['min_detected_corners']
    
    # Create output directories
    raw_dir = config['output']['raw_images_dir']
    processed_dir = config['output']['processed_images_dir']
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"Starting calibration image capture...")
    print(f"Pattern size: {pattern_size[0]}x{pattern_size[1]} internal corners")
    print(f"Target images: {num_images}")
    print(f"Press 'c' to capture, 'q' to quit")
    print(f"Make sure the checkerboard is fully visible and well-lit!")
    print("-" * 50)
    
    captured_images = []
    image_count = 0
    
    while image_count < num_images:
        # Get frame from camera
        frame = camera.get_frame()
        
        # Preprocess frame
        processed_frame = preprocess_image(
            frame,
            denoise=config['processing']['preprocessing']['denoise'],
            sharpen=config['processing']['preprocessing']['sharpen'],
            contrast_enhancement=config['processing']['preprocessing']['contrast_enhancement']
        )
        
        # Try to detect checkerboard
        ret, corners = CalibrationUtils.detect_checkerboard(processed_frame, pattern_size)
        
        # Create display frame
        display_frame = frame.copy()
        
        if ret:
            # Draw detected corners
            cv2.drawChessboardCorners(display_frame, pattern_size, corners, True)
            cv2.putText(display_frame, "Checkerboard Detected!", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(display_frame, "No checkerboard detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Add instructions
        cv2.putText(display_frame, f"Images captured: {image_count}/{num_images}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press 'c' to capture, 'q' to quit", (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Calibration Capture', display_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("Capture cancelled by user")
            break
        elif key == ord('c') and ret:
            # Check if enough corners are detected
            if len(corners) >= min_corners:
                # Save images
                image_filename = f"camera_0_image_{image_count:03d}.png"
                raw_path = os.path.join(raw_dir, image_filename)
                processed_path = os.path.join(processed_dir, image_filename)
                
                cv2.imwrite(raw_path, frame)
                cv2.imwrite(processed_path, processed_frame)
                
                # Analyze image quality
                quality = analyze_image_quality(frame)
                
                print(f"Captured image {image_count + 1}/{num_images}: {image_filename}")
                print(f"  Quality: {'Good' if quality['is_suitable'] else 'Poor'}")
                print(f"  Brightness: {quality['brightness']:.1f}")
                print(f"  Sharpness: {quality['sharpness']:.1f}")
                
                captured_images.append({
                    'raw_path': raw_path,
                    'processed_path': processed_path,
                    'corners': corners,
                    'quality': quality
                })
                
                image_count += 1
                
                # Wait before next capture
                time.sleep(delay)
            else:
                print(f"Not enough corners detected ({len(corners)} < {min_corners})")
        elif key == ord('c') and not ret:
            print("No checkerboard detected. Please position the board properly.")
    
    cv2.destroyAllWindows()
    
    print(f"\nCapture complete! {len(captured_images)} images captured.")
    
    # Create quality report
    if captured_images:
        images = [img['raw_path'] for img in captured_images]
        qualities = [img['quality'] for img in captured_images]
        
        from utils.image_processing import create_quality_report, save_quality_report
        html_report = create_quality_report(images, qualities)
        report_path = os.path.join(config['output']['results_dir'], 'validation', 
                                 f'quality_report_{int(time.time())}.html')
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        save_quality_report(html_report, report_path)
    
    return captured_images


def main():
    """Main function for image capture."""
    try:
        # Load configuration
        config = load_config()
        
        # Initialize camera
        print("Initializing RealSense camera...")
        camera = RealSenseCamera()
        
        # Capture images
        captured_images = capture_calibration_images(config, camera)
        
        # Cleanup
        camera.release()
        
        if captured_images:
            print(f"\nSuccessfully captured {len(captured_images)} calibration images.")
            print("You can now run the calibration script:")
            print("python scripts/calibrate_intrinsics.py")
        else:
            print("No images were captured.")
            
    except Exception as e:
        print(f"Error during image capture: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
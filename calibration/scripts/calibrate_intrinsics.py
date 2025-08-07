#!/usr/bin/env python3
"""
RealSense RGB Camera Intrinsic Calibration
Computes camera intrinsic parameters from calibration images.
"""

import cv2
import numpy as np
import os
import sys
import yaml
import json
import time
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.calibration_utils import CalibrationUtils
from utils.image_processing import create_calibration_summary


def load_config(config_path: str = "configs/camera_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_calibration_images(config: dict) -> list:
    """
    Load calibration images and detect checkerboard patterns.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of dictionaries containing image data and detected corners
    """
    processed_dir = config['output']['processed_images_dir']
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    
    # Get all image files
    image_files = [f for f in os.listdir(processed_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    if not image_files:
        raise ValueError(f"No images found in {processed_dir}")
    
    print(f"Found {len(image_files)} images for calibration")
    print(f"Detecting checkerboard patterns ({pattern_size[0]}x{pattern_size[1]} internal corners)...")
    
    calibration_data = []
    
    for image_file in tqdm(image_files, desc="Processing images"):
        image_path = os.path.join(processed_dir, image_file)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Warning: Could not load image {image_file}")
            continue
        
        # Detect checkerboard
        ret, corners = CalibrationUtils.detect_checkerboard(image, pattern_size)
        
        if ret:
            calibration_data.append({
                'image_path': image_path,
                'image': image,
                'corners': corners,
                'image_size': (image.shape[1], image.shape[0])
            })
        else:
            print(f"Warning: No checkerboard detected in {image_file}")
    
    print(f"Successfully detected checkerboard in {len(calibration_data)} images")
    
    if len(calibration_data) < 5:
        raise ValueError("Not enough images with detected checkerboards for calibration (minimum 5)")
    
    return calibration_data


def calibrate_camera_intrinsics(calibration_data: list, config: dict) -> dict:
    """
    Perform camera intrinsic calibration.
    
    Args:
        calibration_data: List of calibration data dictionaries
        config: Configuration dictionary
        
    Returns:
        Dictionary containing calibration results
    """
    print("Performing camera intrinsic calibration...")
    
    # Get calibration parameters
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    square_size = config['calibration']['checkerboard']['square_size']
    flags = config['calibration']['flags']
    
    # Create object points
    objp = CalibrationUtils.create_object_points(pattern_size, square_size)
    
    # Prepare data for calibration
    object_points = []
    image_points = []
    image_size = calibration_data[0]['image_size']
    
    for data in calibration_data:
        object_points.append(objp)
        image_points.append(data['corners'])
    
    # Perform calibration
    camera_matrix, dist_coeffs, rvecs, tvecs = CalibrationUtils.calibrate_camera(
        object_points, image_points, image_size, flags
    )
    
    # Calculate reprojection error
    reprojection_error = CalibrationUtils.calculate_reprojection_error(
        object_points, image_points, camera_matrix, dist_coeffs, rvecs, tvecs
    )
    
    # Create results dictionary
    results = {
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'rvecs': rvecs,
        'tvecs': tvecs,
        'reprojection_error': reprojection_error,
        'image_size': image_size,
        'num_images': len(calibration_data),
        'pattern_size': pattern_size,
        'square_size': square_size
    }
    
    return results


def save_calibration_results(results: dict, config: dict):
    """
    Save calibration results to files.
    
    Args:
        results: Calibration results dictionary
        config: Configuration dictionary
    """
    results_dir = config['output']['results_dir']
    intrinsics_dir = os.path.join(results_dir, 'intrinsics')
    os.makedirs(intrinsics_dir, exist_ok=True)
    
    # Save calibration parameters
    output_path = os.path.join(intrinsics_dir, 'camera_0_intrinsics.json')
    CalibrationUtils.save_calibration_results(
        results['camera_matrix'],
        results['dist_coeffs'],
        results['image_size'],
        results['reprojection_error'],
        output_path
    )
    
    # Save OpenCV format (for compatibility)
    cv2_path = os.path.join(intrinsics_dir, 'camera_0_intrinsics.xml')
    fs = cv2.FileStorage(cv2_path, cv2.FILE_STORAGE_WRITE)
    fs.write('camera_matrix', results['camera_matrix'])
    fs.write('dist_coeffs', results['dist_coeffs'])
    fs.write('image_size', np.array(results['image_size']))
    fs.write('reprojection_error', results['reprojection_error'])
    fs.release()
    
    print(f"Calibration results saved to:")
    print(f"  JSON: {output_path}")
    print(f"  XML: {cv2_path}")


def create_undistorted_images(calibration_data: list, results: dict, config: dict):
    """
    Create undistorted versions of calibration images for validation.
    
    Args:
        calibration_data: List of calibration data dictionaries
        results: Calibration results dictionary
        config: Configuration dictionary
    """
    if not config['output']['save_undistorted_images']:
        return
    
    print("Creating undistorted images...")
    
    # Get optimal camera matrix
    h, w = results['image_size'][1], results['image_size'][0]
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        results['camera_matrix'], results['dist_coeffs'], (w, h), 1, (w, h)
    )
    
    # Create output directory
    undistorted_dir = os.path.join(config['output']['results_dir'], 'validation', 'undistorted')
    os.makedirs(undistorted_dir, exist_ok=True)
    
    for i, data in enumerate(tqdm(calibration_data, desc="Creating undistorted images")):
        # Undistort image
        undistorted = cv2.undistort(
            data['image'], results['camera_matrix'], results['dist_coeffs'], 
            None, new_camera_matrix
        )
        
        # Crop to ROI
        x, y, w, h = roi
        undistorted = undistorted[y:y+h, x:x+w]
        
        # Save undistorted image
        output_path = os.path.join(undistorted_dir, f"undistorted_{i:03d}.png")
        cv2.imwrite(output_path, undistorted)
    
    print(f"Undistorted images saved to: {undistorted_dir}")


def create_calibration_visualization(calibration_data: list, results: dict, config: dict):
    """
    Create visualization of calibration results.
    
    Args:
        calibration_data: List of calibration data dictionaries
        results: Calibration results dictionary
        config: Configuration dictionary
    """
    if not config['output']['save_calibration_visualization']:
        return
    
    print("Creating calibration visualization...")
    
    # Create output directory
    viz_dir = os.path.join(config['output']['results_dir'], 'validation', 'visualization')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Create visualization for first few images
    num_viz = min(5, len(calibration_data))
    
    for i in range(num_viz):
        data = calibration_data[i]
        
        # Create visualization
        from utils.image_processing import create_calibration_visualization
        viz_image = create_calibration_visualization(
            data['image'],
            data['corners'],
            results['pattern_size'],
            results['camera_matrix'],
            results['dist_coeffs'],
            results['rvecs'][i],
            results['tvecs'][i]
        )
        
        # Save visualization
        output_path = os.path.join(viz_dir, f"calibration_viz_{i:03d}.png")
        cv2.imwrite(output_path, viz_image)
    
    print(f"Calibration visualizations saved to: {viz_dir}")


def main():
    """Main function for intrinsic calibration."""
    try:
        # Load configuration
        config = load_config()
        
        # Load calibration images
        calibration_data = load_calibration_images(config)
        
        # Perform calibration
        results = calibrate_camera_intrinsics(calibration_data, config)
        
        # Print calibration summary
        summary = create_calibration_summary(
            results['camera_matrix'],
            results['dist_coeffs'],
            results['reprojection_error'],
            results['num_images'],
            results['pattern_size']
        )
        print(summary)
        
        # Save results
        save_calibration_results(results, config)
        
        # Create undistorted images
        create_undistorted_images(calibration_data, results, config)
        
        # Create visualization
        create_calibration_visualization(calibration_data, results, config)
        
        # Quality assessment
        print("\nQuality Assessment:")
        if results['reprojection_error'] < 1.0:
            print("✓ Reprojection error is good (< 1.0 pixels)")
        else:
            print("✗ Reprojection error is high (>= 1.0 pixels)")
            print("  Consider capturing more images or improving image quality")
        
        if results['num_images'] >= 10:
            print("✓ Sufficient number of images (>= 10)")
        else:
            print("✗ Limited number of images (< 10)")
            print("  Consider capturing more images for better calibration")
        
        print(f"\nCalibration completed successfully!")
        print(f"Results saved to: {config['output']['results_dir']}")
        
    except Exception as e:
        print(f"Error during calibration: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
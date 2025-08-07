#!/usr/bin/env python3
"""
RealSense RGB Camera Calibration Validation
Validates calibration results and creates comprehensive reports.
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
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.calibration_utils import CalibrationUtils, RealSenseCamera
from utils.image_processing import analyze_image_quality


def load_config(config_path: str = "/home/kngn/Echo-Yolo/Echo/calibration/configs/camera_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_calibration_results(config: dict) -> dict:
    """
    Load calibration results from saved files.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Calibration results dictionary
    """
    results_dir = config['output']['results_dir']
    intrinsics_path = os.path.join(results_dir, 'intrinsics', 'camera_0_intrinsics.json')
    
    if not os.path.exists(intrinsics_path):
        raise FileNotFoundError(f"Calibration results not found at {intrinsics_path}")
    
    return CalibrationUtils.load_calibration_results(intrinsics_path)


def test_live_calibration(camera: RealSenseCamera, results: dict, config: dict):
    """
    Test calibration with live camera feed.
    
    Args:
        camera: RealSense camera object
        results: Calibration results dictionary
        config: Configuration dictionary
    """
    print("Testing calibration with live camera feed...")
    print("Press 'q' to quit, 's' to save test image")
    
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    
    test_images = []
    
    while True:
        # Get frame
        frame = camera.get_frame()
        
        # Try to detect checkerboard
        ret, corners = CalibrationUtils.detect_checkerboard(frame, pattern_size)
        
        # Create display frame
        display_frame = frame.copy()
        
        if ret:
            # Draw detected corners
            cv2.drawChessboardCorners(display_frame, pattern_size, corners, True)
            
            # Calculate pose
            objp = CalibrationUtils.create_object_points(
                pattern_size, config['calibration']['checkerboard']['square_size']
            )
            
            # Solve PnP
            ret_pnp, rvec, tvec = cv2.solvePnP(
                objp, corners, results['camera_matrix'], results['dist_coeffs']
            )
            
            if ret_pnp:
                # Draw coordinate axes
                axis_length = 0.1  # 10cm
                axis_points = np.float32([[0, 0, 0], [axis_length, 0, 0], 
                                        [0, axis_length, 0], [0, 0, axis_length]])
                
                imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, 
                                            results['camera_matrix'], results['dist_coeffs'])
                
                origin = tuple(map(int, imgpts[0].ravel()))
                point_x = tuple(map(int, imgpts[1].ravel()))
                point_y = tuple(map(int, imgpts[2].ravel()))
                point_z = tuple(map(int, imgpts[3].ravel()))
                
                cv2.line(display_frame, origin, point_x, (0, 0, 255), 3)  # X-axis (red)
                cv2.line(display_frame, origin, point_y, (0, 255, 0), 3)  # Y-axis (green)
                cv2.line(display_frame, origin, point_z, (255, 0, 0), 3)  # Z-axis (blue)
                
                cv2.putText(display_frame, "Calibration Working!", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "Pose estimation failed", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(display_frame, "No checkerboard detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Add instructions
        cv2.putText(display_frame, "Press 'q' to quit, 's' to save test image", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Calibration Validation', display_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s') and ret:
            # Save test image
            test_dir = os.path.join(config['output']['results_dir'], 'validation', 'test_images')
            os.makedirs(test_dir, exist_ok=True)
            
            timestamp = int(time.time())
            test_path = os.path.join(test_dir, f"test_image_{timestamp}.png")
            cv2.imwrite(test_path, frame)
            
            test_images.append({
                'path': test_path,
                'corners': corners,
                'quality': analyze_image_quality(frame)
            })
            
            print(f"Test image saved: {test_path}")
    
    cv2.destroyAllWindows()
    return test_images


def create_validation_report(results: dict, test_images: list, config: dict):
    """
    Create comprehensive validation report.
    
    Args:
        results: Calibration results dictionary
        test_images: List of test image data
        config: Configuration dictionary
    """
    print("Creating validation report...")
    
    # Create output directory
    validation_dir = os.path.join(config['output']['results_dir'], 'validation')
    os.makedirs(validation_dir, exist_ok=True)
    
    # Generate report content
    report_content = f"""
    <html>
    <head>
        <title>Calibration Validation Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .section {{ margin: 20px 0; }}
            .metric {{ margin: 10px 0; }}
            .good {{ color: green; }}
            .warning {{ color: orange; }}
            .error {{ color: red; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h1>RealSense Camera Calibration Validation Report</h1>
        <p>Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="section">
            <h2>Calibration Parameters</h2>
            <table>
                <tr><th>Parameter</th><th>Value</th></tr>
                <tr><td>Image Size</td><td>{results['image_size'][0]}x{results['image_size'][1]}</td></tr>
                <tr><td>Focal Length (fx)</td><td>{results['camera_matrix'][0, 0]:.2f}</td></tr>
                <tr><td>Focal Length (fy)</td><td>{results['camera_matrix'][1, 1]:.2f}</td></tr>
                <tr><td>Principal Point (cx)</td><td>{results['camera_matrix'][0, 2]:.2f}</td></tr>
                <tr><td>Principal Point (cy)</td><td>{results['camera_matrix'][1, 2]:.2f}</td></tr>
                <tr><td>Reprojection Error</td><td class="{'good' if results['reprojection_error'] < 1.0 else 'warning'}">{results['reprojection_error']:.4f} pixels</td></tr>
                <tr><td>Number of Images</td><td>{results['num_images']}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>Distortion Coefficients</h2>
            <table>
                <tr><th>Coefficient</th><th>Value</th></tr>
                <tr><td>k1 (Radial)</td><td>{results['dist_coeffs'][0, 0]:.6f}</td></tr>
                <tr><td>k2 (Radial)</td><td>{results['dist_coeffs'][0, 1]:.6f}</td></tr>
                <tr><td>p1 (Tangential)</td><td>{results['dist_coeffs'][0, 2]:.6f}</td></tr>
                <tr><td>p2 (Tangential)</td><td>{results['dist_coeffs'][0, 3]:.6f}</td></tr>
                <tr><td>k3 (Radial)</td><td>{results['dist_coeffs'][0, 4]:.6f}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>Quality Assessment</h2>
            <ul>
                <li class="{'good' if results['reprojection_error'] < 1.0 else 'warning'}">
                    Reprojection Error: {results['reprojection_error']:.4f} pixels 
                    ({'Good' if results['reprojection_error'] < 1.0 else 'Acceptable' if results['reprojection_error'] < 2.0 else 'Poor'})
                </li>
                <li class="{'good' if results['num_images'] >= 10 else 'warning'}">
                    Number of Images: {results['num_images']} 
                    ({'Sufficient' if results['num_images'] >= 10 else 'Limited'})
                </li>
                <li class="{'good' if abs(results['camera_matrix'][0, 0] - results['camera_matrix'][1, 1]) < 50 else 'warning'}">
                    Aspect Ratio: {results['camera_matrix'][0, 0] / results['camera_matrix'][1, 1]:.3f}
                    ({'Good' if abs(results['camera_matrix'][0, 0] - results['camera_matrix'][1, 1]) < 50 else 'Check'})
                </li>
            </ul>
        </div>
    """
    
    if test_images:
        report_content += """
        <div class="section">
            <h2>Live Test Results</h2>
            <table>
                <tr><th>Test Image</th><th>Brightness</th><th>Sharpness</th><th>Quality</th></tr>
        """
        
        for test_img in test_images:
            quality = test_img['quality']
            quality_class = "good" if quality['is_suitable'] else "warning"
            quality_text = "Good" if quality['is_suitable'] else "Poor"
            
            report_content += f"""
                <tr>
                    <td>{os.path.basename(test_img['path'])}</td>
                    <td>{quality['brightness']:.1f}</td>
                    <td>{quality['sharpness']:.1f}</td>
                    <td class="{quality_class}">{quality_text}</td>
                </tr>
            """
        
        report_content += """
            </table>
        </div>
        """
    
    report_content += """
        <div class="section">
            <h2>Recommendations</h2>
            <ul>
    """
    
    if results['reprojection_error'] >= 1.0:
        report_content += "<li>Consider capturing more calibration images with better quality</li>"
    
    if results['num_images'] < 10:
        report_content += "<li>Capture more images (recommended: 15-30) for better calibration</li>"
    
    if abs(results['camera_matrix'][0, 0] - results['camera_matrix'][1, 1]) >= 50:
        report_content += "<li>Check if the camera sensor has square pixels</li>"
    
    report_content += """
            </ul>
        </div>
    </body>
    </html>
    """
    
    # Save report
    report_path = os.path.join(validation_dir, f'validation_report_{int(time.time())}.html')
    with open(report_path, 'w') as f:
        f.write(report_content)
    
    print(f"Validation report saved to: {report_path}")


def create_error_analysis(calibration_data: list, results: dict, config: dict):
    """
    Create detailed error analysis of calibration results.
    
    Args:
        calibration_data: List of calibration data dictionaries
        results: Calibration results dictionary
        config: Configuration dictionary
    """
    print("Creating error analysis...")
    
    # Calculate per-image errors
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    square_size = config['calibration']['checkerboard']['square_size']
    objp = CalibrationUtils.create_object_points(pattern_size, square_size)
    
    errors = []
    for i, data in enumerate(calibration_data):
        # Project points
        imgpoints2, _ = cv2.projectPoints(
            objp, results['rvecs'][i], results['tvecs'][i], 
            results['camera_matrix'], results['dist_coeffs']
        )
        
        # Calculate error
        error = cv2.norm(data['corners'], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        errors.append(error)
    
    # Create error analysis plot
    plt.figure(figsize=(12, 8))
    
    # Error distribution
    plt.subplot(2, 2, 1)
    plt.hist(errors, bins=10, alpha=0.7, color='blue')
    plt.xlabel('Reprojection Error (pixels)')
    plt.ylabel('Number of Images')
    plt.title('Error Distribution')
    plt.axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.3f}')
    plt.legend()
    
    # Error vs image index
    plt.subplot(2, 2, 2)
    plt.plot(range(len(errors)), errors, 'bo-')
    plt.xlabel('Image Index')
    plt.ylabel('Reprojection Error (pixels)')
    plt.title('Error by Image')
    plt.axhline(np.mean(errors), color='red', linestyle='--')
    
    # Camera matrix visualization
    plt.subplot(2, 2, 3)
    camera_matrix_normalized = results['camera_matrix'] / results['camera_matrix'][0, 0]
    plt.imshow(camera_matrix_normalized, cmap='viridis')
    plt.colorbar()
    plt.title('Normalized Camera Matrix')
    
    # Distortion coefficients
    plt.subplot(2, 2, 4)
    dist_labels = ['k1', 'k2', 'p1', 'p2', 'k3']
    dist_values = results['dist_coeffs'].flatten()
    plt.bar(dist_labels, dist_values)
    plt.ylabel('Coefficient Value')
    plt.title('Distortion Coefficients')
    
    plt.tight_layout()
    
    # Save plot
    validation_dir = os.path.join(config['output']['results_dir'], 'validation')
    plot_path = os.path.join(validation_dir, 'error_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Error analysis plot saved to: {plot_path}")


def main():
    """Main function for calibration validation."""
    try:
        # Load configuration
        config = load_config()
        
        # Load calibration results
        results = load_calibration_results(config)
        
        print("Calibration Validation")
        print("=" * 50)
        print(f"Reprojection Error: {results['reprojection_error']:.4f} pixels")
        print(f"Number of Images: {results['num_images']}")
        print(f"Image Size: {results['image_size'][0]}x{results['image_size'][1]}")
        print()
        
        # Test with live camera
        print("Testing with live camera feed...")
        camera = RealSenseCamera()
        test_images = test_live_calibration(camera, results, config)
        camera.release()
        
        # Create validation report
        create_validation_report(results, test_images, config)
        
        # Create error analysis (if calibration data is available)
        try:
            from scripts.calibrate_intrinsics import load_calibration_images
            calibration_data = load_calibration_images(config)
            create_error_analysis(calibration_data, results, config)
        except Exception as e:
            print(f"Could not create error analysis: {e}")
        
        print("\nValidation completed!")
        print("Check the validation report for detailed results.")
        
    except Exception as e:
        print(f"Error during validation: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
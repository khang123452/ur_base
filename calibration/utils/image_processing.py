"""
Image processing utilities for calibration.
Provides functions for image preprocessing, enhancement, and analysis.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt


def preprocess_image(image: np.ndarray, 
                   denoise: bool = True,
                   sharpen: bool = False,
                   contrast_enhancement: bool = True) -> np.ndarray:
    """
    Preprocess image for better calibration results.
    
    Args:
        image: Input image
        denoise: Apply denoising
        sharpen: Apply sharpening
        contrast_enhancement: Apply contrast enhancement
        
    Returns:
        Preprocessed image
    """
    processed = image.copy()
    
    if denoise:
        # Apply bilateral filter for edge-preserving denoising
        processed = cv2.bilateralFilter(processed, 9, 75, 75)
    
    if contrast_enhancement:
        # Convert to LAB color space for better contrast enhancement
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        lab = cv2.merge([l, a, b])
        processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    if sharpen:
        # Apply unsharp masking
        gaussian = cv2.GaussianBlur(processed, (0, 0), 2.0)
        processed = cv2.addWeighted(processed, 1.5, gaussian, -0.5, 0)
    
    return processed


def enhance_checkerboard_detection(image: np.ndarray) -> np.ndarray:
    """
    Enhance image specifically for checkerboard detection.
    
    Args:
        image: Input image
        
    Returns:
        Enhanced image
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive histogram equalization
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Apply morphological operations to reduce noise
    kernel = np.ones((3, 3), np.uint8)
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    
    return enhanced


def draw_checkerboard_corners(image: np.ndarray, 
                            corners: np.ndarray, 
                            pattern_size: Tuple[int, int],
                            color: Tuple[int, int, int] = (0, 255, 0),
                            thickness: int = 2) -> np.ndarray:
    """
    Draw detected checkerboard corners on image.
    
    Args:
        image: Input image
        corners: Detected corner coordinates
        pattern_size: (width, height) of internal corners
        color: BGR color for drawing
        thickness: Line thickness
        
    Returns:
        Image with drawn corners
    """
    result = image.copy()
    
    # Draw corners
    cv2.drawChessboardCorners(result, pattern_size, corners, True)
    
    # Draw corner numbers
    for i, corner in enumerate(corners):
        x, y = corner.ravel()
        cv2.putText(result, str(i), (int(x), int(y)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    return result


def create_calibration_visualization(image: np.ndarray,
                                   corners: np.ndarray,
                                   pattern_size: Tuple[int, int],
                                   camera_matrix: np.ndarray,
                                   dist_coeffs: np.ndarray,
                                   rvec: np.ndarray,
                                   tvec: np.ndarray) -> np.ndarray:
    """
    Create visualization showing calibration results.
    
    Args:
        image: Input image
        corners: Detected corner coordinates
        pattern_size: (width, height) of internal corners
        camera_matrix: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        rvec: Rotation vector
        tvec: Translation vector
        
    Returns:
        Visualization image
    """
    result = image.copy()
    
    # Draw detected corners
    result = draw_checkerboard_corners(result, corners, pattern_size)
    
    # Draw coordinate axes
    axis_length = 0.1  # 10cm
    axis_points = np.float32([[0, 0, 0], [axis_length, 0, 0], [0, axis_length, 0], [0, 0, axis_length]])
    
    # Project axes points
    imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, camera_matrix, dist_coeffs)
    
    # Draw axes
    origin = tuple(map(int, imgpts[0].ravel()))
    point_x = tuple(map(int, imgpts[1].ravel()))
    point_y = tuple(map(int, imgpts[2].ravel()))
    point_z = tuple(map(int, imgpts[3].ravel()))
    
    cv2.line(result, origin, point_x, (0, 0, 255), 3)  # X-axis (red)
    cv2.line(result, origin, point_y, (0, 255, 0), 3)  # Y-axis (green)
    cv2.line(result, origin, point_z, (255, 0, 0), 3)  # Z-axis (blue)
    
    return result


def analyze_image_quality(image: np.ndarray) -> dict:
    """
    Analyze image quality for calibration suitability.
    
    Args:
        image: Input image
        
    Returns:
        Dictionary with quality metrics
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Calculate metrics
    brightness = np.mean(gray)
    contrast = np.std(gray)
    
    # Calculate sharpness using Laplacian variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = laplacian.var()
    
    # Calculate noise level
    noise = cv2.fastNlMeansDenoising(gray)
    noise_level = np.mean(np.abs(gray.astype(float) - noise.astype(float)))
    
    # Calculate dynamic range
    dynamic_range = np.max(gray) - np.min(gray)
    
    return {
        'brightness': brightness,
        'contrast': contrast,
        'sharpness': sharpness,
        'noise_level': noise_level,
        'dynamic_range': dynamic_range,
        'is_suitable': brightness > 50 and brightness < 200 and sharpness > 100
    }


def create_quality_report(images: list, quality_metrics: list) -> str:
    """
    Create a quality report for calibration images.
    
    Args:
        images: List of image paths
        quality_metrics: List of quality metric dictionaries
        
    Returns:
        HTML report string
    """
    html = """
    <html>
    <head>
        <title>Calibration Image Quality Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
            .good { background-color: #d4edda; }
            .poor { background-color: #f8d7da; }
        </style>
    </head>
    <body>
        <h1>Calibration Image Quality Report</h1>
        <table>
            <tr>
                <th>Image</th>
                <th>Brightness</th>
                <th>Contrast</th>
                <th>Sharpness</th>
                <th>Noise Level</th>
                <th>Dynamic Range</th>
                <th>Quality</th>
            </tr>
    """
    
    for i, (image_path, metrics) in enumerate(zip(images, quality_metrics)):
        quality_class = "good" if metrics['is_suitable'] else "poor"
        quality_text = "Good" if metrics['is_suitable'] else "Poor"
        
        html += f"""
            <tr class="{quality_class}">
                <td>{image_path}</td>
                <td>{metrics['brightness']:.1f}</td>
                <td>{metrics['contrast']:.1f}</td>
                <td>{metrics['sharpness']:.1f}</td>
                <td>{metrics['noise_level']:.1f}</td>
                <td>{metrics['dynamic_range']:.1f}</td>
                <td>{quality_text}</td>
            </tr>
        """
    
    html += """
        </table>
        <h2>Quality Guidelines:</h2>
        <ul>
            <li>Brightness: 50-200 (optimal: 100-150)</li>
            <li>Sharpness: >100 (higher is better)</li>
            <li>Contrast: >30 (higher is better)</li>
            <li>Noise Level: <20 (lower is better)</li>
        </ul>
    </body>
    </html>
    """
    
    return html


def save_quality_report(html_content: str, output_path: str):
    """
    Save quality report to HTML file.
    
    Args:
        html_content: HTML content string
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        f.write(html_content)
    print(f"Quality report saved to: {output_path}")


def create_calibration_summary(camera_matrix: np.ndarray,
                             dist_coeffs: np.ndarray,
                             reprojection_error: float,
                             num_images: int,
                             pattern_size: Tuple[int, int]) -> str:
    """
    Create a summary of calibration results.
    
    Args:
        camera_matrix: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        reprojection_error: Mean reprojection error
        num_images: Number of images used
        pattern_size: Checkerboard pattern size
        
    Returns:
        Summary string
    """
    summary = f"""
    Calibration Summary
    ===================
    
    Pattern Size: {pattern_size[0]}x{pattern_size[1]} internal corners
    Number of Images: {num_images}
    
    Camera Matrix:
    {camera_matrix}
    
    Focal Length (fx, fy): ({camera_matrix[0, 0]:.2f}, {camera_matrix[1, 1]:.2f})
    Principal Point (cx, cy): ({camera_matrix[0, 2]:.2f}, {camera_matrix[1, 2]:.2f})
    
    Distortion Coefficients:
    k1: {dist_coeffs[0, 0]:.6f}
    k2: {dist_coeffs[0, 1]:.6f}
    p1: {dist_coeffs[0, 2]:.6f}
    p2: {dist_coeffs[0, 3]:.6f}
    k3: {dist_coeffs[0, 4]:.6f}
    
    Mean Reprojection Error: {reprojection_error:.4f} pixels
    
    Quality Assessment:
    - Reprojection Error < 1.0: {'✓' if reprojection_error < 1.0 else '✗'}
    - Number of Images >= 10: {'✓' if num_images >= 10 else '✗'}
    """
    
    return summary 
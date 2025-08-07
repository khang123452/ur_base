"""
Calibration utilities for RealSense cameras.
Provides helper functions for camera setup, image processing, and calibration calculations.
"""

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml
import os
import json
from typing import Tuple, List, Dict, Optional
from pathlib import Path


class RealSenseCamera:
    """RealSense camera wrapper for calibration."""
    
    def __init__(self, config_path: str = "configs/camera_config.yaml"):
        """Initialize RealSense camera with configuration."""
        self.config = self._load_config(config_path)
        self.pipeline = rs.pipeline()
        self.config_rs = rs.config()
        self._setup_camera()
    
    def _load_config(self, config_path: str) -> Dict:
        """Load camera configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_camera(self):
        """Setup RealSense camera with configuration."""
        # Configure RGB stream
        rgb_config = self.config['camera']['rgb']
        self.config_rs.enable_stream(
            rs.stream.color,
            rgb_config['width'],
            rgb_config['height'],
            rs.format.bgr8,
            rgb_config['fps']
        )
        
        # Configure depth stream if needed
        if 'depth' in self.config['camera']:
            depth_config = self.config['camera']['depth']
            self.config_rs.enable_stream(
                rs.stream.depth,
                depth_config['width'],
                depth_config['height'],
                rs.format.z16,
                depth_config['fps']
            )
        
        # Start pipeline
        self.profile = self.pipeline.start(self.config_rs)
        
        # Get camera intrinsics
        color_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.color))
        self.intrinsics = color_profile.get_intrinsics()
    
    def get_frame(self) -> np.ndarray:
        """Get current RGB frame from camera."""
        frames = self.pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("Failed to get color frame")
        
        return np.asanyarray(color_frame.get_data())
    
    def release(self):
        """Release camera resources."""
        self.pipeline.stop()


class CalibrationUtils:
    """Utility functions for camera calibration."""
    
    @staticmethod
    def detect_checkerboard(image: np.ndarray, pattern_size: Tuple[int, int]) -> Tuple[bool, np.ndarray]:
        """
        Detect checkerboard pattern in image.
        
        Args:
            image: Input image
            pattern_size: (width, height) of internal corners
            
        Returns:
            (success, corners): Detection success and corner coordinates
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(
            gray, pattern_size, 
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret:
            # Refine corner detection
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        
        return ret, corners
    
    @staticmethod
    def create_object_points(pattern_size: Tuple[int, int], square_size: float) -> np.ndarray:
        """
        Create 3D object points for checkerboard.
        
        Args:
            pattern_size: (width, height) of internal corners
            square_size: Size of square in meters
            
        Returns:
            Object points array
        """
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        objp *= square_size
        return objp
    
    @staticmethod
    def calibrate_camera(object_points: List[np.ndarray], 
                        image_points: List[np.ndarray], 
                        image_size: Tuple[int, int],
                        flags: Dict = None) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """
        Calibrate camera using OpenCV.
        
        Args:
            object_points: List of 3D object points
            image_points: List of 2D image points
            image_size: (width, height) of images
            flags: Calibration flags
            
        Returns:
            (camera_matrix, dist_coeffs, rvecs, tvecs): Calibration results
        """
        if flags is None:
            flags = {}
        
        # Convert flags to OpenCV format
        cv_flags = 0
        if flags.get('use_intrinsic_guess', False):
            cv_flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        if flags.get('fix_principal_point', False):
            cv_flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        if flags.get('fix_aspect_ratio', False):
            cv_flags |= cv2.CALIB_FIX_ASPECT_RATIO
        if flags.get('zero_tangent_dist', True):
            cv_flags |= cv2.CALIB_ZERO_TANGENT_DIST
        
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            object_points, image_points, image_size, None, None, flags=cv_flags
        )
        
        return camera_matrix, dist_coeffs, rvecs, tvecs
    
    @staticmethod
    def calculate_reprojection_error(object_points: List[np.ndarray],
                                   image_points: List[np.ndarray],
                                   camera_matrix: np.ndarray,
                                   dist_coeffs: np.ndarray,
                                   rvecs: List[np.ndarray],
                                   tvecs: List[np.ndarray]) -> float:
        """
        Calculate reprojection error for calibration validation.
        
        Args:
            object_points: List of 3D object points
            image_points: List of 2D image points
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            rvecs: Rotation vectors
            tvecs: Translation vectors
            
        Returns:
            Mean reprojection error
        """
        total_error = 0
        num_points = 0
        
        for i in range(len(object_points)):
            imgpoints2, _ = cv2.projectPoints(
                object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(image_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
            num_points += 1
        
        return total_error / num_points
    
    @staticmethod
    def save_calibration_results(camera_matrix: np.ndarray,
                               dist_coeffs: np.ndarray,
                               image_size: Tuple[int, int],
                               reprojection_error: float,
                               output_path: str):
        """
        Save calibration results to JSON file.
        
        Args:
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
            image_size: (width, height) of images
            reprojection_error: Mean reprojection error
            output_path: Output file path
        """
        results = {
            'camera_matrix': camera_matrix.tolist(),
            'dist_coeffs': dist_coeffs.tolist(),
            'image_size': image_size,
            'reprojection_error': reprojection_error,
            'fx': float(camera_matrix[0, 0]),
            'fy': float(camera_matrix[1, 1]),
            'cx': float(camera_matrix[0, 2]),
            'cy': float(camera_matrix[1, 2])
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    @staticmethod
    def load_calibration_results(input_path: str) -> Dict:
        """
        Load calibration results from JSON file.
        
        Args:
            input_path: Input file path
            
        Returns:
            Calibration results dictionary
        """
        with open(input_path, 'r') as f:
            results = json.load(f)
        
        # Convert lists back to numpy arrays
        results['camera_matrix'] = np.array(results['camera_matrix'])
        results['dist_coeffs'] = np.array(results['dist_coeffs'])
        
        return results


def create_calibration_board(pattern_size: Tuple[int, int], 
                           square_size_pixels: int = 50,
                           output_path: str = "data/calibration_boards/checkerboard.png"):
    """
    Create a calibration board image.
    
    Args:
        pattern_size: (width, height) of internal corners
        square_size_pixels: Size of each square in pixels
        output_path: Output file path
    """
    # Create board with extra border
    width = (pattern_size[0] + 1) * square_size_pixels
    height = (pattern_size[1] + 1) * square_size_pixels
    
    board = np.ones((height, width), dtype=np.uint8) * 255
    
    # Draw checkerboard pattern
    for i in range(pattern_size[1] + 1):
        for j in range(pattern_size[0] + 1):
            if (i + j) % 2 == 0:
                y1 = i * square_size_pixels
                y2 = (i + 1) * square_size_pixels
                x1 = j * square_size_pixels
                x2 = (j + 1) * square_size_pixels
                board[y1:y2, x1:x2] = 0
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save board
    cv2.imwrite(output_path, board)
    print(f"Calibration board saved to: {output_path}")
    print(f"Board size: {width}x{height} pixels")
    print(f"Pattern size: {pattern_size[0]}x{pattern_size[1]} internal corners") 
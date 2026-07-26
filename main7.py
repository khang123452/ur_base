import os
# Force Qt to use X11 (xcb) when Wayland plugin is unavailable
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
# from tqdm import tqdm  # COMMENTED OUT - No longer used for dataset recording
import time
import math  # Added for DH params
from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
from cameras import RealSenseCamera, WebCamera
# from data_utils import DataCollector  # COMMENTED OUT - No longer used for dataset recording
import cv2
import json
# from ultralytics import YOLO  # COMMENTED OUT - No longer used for YOLO robot detection
# import torch  # COMMENTED OUT - No longer used for YOLO

# Check if OpenCV GUI is available
def check_opencv_gui():
    """Check if OpenCV GUI functions are available."""
    try:
        # Try to create a simple window
        test_window = "test_gui"
        cv2.namedWindow(test_window, cv2.WINDOW_NORMAL)
        cv2.destroyWindow(test_window)
        return True
    except cv2.error:
        return False

# Global variable to track GUI availability
GUI_AVAILABLE = check_opencv_gui()
frame_counter = 0  # Global frame counter for saving frames
# =============================================================================
# DATASET RECORDING CONTROL
# =============================================================================
# DATASET RECORDING CONTROL
# =============================================================================
# Set ENABLE_DATASET_RECORDING = False to completely disable dataset recording
# When False: No data will be saved even if Echo device triggers collection
# When True: Data will be saved to yolo_data/ folder when Echo device triggers collection
ENABLE_DATASET_RECORDING = True

# Dataset recording directories and counter
DATASET_DIR = "iw_data"
DATASET_COUNTER = 0
# Dataset collection state
DATASET_COLLECTION_ACTIVE = True

def get_next_episode_number(dataset_dir):
    """
    Find the next available episode number by checking existing episodes.
    
    Args:
        dataset_dir: Path to the dataset directory
    
    Returns:
        int: Next available episode number (starts from 1 if no episodes exist)
    """
    if not os.path.exists(dataset_dir):
        return 1
    
    # Find all existing episode directories
    existing_episodes = []
    for item in os.listdir(dataset_dir):
        if os.path.isdir(os.path.join(dataset_dir, item)) and item.startswith("episode_"):
            try:
                # Extract episode number from directory name
                episode_num = int(item.split("_")[1])
                existing_episodes.append(episode_num)
            except (ValueError, IndexError):
                # Skip directories that don't match the expected format
                continue
    
    if not existing_episodes:
        return 1
    
    # Return the next episode number after the highest existing one
    return max(existing_episodes) + 1

# Episode tracking
CURRENT_EPISODE = get_next_episode_number(DATASET_DIR) - 1  # Start from next available episode
EPISODE_FRAMES = []
EPISODE_ACTIONS = []
EPISODE_OBSERVATIONS = []

# Wrist camera tracking
EPISODE_WRIST_FRAMES = []  # For recording wrist camera frames
WRIST_CAMERA_ID = 6  # Default camera ID for Logitech camera
# Task instruction for current episode
CURRENT_TASK = "Pick the cube and put it down"  # Default task, can be updated
if not GUI_AVAILABLE:
    print("Warning: OpenCV GUI not available. Frames will be saved to files instead.")
    # Create dataset directory
    os.makedirs(DATASET_DIR, exist_ok=True)

# --- UR3e Denavit-Hartenberg (DH) Parameters (aligned with visual_ur3.py) ---
UR3_DH_PARAMS = {
    'd': [0.15185, 0.0, 0.0, 0.13105, 0.08535, 0.09210],
    'a': [0.0, -0.24355, -0.21320, 0.0, 0.0, 0.0],
    'alpha': [math.pi/2, 0.0, 0.0, math.pi/2, -math.pi/2, 0.0]
}

# --- Camera Intrinsics (from calibration) ---
# Original calibration: 1920x1080
# Current usage: 640x480
# Scale factors: 640/1920 = 0.333, 480/1080 = 0.444
CAMERA_INTRINSICS = {
    'fx': 1370.598596677631 * 0.333,  # Scaled for 640x480
    'fy': 1365.5183143052989 * 0.444,  # Scaled for 640x480
    'cx': 962.7444469857406 * 0.333,   # Scaled for 640x480
    'cy': 527.3742920092868 * 0.444    # Scaled for 640x480
}

# Camera distortion coefficients
CAMERA_DIST_COEFFS = np.array([0.171684148969008, -0.5443142184876578, 0.0, 0.0, 0.5270278669059221])

# Camera position and orientation
CAMERA_POSITION = np.array([0.51, -0.81, 0.97])  # Camera position in meters (measured)
CAMERA_ROTATION_DOWN = -135 # Slightly adjusted rotation angle

# --- World Coordinate System ---
# r1_base is at (0, 0, 0.01), r2_base is at (1.1, 0, 0.01) (all in meters)

# --- Static Robot Base Pixel Coordinates --- COMMENTED OUT
# # Pre-calculated pixel coordinates for robot bases (will be set during initialization)
# R1_BASE_PIXELS = None  # (u, v) coordinates for r1_base
# R2_BASE_PIXELS = None  # (u, v) coordinates for r2_base

WORLD_TO_CAMERA_MATRIX = None  # Will be calculated during initialization

# --- Configuration ---
left_ip = "192.168.88.40"   # IP address for the left arm
right_ip = "192.168.88.56"  # IP address for the right arm

left_base_pose = np.array([ 1.12726621e-03, -1.59727937e+00, -1.59664518e+00,  3.13690615e+00,
       -1.57519609e+00, -3.03760177e+00])

right_base_pose = np.array([ 1.42724637e-03, -1.56209928e+00,  1.58802128e+00,  9.54020023e-03,
        1.57366729e+00, -3.09566480e+00])

binary_gripper_pose = True
gripper_config = {
    "gripper_opened_pose": 0,      # Fully open position
    "gripper_closed_pose": 230,    # Fully closed position (maximum closure)
    "gripper_pose_threshold": 150  # Threshold for open/closed decision
}

def forward_kinematics(joint_angles, gripper_position=None, dh_params=UR3_DH_PARAMS, link1_offset_sign: float = 1.0):
    """
    Compute forward kinematics for UR3 robot using DH parameters.
    Similar to visual_ur3.py implementation.
    
    Args:
        joint_angles: Array of 6 joint angles in radians
        gripper_position: Gripper position (0-255 for Robotiq 2F-85)
        dh_params: Dictionary containing d, a, alpha parameters
    
    Returns:
        List of 3D positions for each joint in the robot's base frame
    """
    # Initialize the transformation matrix as the identity matrix (base frame)
    current_transform = np.eye(4)
    
    # Store the coordinates of each joint, starting with the base at (0,0,0)
    joint_positions = [np.array([0.0, 0.0, 0.0])]  # Start with base position
    
    d = dh_params['d']
    a = dh_params['a']
    alpha = dh_params['alpha']
    
    for i in range(len(joint_angles)):
        theta = joint_angles[i]
        
        # DH transformation matrix
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        cos_alpha = np.cos(alpha[i])
        sin_alpha = np.sin(alpha[i])
        
        transform = np.array([
            [cos_theta, -sin_theta * cos_alpha, sin_theta * sin_alpha, a[i] * cos_theta],
            [sin_theta, cos_theta * cos_alpha, -cos_theta * sin_alpha, a[i] * sin_theta],
            [0, sin_alpha, cos_alpha, d[i]],
            [0, 0, 0, 1]
        ])
        
        # Update the cumulative transformation from the base to the current joint
        current_transform = current_transform @ transform
        
        # Extract position of this joint
        joint_pos = current_transform[:3, 3]
        joint_positions.append(joint_pos)
        
        # For Link 1 (between joint 1 and joint 2), add the actual physical link offset endpoints (j12, j22)
        if i == 1:  # After calculating joint 2 position
            # Calculate the direction vector from joint 1 to joint 2 in 3D
            joint1_pos = joint_positions[-2]  # Joint 1 position (previous joint)
            joint2_pos = joint_positions[-1]  # Joint 2 position (current joint)

            # Direction vector from joint 1 to joint 2
            link_direction = joint2_pos - joint1_pos
            link_length = np.linalg.norm(link_direction)

            if link_length > 0:
                # Normalize the direction vector
                link_direction_norm = link_direction / link_length

                # Calculate perpendicular offset in 3D space (200mm = 0.200m)
                # The actual physical Link 1 is offset perpendicular to the virtual link
                # We need to find a perpendicular vector to the link direction

                # Use cross product with a reference vector (prefer Z axis)
                reference_vector = np.array([0, 0, 1])  # Z-axis as reference
                perpendicular_vector = np.cross(link_direction_norm, reference_vector)

                # If the cross product is near zero (link is parallel to reference), use X axis
                if np.linalg.norm(perpendicular_vector) < 1e-6:
                    reference_vector = np.array([1, 0, 0])
                    perpendicular_vector = np.cross(link_direction_norm, reference_vector)

                # Normalize the perpendicular vector
                perpendicular_vector = perpendicular_vector / np.linalg.norm(perpendicular_vector)

                # Apply the 200mm offset
                offset_distance = 0.180  # 200mm in meters
                offset_vector = perpendicular_vector * (offset_distance * float(link1_offset_sign))

                # Calculate the two actual physical Link 1 offset endpoints
                # j12: offset from joint 1; j22: offset from joint 2
                actual_link1_pos_from_joint1 = joint1_pos + offset_vector  # j12
                actual_link1_pos_from_joint2 = joint2_pos + offset_vector  # j22

                # Append both to joint positions so they can be projected and drawn
                joint_positions.append(actual_link1_pos_from_joint1)
                joint_positions.append(actual_link1_pos_from_joint2)
    
    # Robotiq 2F-85 gripper: always add base and finger points (closed if unknown)
    gripper_offset = np.array([0, 0, 0.085])  # 85mm offset in z-direction
    gripper_pos = current_transform[:3, 3] + current_transform[:3, :3] @ gripper_offset
    joint_positions.append(gripper_pos)

    # Determine finger opening (0..85mm) from gripper_position if available
    # Map: low raw value -> wide open, high raw value -> closed
    gripper_pos_scalar = 255.0  # default to closed if unknown
    if gripper_position is not None:
        if hasattr(gripper_position, '__iter__') or hasattr(gripper_position, 'ndim'):
            gripper_pos_scalar = float(gripper_position[0] if hasattr(gripper_position, '__iter__') else gripper_position.item())
        else:
            gripper_pos_scalar = float(gripper_position)
    # clamp and invert to get opening ratio
    clamped = max(0.0, min(255.0, gripper_pos_scalar))
    opening_ratio = 1.0 - (clamped / 255.0)
    finger_opening = float(opening_ratio * 0.085)
    finger_offset = float(finger_opening / 2.0)

    # Left and right finger tip approximations
    left_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([-finger_offset, 0, 0.02])
    right_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([finger_offset, 0, 0.02])
    joint_positions.append(left_finger_pos)
    joint_positions.append(right_finger_pos)
    
    return joint_positions

def project_to_2d(points_3d, camera_matrix, world_to_camera_matrix, dist_coeffs=None):
    """
    Project 3D points to 2D pixel coordinates with distortion correction.
    
    Args:
        points_3d: Nx3 array of 3D points in world coordinates
        camera_matrix: 3x3 camera intrinsic matrix
        world_to_camera_matrix: 4x4 transformation matrix from world to camera coordinates
        dist_coeffs: Distortion coefficients (optional)
    
    Returns:
        Nx2 array of pixel coordinates (u, v)
    """
    # Ensure points_3d is a proper numpy array
    points_3d = np.asarray(points_3d, dtype=np.float64)
    
    if len(points_3d.shape) == 1:
        points_3d = points_3d.reshape(1, 3)
    
    # Convert to homogeneous coordinates
    points_homogeneous = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
    
    # Transform to camera coordinates
    camera_points = (world_to_camera_matrix @ points_homogeneous.T).T
    camera_points = camera_points[:, :3] / camera_points[:, 3:4]
    
    # Apply distortion correction if coefficients are provided
    if dist_coeffs is not None:
        # TEMPORARILY DISABLED - distortion correction causing issues
        # TODO: Fix distortion correction implementation
        # print(f"Distortion correction disabled - using raw projection")
        pass
        # # Reshape points for OpenCV undistortPoints function
        # # OpenCV expects points in shape (N, 1, 2) for undistortPoints
        # points_reshaped = camera_points[:, :2].reshape(-1, 1, 2)
        # 
        # # Apply distortion correction using OpenCV
        # undistorted_points = cv2.undistortPoints(points_reshaped, camera_matrix, dist_coeffs, P=camera_matrix)
        # 
        # # Reshape back to (N, 2) format
        # camera_points[:, :2] = undistorted_points.reshape(-1, 2)
    
    # Project to 2D
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    
    u = fx * camera_points[:, 0] / camera_points[:, 2] + cx
    v = fy * camera_points[:, 1] / camera_points[:, 2] + cy
    
    return np.column_stack([u, v])

def draw_robot_skeleton(frame, joint_pixels, robot_name="robot", color=(0, 255, 0), gripper_positions=None, base_pixels=None):
    """
    Draw robot skeleton on the frame including gripper, with simplified Link 1 structure.
    Similar to visual_ur3.py implementation.
    
    Args:
        frame: OpenCV image frame
        joint_pixels: Nx2 array of pixel coordinates for joints
        robot_name: Name of the robot (r1 or r2)
        color: BGR color tuple for drawing
        gripper_positions: List of gripper-related joint indices (base, left_finger, right_finger)
        base_pixels: (u, v) coordinates of the robot base
    """
    if len(joint_pixels) < 7:  # Need at least base + 6 joints
        return
    
    # Draw robot arm joints as circles (first 6 joints)
    arm_joints = 6  # First 6 joints are the robot arm
    
    # Draw base to joint 1 (excluding the virtual link between joint 1 and 2)
    if len(joint_pixels) >= 2:
        pt1 = (int(joint_pixels[0][0]), int(joint_pixels[0][1]))  # Base
        pt2 = (int(joint_pixels[1][0]), int(joint_pixels[1][1]))  # Joint 1
        
        # Only draw if both points are within frame bounds
        if (0 <= pt1[0] < frame.shape[1] and 0 <= pt1[1] < frame.shape[0] and
            0 <= pt2[0] < frame.shape[1] and 0 <= pt2[1] < frame.shape[0]):
            cv2.line(frame, pt1, pt2, color, 3)
    
    # Draw links from joint 2 onwards, skipping the inserted offset points
    # Expected indices: 0(base), 1(j11), 2(j21), 3(j12), 4(j22), 5(j3), 6(j4), 7(j5)
    if len(joint_pixels) >= 9:
        # j21 -> j3
        pt1 = (int(joint_pixels[2][0]), int(joint_pixels[2][1]))
        pt2 = (int(joint_pixels[5][0]), int(joint_pixels[5][1]))
        if (0 <= pt1[0] < frame.shape[1] and 0 <= pt1[1] < frame.shape[0] and
            0 <= pt2[0] < frame.shape[1] and 0 <= pt2[1] < frame.shape[0]):
            cv2.line(frame, pt1, pt2, color, 3)
        # j3 -> j4
        pt3 = (int(joint_pixels[6][0]), int(joint_pixels[6][1]))
        if (0 <= pt2[0] < frame.shape[1] and 0 <= pt2[1] < frame.shape[0] and
            0 <= pt3[0] < frame.shape[1] and 0 <= pt3[1] < frame.shape[0]):
            cv2.line(frame, pt2, pt3, color, 3)
        # j4 -> j5
        pt4 = (int(joint_pixels[7][0]), int(joint_pixels[7][1]))
        if (0 <= pt3[0] < frame.shape[1] and 0 <= pt3[1] < frame.shape[0] and
            0 <= pt4[0] < frame.shape[1] and 0 <= pt4[1] < frame.shape[0]):
            cv2.line(frame, pt3, pt4, color, 3)
        # j5 -> j6
        pt5 = (int(joint_pixels[8][0]), int(joint_pixels[8][1]))
        if (0 <= pt4[0] < frame.shape[1] and 0 <= pt4[1] < frame.shape[0] and
            0 <= pt5[0] < frame.shape[1] and 0 <= pt5[1] < frame.shape[0]):
            cv2.line(frame, pt4, pt5, color, 3)
    
    # Draw actual physical Link 1 offset polyline: j11 -> j12 -> j22 -> j21
    if len(joint_pixels) >= 5:
        j11 = (int(joint_pixels[1][0]), int(joint_pixels[1][1]))
        j21 = (int(joint_pixels[2][0]), int(joint_pixels[2][1]))
        j12 = (int(joint_pixels[3][0]), int(joint_pixels[3][1]))
        j22 = (int(joint_pixels[4][0]), int(joint_pixels[4][1]))
        # Draw segments if within bounds
        h, w = frame.shape[0], frame.shape[1]
        def inb(p):
            return 0 <= p[0] < w and 0 <= p[1] < h
        if inb(j11) and inb(j12):
            cv2.line(frame, j11, j12, color, 3)
        if inb(j12) and inb(j22):
            cv2.line(frame, j12, j22, color, 3)  # Link 1 offset
        if inb(j22) and inb(j21):
            cv2.line(frame, j22, j21, color, 3)
    
    # Draw joints as circles with custom labels for Link 1 naming
    label_map = {}
    if len(joint_pixels) >= 9:
        label_map = {
            0: f"{robot_name}_j0",
            1: f"{robot_name}_j11",
            2: f"{robot_name}_j21",
            3: f"{robot_name}_j12",
            4: f"{robot_name}_j22",
            5: f"{robot_name}_j3",
            6: f"{robot_name}_j4",
            7: f"{robot_name}_j5",
            8: f"{robot_name}_j6",
        }
    for idx, (u, v) in enumerate(joint_pixels[:9]):  # base + j11,j21,j12,j22,j3,j4,j5,j6
        if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
            cv2.circle(frame, (int(u), int(v)), 6, color, -1)
            joint_name = label_map.get(idx, f"{robot_name}_j{idx}")
            cv2.putText(frame, joint_name, (int(u) + 8, int(v) - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Draw connection from last arm joint (j6 at idx 8) to gripper base (idx 9)
    if len(joint_pixels) > 9:  # Need at least up to gripper base
        last_arm_joint = (int(joint_pixels[8][0]), int(joint_pixels[8][1]))  # j6 at index 8
        gripper_base = (int(joint_pixels[9][0]), int(joint_pixels[9][1]))    # gripper base at index 9
        
        # Only draw if both points are within frame bounds
        if (0 <= last_arm_joint[0] < frame.shape[1] and 0 <= last_arm_joint[1] < frame.shape[0] and
            0 <= gripper_base[0] < frame.shape[1] and 0 <= gripper_base[1] < frame.shape[0]):
            cv2.line(frame, last_arm_joint, gripper_base, color, 3)  # Use same color as arm
    
    # Draw gripper if available (base index 9, fingers 10 and 11)
    if len(joint_pixels) > 9:
        gripper_color = (255, 255, 0)  # Yellow for gripper
        
        # Draw gripper base (index 9)
        if 9 < len(joint_pixels):
            u, v = joint_pixels[9]
            if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                cv2.circle(frame, (int(u), int(v)), 10, gripper_color, 2)
                cv2.putText(frame, f"{robot_name}_g", (int(u) + 12, int(v) - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, gripper_color, 1)
        
        # Draw gripper fingers (indices 10 and 11)
        if len(joint_pixels) >= 12:
            # Left finger (index 10)
            if 10 < len(joint_pixels):
                u, v = joint_pixels[10]
                if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                    cv2.circle(frame, (int(u), int(v)), 4, gripper_color, -1)
            
            # Right finger (index 11)
            if 11 < len(joint_pixels):
                u, v = joint_pixels[11]
                if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                    cv2.circle(frame, (int(u), int(v)), 4, gripper_color, -1)
            
            # Draw connection from gripper base to fingers
            if (9 < len(joint_pixels) and 10 < len(joint_pixels) and 11 < len(joint_pixels)):
                base_pt = (int(joint_pixels[9][0]), int(joint_pixels[9][1]))
                left_pt = (int(joint_pixels[10][0]), int(joint_pixels[10][1]))
                right_pt = (int(joint_pixels[11][0]), int(joint_pixels[11][1]))
                
                if (0 <= base_pt[0] < frame.shape[1] and 0 <= base_pt[1] < frame.shape[0] and
                    0 <= left_pt[0] < frame.shape[1] and 0 <= left_pt[1] < frame.shape[0] and
                    0 <= right_pt[0] < frame.shape[1] and 0 <= right_pt[1] < frame.shape[0]):
                    cv2.line(frame, base_pt, left_pt, gripper_color, 2)
                    cv2.line(frame, base_pt, right_pt, gripper_color, 2)

# COMMENTED OUT - No longer used for manual calibration
# def load_manual_calibration():
#     """
#     Load manually calibrated base pixel coordinates.
#     
#     Returns:
#         dict: Calibration data with R1_BASE_PIXELS and R2_BASE_PIXELS
#     """
#     calibration_file = "calibration/base_pixel_coordinates.json"
#     if os.path.exists(calibration_file):
#         with open(calibration_file, 'r') as f:
#             data = json.load(f)
#         print(f"Loaded manual calibration:")
#         print(f"R1_BASE_PIXELS: {data['R1_BASE_PIXELS']}")
#         print(f"R2_BASE_PIXELS: {data['R2_BASE_PIXELS']}")
#         return data
#     return None

def setup_camera_calibration(main_camera):
    """
    One-time setup for camera calibration.
    
    Args:
        main_camera: Camera object
    
    Returns:
        world_to_camera_matrix: 4x4 transformation matrix
    """
    global WORLD_TO_CAMERA_MATRIX
    
    # Create camera matrix using calibrated intrinsics
    camera_matrix = np.array([
        [CAMERA_INTRINSICS['fx'], 0, CAMERA_INTRINSICS['cx']],
        [0, CAMERA_INTRINSICS['fy'], CAMERA_INTRINSICS['cy']],
        [0, 0, 1]
    ])

    # Camera position is already in meters
    camera_x, camera_y, camera_z = CAMERA_POSITION
    rotation_rad = math.radians(CAMERA_ROTATION_DOWN)

    # Rotation matrix for camera orientation (around X-axis)
    rotation_matrix = np.array([
        [1, 0, 0],
        [0, math.cos(rotation_rad), -math.sin(rotation_rad)],
        [0, math.sin(rotation_rad), math.cos(rotation_rad)]
    ])

    # Create world-to-camera transformation matrix
    world_to_camera_matrix = np.eye(4)
    world_to_camera_matrix[:3, :3] = rotation_matrix
    world_to_camera_matrix[:3, 3] = np.array([camera_x, camera_y, camera_z])

    # Invert to get camera-to-world transformation
    world_to_camera_matrix = np.linalg.inv(world_to_camera_matrix)

    WORLD_TO_CAMERA_MATRIX = world_to_camera_matrix
    
    print("Camera calibration completed.")
    return world_to_camera_matrix

def provide_teleoperation(
    left_arm,
    right_arm,
    left_base_pose,
    right_base_pose,
    data_from_echo,
    data_collector=None,  # COMMENTED OUT - No longer used for dataset recording
    main_camera=None,
):
    if data_from_echo is None:
        return None
    left_arm_position = data_from_echo[0]
    left_gripper_position = data_from_echo[2]  # Use Echo device input
    right_arm_position = data_from_echo[1]
    right_gripper_position = data_from_echo[3]  # Use Echo device input
    
    # Apply binary gripper logic: if gripper should be closed, use maximum closure
    if binary_gripper_pose:
        # Convert continuous gripper position to binary (open/closed)
        left_gripper_binary = (
            gripper_config["gripper_closed_pose"] if left_gripper_position >= gripper_config["gripper_pose_threshold"] 
            else gripper_config["gripper_opened_pose"]
        )
        right_gripper_binary = (
            gripper_config["gripper_closed_pose"] if right_gripper_position >= gripper_config["gripper_pose_threshold"] 
            else gripper_config["gripper_opened_pose"]
        )
        
        left_gripper_position = left_gripper_binary
        right_gripper_position = right_gripper_binary
    sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0
    if sensitivity_mode == 0:
        left_arm_new_position = left_base_pose + left_arm_position
        right_arm_new_position = right_base_pose + right_arm_position
    elif sensitivity_mode == 1:
        left_arm_new_position = left_base_pose + left_arm_position / 1.25
        right_arm_new_position = right_base_pose + right_arm_position / 1.25
    else:
        left_arm_new_position = left_base_pose + left_arm_position / 1.75
        right_arm_new_position = right_base_pose + right_arm_position / 1.75
    if left_arm is not None:
        left_arm.move_to_pose(
            joints_positions=left_arm_new_position,
            gripper_position=left_gripper_position,
        )
    if right_arm is not None:
        right_arm.move_to_pose(
            joints_positions=right_arm_new_position,
            gripper_position=right_gripper_position,
        )
    # Dataset collection is handled in the main loop
    pass

# COMMENTED OUT - No longer used for dataset recording
# def save_lerobot_episode(episode_dir, frames, actions, observations, fps=30):
#     os.makedirs(episode_dir, exist_ok=True)
#     # Save video (no cropping, save full frames)
#     if frames:
#         h, w, _ = frames[0].shape
#         video_path = os.path.join(episode_dir, "rgb.mp4")
#         out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
#         for frame in frames:
#             # Ensure frame is not cropped or resized
#             if frame.shape[0] == h and frame.shape[1] == w:
#                 out.write(frame)
#             else:
#                 # If frame size changes, resize to original (should not happen)
#                 out.write(cv2.resize(frame, (w, h)))
#         out.release()
#     # Save actions and observations as npz (lerobot format)
#     np.savez(os.path.join(episode_dir, "actions.npz"), actions=actions)
#     np.savez(os.path.join(episode_dir, "observations.npz"), observations=observations)

def draw_robot_axes(frame, base_pixels, robot_name="robot", color=(0, 255, 0), axis_length=60):
    # Deprecated: Only draw_calc_axes is used for display.
    pass

def draw_calc_axes(frame, base_pixels, axis_length=60):
    # Draw the calculation coordinate axes at the robot base pixel location:
    # Ox (right, red), Oy (up-right, green), Oz (up, blue)
    if base_pixels is not None:
        u_base, v_base = int(base_pixels[0]), int(base_pixels[1])
        # X axis (red): right
        cv2.arrowedLine(frame, (u_base, v_base), (u_base + axis_length, v_base), (0, 0, 255), 2, tipLength=0.2)
        cv2.putText(frame, "X", (u_base + axis_length + 5, v_base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        # Y axis (green): up-right
        cv2.arrowedLine(frame, (u_base, v_base), (u_base + int(axis_length*0.7), v_base - int(axis_length*0.7)), (0, 255, 0), 2, tipLength=0.2)
        cv2.putText(frame, "Y", (u_base + int(axis_length*0.7) + 5, v_base - int(axis_length*0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        # Z axis (blue): up
        cv2.arrowedLine(frame, (u_base, v_base), (u_base, v_base - axis_length), (255, 0, 0), 2, tipLength=0.2)
        cv2.putText(frame, "Z", (u_base, v_base - axis_length - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)

def save_yolo_episode(episode_num, frames, wrist_frames, actions, observations, fps=6):
    """
    Save episode data in YOLO format with organized folder structure.
    
    Args:
        episode_num: Episode number
        frames: List of RGB frames (main camera)
        actions: List of action arrays
        observations: List of observation dictionaries
        fps: Frames per second for video
    """
    try:
        # Create episode directory
        episode_dir = os.path.join(DATASET_DIR, f"episode_{episode_num:06d}")
        raw_images_dir = os.path.join(episode_dir, "raw_images")
        wrist_images_dir = os.path.join(episode_dir, "wrist_images")
        data_dir = os.path.join(episode_dir, "data")
        
        os.makedirs(episode_dir, exist_ok=True)
        os.makedirs(raw_images_dir, exist_ok=True)
        os.makedirs(wrist_images_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)
        


        # Save wrist camera frames
        if wrist_frames:
            for i, wrist_frame in enumerate(wrist_frames):
                wrist_frame_path = os.path.join(wrist_images_dir, f"frame_{i:06d}.jpg")
                cv2.imwrite(wrist_frame_path, wrist_frame)
            print(f"Saved {len(wrist_frames)} wrist frames to {wrist_images_dir}")

        
        # Save actions and states as numpy arrays
        if actions:
            actions_array = np.array(actions, dtype=np.float32)
            np.save(os.path.join(data_dir, "actions.npy"), actions_array)
            print(f"Saved actions: {data_dir}/actions.npy")
        
        if observations:
            # Extract and save states
            states = np.array([obs['state'] for obs in observations], dtype=np.float32)
            np.save(os.path.join(data_dir, "states.npy"), states)
            
            # Save frame metadata with paths and skeleton coordinates
            frame_metadata = []
            for i, obs in enumerate(observations):
                frame_info = {
                    'frame_number': i,
                    'raw_image_path': obs['raw_image_path'],
                    'wrist_image_path': obs['wrist_image_path'],
                    'state': obs['state'].tolist(),
                    'skeleton_pixels': obs.get('skeleton_pixels', {})
                }
                frame_metadata.append(frame_info)
            
            # Save frame metadata as JSON
            with open(os.path.join(data_dir, "frame_metadata.json"), "w") as f:
                json.dump(frame_metadata, f, indent=2)
            print(f"Saved frame metadata: {data_dir}/frame_metadata.json")
        
        # Save episode metadata
        metadata = {
            "episode_num": episode_num,
            "num_frames": len(frames),
            "task_instruction": CURRENT_TASK,
            "fps": fps,
            "timestamp": time.time(),
            "camera_resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}" if frames else "unknown",
            "robot_arms": ["left_arm", "right_arm"],
            "state_dimension": 14,  # 6 joints + 1 gripper for each arm
            "cameras": {
                "main_camera": "RealSense (640x480)",
                "wrist_camera": "Logitech WebCamera",
                "num_wrist_frames": len(wrist_frames),
                "robot_visualization": "disabled"
            }
        }
        
        with open(os.path.join(episode_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Episode {episode_num} saved successfully with {len(frames)} frames")
        print(f"Data structure: {episode_dir}/")
        print(f"  ├── raw_images/ (raw camera frames)")
        print(f"  ├── wrist_images/ (wrist camera frames)")
        print(f"  └── data/ (joint angles, gripper states, metadata)")
        
    except Exception as e:
        print(f"Error saving episode {episode_num}: {e}")

if __name__ == "__main__":
    # Initialize Echo device with connection check
    print("Initializing Echo device...")
    try:
        device = Echo()
        # Test connection
        test_data = device.read_pose_rad(dof_count=7, read_force_sensor=False)
        if test_data is not None:
            print("Echo device connected successfully!")
        else:
            print("Warning: Echo device may not be properly connected")
    except Exception as e:
        print(f"Error initializing Echo device: {e}")
        print("Please check Echo device connection and try again.")
        exit(1)
    
    main_camera = RealSenseCamera(capture_frequency=6, width=640, height=480)

    # Initialize wrist camera (Logitech)
    try:
        wrist_camera = WebCamera(WRIST_CAMERA_ID)
        print("Wrist camera (Logitech) initialized successfully!")
    except Exception as e:
        print(f"Warning: Could not initialize wrist camera: {e}")
        wrist_camera = None

    
    left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
    right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)

    # Move arms to base pose
    # left_arm.move_to_base_pose()
    # right_arm.move_to_base_pose()

    # Set up camera calibration for visualization
    print("Setting up camera calibration...")
    world_to_camera_matrix = setup_camera_calibration(main_camera)
    
    if world_to_camera_matrix is None:
        print("Error: Failed to set up camera calibration. Exiting.")
        exit(1)
    
    # Create camera matrix for projection using calibrated intrinsics
    camera_matrix = np.array([
        [CAMERA_INTRINSICS['fx'], 0, CAMERA_INTRINSICS['cx']],
        [0, CAMERA_INTRINSICS['fy'], CAMERA_INTRINSICS['cy']],
        [0, 0, 1]
    ])

    # REALTIME CAMERA STREAMING LOOP
    print("Starting realtime camera streaming...")
    print(f"Dataset recording: {'ENABLED' if ENABLE_DATASET_RECORDING else 'DISABLED'}")
    if ENABLE_DATASET_RECORDING:
        print(f"Data will be saved to: {DATASET_DIR}/")
        print("  ├── episode_XXXXXX/")
        print("  │   ├── raw_images/ (raw camera frames)")
        print("  │   ├── wrist_images/ (wrist camera frames)")
        print("  │   └── data/ (joint angles, gripper states, metadata)")
    if GUI_AVAILABLE:
        print("Press 'q' to quit the visualization.")
    else:
        print("GUI not available. Frames will be saved to 'output_frames' directory.")
        print("Press Ctrl+C to stop the visualization.")
    
    # Echo device functionality
    # Flag to track if we're in fallback mode (no Echo data)
    fallback_mode = False
    consecutive_failures = 0
    max_failures = 10  # Allow 10 consecutive failures before switching to fallback
    
    while True:
        # Echo device reading
        try:
            data_from_echo = device.read_pose_rad(dof_count=7, read_force_sensor=False)
            if data_from_echo is None:
                consecutive_failures += 1
                if consecutive_failures >= max_failures and not fallback_mode:
                    print(f"Echo device not responding after {max_failures} attempts. Switching to fallback mode...")
                    fallback_mode = True
                elif not fallback_mode:
                    print(f"No data received from Echo device, retrying... ({consecutive_failures}/{max_failures})")
                time.sleep(0.1)  # Small delay before retry
                continue
            else:
                consecutive_failures = 0  # Reset failure counter on success
                fallback_mode = False
        except Exception as e:
            consecutive_failures += 1
            if consecutive_failures >= max_failures and not fallback_mode:
                print(f"Echo device error after {max_failures} attempts. Switching to fallback mode...")
                fallback_mode = True
            elif not fallback_mode:
                print(f"Error reading from Echo device: {e} ({consecutive_failures}/{max_failures})")
            time.sleep(0.1)  # Small delay before retry
            continue
        
        # Check dataset collection flag from Echo device
        if not fallback_mode and len(data_from_echo) > 4:
            start_dataset_collection = data_from_echo[4]
            if start_dataset_collection and not DATASET_COLLECTION_ACTIVE:
                DATASET_COLLECTION_ACTIVE = True
                CURRENT_EPISODE = get_next_episode_number(DATASET_DIR)
                EPISODE_FRAMES = []
                EPISODE_ACTIONS = []
                EPISODE_OBSERVATIONS = []
                EPISODE_WRIST_FRAMES = []
                print(f"Dataset collection STARTED - Episode {CURRENT_EPISODE}")
            elif not start_dataset_collection and DATASET_COLLECTION_ACTIVE:
                DATASET_COLLECTION_ACTIVE = False
                print(f"Dataset collection STOPPED - Episode {CURRENT_EPISODE} with {len(EPISODE_FRAMES)} frames")
                # Save episode data
                if len(EPISODE_FRAMES) > 0:
                    save_yolo_episode(CURRENT_EPISODE, EPISODE_FRAMES, EPISODE_WRIST_FRAMES, EPISODE_ACTIONS, EPISODE_OBSERVATIONS)
            
        # Provide teleoperation to robots
        if not fallback_mode:
            provide_teleoperation(
                left_arm,
                right_arm,
                left_base_pose,
                right_base_pose,
                data_from_echo,
            )
        else:
            # In fallback mode, just continue to visualization without teleoperation
            pass
        
        # Capture frames from all cameras
        frame, depth_frame = main_camera.get_frame(depth=True)  # Get both color and depth frames
        
        if frame is not None:
            # Save raw image immediately after capture (before any visualization)
            if DATASET_COLLECTION_ACTIVE and ENABLE_DATASET_RECORDING:
                try:
                    # Create episode directories if they don't exist
                    episode_dir = os.path.join(DATASET_DIR, f"episode_{CURRENT_EPISODE:06d}")
                    raw_images_dir = os.path.join(episode_dir, "raw_images")
                    os.makedirs(raw_images_dir, exist_ok=True)
                    
                    # Save raw image (original frame without any visualization)
                    raw_image_path = os.path.join(raw_images_dir, f"frame_{len(EPISODE_FRAMES):06d}.jpg")
                    cv2.imwrite(raw_image_path, frame)
                except Exception as e:
                    print(f"Error saving raw image: {e}")
            
            # Prepare holders for dataset metadata
            r1_pixels = None
            r2_pixels = None
            r1_joints_2d = None
            r2_joints_2d = None
            # Project R1 base (0,0,0) and R2 base (1.1,0,0) to 2D pixel coordinates
            try:
                # R1 base at (0,0,0)
                r1_base = np.array([0.0, 0.0, 0.0])
                r1_pixels = project_to_2d(r1_base, camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                
                # R2 base at (1.1,0,0)
                r2_base = np.array([1.1, 0.0, 0.0])
                r2_pixels = project_to_2d(r2_base, camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                
                # Draw R1 base (no label) - DISABLED
                # if len(r1_pixels) > 0:
                #     u1, v1 = int(r1_pixels[0][0]), int(r1_pixels[0][1])
                #     if 0 <= u1 < frame.shape[1] and 0 <= v1 < frame.shape[0]:
                #         cv2.circle(frame, (u1, v1), 15, (0, 255, 0), 3)
                #         cv2.circle(frame, (u1, v1), 5, (0, 255, 0), -1)
                #     else:
                #         print(f"R1 base ({u1},{v1}) outside frame bounds")
                
                # Draw R2 base (no label) - DISABLED
                # if len(r2_pixels) > 0:
                #     u2, v2 = int(r2_pixels[0][0]), int(r2_pixels[0][1])
                #     if 0 <= u2 < frame.shape[1] and 0 <= v2 < frame.shape[0]:
                #         cv2.circle(frame, (u2, v2), 15, (255, 0, 0), 3)
                #         cv2.circle(frame, (u2, v2), 5, (255, 0, 0), -1)
                #     else:
                #         print(f"R2 base ({u2},{v2}) outside frame bounds")
                
                # Get current joint states and gripper states from UR3 robots
                try:
                    # Get R1 (left arm) joint angles and gripper position
                    r1_joint_angles = left_arm.get_current_joint_angles() if hasattr(left_arm, 'get_current_joint_angles') else None
                    r1_gripper_position = left_arm.get_current_gripper_pose() if hasattr(left_arm, 'get_current_gripper_pose') else None
                    
                    # Get R2 (right arm) joint angles and gripper position
                    r2_joint_angles = right_arm.get_current_joint_angles() if hasattr(right_arm, 'get_current_joint_angles') else None
                    r2_gripper_position = right_arm.get_current_gripper_pose() if hasattr(right_arm, 'get_current_gripper_pose') else None
                    
                    print(f"R1 Joints: {r1_joint_angles}")
                    print(f"R1 Gripper: {r1_gripper_position}")
                    print(f"R2 Joints: {r2_joint_angles}")
                    print(f"R2 Gripper: {r2_gripper_position}")
                    
                except Exception as e:
                    print(f"Error getting robot states: {e}")
                    r1_joint_angles = None
                    r1_gripper_position = gripper_config["gripper_opened_pose"]  # Default to open
                    r2_joint_angles = None
                    r2_gripper_position = gripper_config["gripper_opened_pose"]  # Default to open
                
                # Draw R1 skeleton if joint angles are available - DISABLED
                if r1_joint_angles is not None:
                    # Compute forward kinematics for R1 (including gripper)
                    r1_joint_positions_3d = forward_kinematics(r1_joint_angles, r1_gripper_position, link1_offset_sign=1.0)
                    
                    # Project 3D joint positions to 2D pixel coordinates
                    r1_joints_2d = project_to_2d(np.array(r1_joint_positions_3d), camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                    
                    # Draw R1 skeleton with gripper - DISABLED
                    # draw_robot_skeleton(frame, r1_joints_2d, robot_name="r1", color=(0, 255, 0))
                    
                    # Add gripper state information - DISABLED
                    # if r1_gripper_position is not None:
                    #     gripper_state = (
                    #         "OPEN" if r1_gripper_position <= gripper_config["gripper_opened_pose"] else "CLOSED"
                    #     )
                    #     gripper_text = f"R1 Gripper: {gripper_state} ({r1_gripper_position})"
                    #     cv2.putText(frame, gripper_text, (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Draw R2 skeleton if joint angles are available - DISABLED
                if r2_joint_angles is not None:
                    # Compute forward kinematics for R2 (including gripper) - relative to R2's own base
                    r2_joint_positions_3d = forward_kinematics(r2_joint_angles, r2_gripper_position, link1_offset_sign=-1.0)
                    
                    # Transform R2 joint positions from R2's base coordinates to world coordinates
                    # R2 is positioned at (1.1, 0, 0) in world coordinates
                    r2_world_offset = np.array([1.1, 0.0, 0.0])
                    r2_joint_positions_world = []
                    for joint_pos in r2_joint_positions_3d:
                        # Add world offset to each joint position
                        world_pos = joint_pos + r2_world_offset
                        r2_joint_positions_world.append(world_pos)
                    
                    # Project 3D joint positions to 2D pixel coordinates
                    r2_joints_2d = project_to_2d(np.array(r2_joint_positions_world), camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                    
                    # Draw R2 skeleton with gripper - DISABLED
                    # draw_robot_skeleton(frame, r2_joints_2d, robot_name="r2", color=(0, 0, 255))
                    
                    # Add gripper state information - DISABLED
                    # if r2_gripper_position is not None:
                    #     gripper_state = (
                    #         "OPEN" if r2_gripper_position <= gripper_config["gripper_opened_pose"] else "CLOSED"
                    #     )
                    #     gripper_text = f"R2 Gripper: {gripper_state} ({r2_gripper_position})"
                    #     cv2.putText(frame, gripper_text, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
            except Exception as e:
                print(f"Error projecting robot bases: {e}")
                cv2.putText(frame, f"Base projection error: {str(e)[:30]}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Collect episode data if collection is active and recording is enabled
            if DATASET_COLLECTION_ACTIVE and ENABLE_DATASET_RECORDING:
                try:
                    # Create episode directories if they don't exist
                    episode_dir = os.path.join(DATASET_DIR, f"episode_{CURRENT_EPISODE:06d}")
                    wrist_images_dir = os.path.join(episode_dir, "wrist_images")
                    data_dir = os.path.join(episode_dir, "data")
                    
                    os.makedirs(wrist_images_dir, exist_ok=True)
                    os.makedirs(data_dir, exist_ok=True)
                    
                    
                    # Prepare state array: 6 joints + 1 gripper for each arm (14 total)
                    state = np.zeros(14, dtype=np.float32)
                    if 'r1_joint_angles' in locals() and r1_joint_angles is not None:
                        state[:6] = r1_joint_angles
                    if 'r1_gripper_position' in locals() and r1_gripper_position is not None:
                        state[6] = float(r1_gripper_position[0] if hasattr(r1_gripper_position, '__iter__') else r1_gripper_position)
                    if 'r2_joint_angles' in locals() and r2_joint_angles is not None:
                        state[7:13] = r2_joint_angles
                    if 'r2_gripper_position' in locals() and r2_gripper_position is not None:
                        state[13] = float(r2_gripper_position[0] if hasattr(r2_gripper_position, '__iter__') else r2_gripper_position)
                    
                    # For now, action is zeros (can be computed from velocity or previous state)
                    action = np.zeros(14, dtype=np.float32)
                    
                    # Store episode data
                    EPISODE_FRAMES.append(frame)

                    # Capture wrist camera frame if available
                    if wrist_camera is not None:
                        try:
                            wrist_frame = wrist_camera.get_frame()
                            EPISODE_WRIST_FRAMES.append(wrist_frame)
                        except Exception as e:
                            print(f"Error capturing wrist frame: {e}")
                            # Add empty frame to maintain sync
                            EPISODE_WRIST_FRAMES.append(np.zeros_like(frame))
                    else:
                        # Add empty frame to maintain sync
                        EPISODE_WRIST_FRAMES.append(np.zeros_like(frame))

                    EPISODE_ACTIONS.append(action)
                    
                    # Prepare skeleton pixel coordinates
                    skeleton_data = {}
                    
                    # Add R1 skeleton points if available
                    if r1_joints_2d is not None and len(r1_joints_2d) > 0:
                        skeleton_data['r1_skeleton_pixels'] = r1_joints_2d.tolist()
                    else:
                        skeleton_data['r1_skeleton_pixels'] = []
                    
                    # Add R2 skeleton points if available
                    if r2_joints_2d is not None and len(r2_joints_2d) > 0:
                        skeleton_data['r2_skeleton_pixels'] = r2_joints_2d.tolist()
                    else:
                        skeleton_data['r2_skeleton_pixels'] = []
                    
                    # Add robot base pixel coordinates
                    if r1_pixels is not None and len(r1_pixels) > 0:
                        skeleton_data['r1_base_pixels'] = r1_pixels.tolist()
                    else:
                        skeleton_data['r1_base_pixels'] = []
                    
                    if r2_pixels is not None and len(r2_pixels) > 0:
                        skeleton_data['r2_base_pixels'] = r2_pixels.tolist()
                    else:
                        skeleton_data['r2_base_pixels'] = []
                    
                    EPISODE_OBSERVATIONS.append({
                        'raw_image_path': raw_image_path,
                        'wrist_image_path': os.path.join('wrist_images', f'frame_{len(EPISODE_FRAMES):06d}.jpg'),
                        'state': state,
                        'skeleton_pixels': skeleton_data
                    })
                    
                    DATASET_COUNTER += 1
                    print(f"Episode {CURRENT_EPISODE} - Frame {len(EPISODE_FRAMES)} collected")
                except Exception as e:
                    print(f"Episode data collection error: {e}")
            
            # Display all camera feeds
            if GUI_AVAILABLE:
                # Main camera feed (no robot visualization)
                cv2.imshow("Main Camera Feed", frame)

                # Wrist camera display
                if wrist_camera is not None:
                    try:
                        wrist_frame = wrist_camera.get_frame()
                        if wrist_frame is not None:
                            cv2.imshow("Wrist Camera", wrist_frame)
                    except Exception as e:
                        print(f"Error displaying wrist camera: {e}")

                

                
                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Camera feeds stopped by user.")
                    break
            else:
                # Save frame to file if GUI is not available (only if not collecting dataset)
                if not DATASET_COLLECTION_ACTIVE:
                    frame_counter += 1
                    frame_path = os.path.join("output_frames", f"frame_{frame_counter:06d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    print(f"Saved frame to {frame_path}")
                
                # Add a small delay to prevent overwhelming the system
                time.sleep(0.1)
    
    # Clean up
    cv2.destroyAllWindows()
    print("Realtime camera streaming ended.")
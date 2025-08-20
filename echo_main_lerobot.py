import numpy as np
# from tqdm import tqdm  # COMMENTED OUT - No longer used for dataset recording
import time
import math  # Added for DH params
from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
from cameras import RealSenseCamera
# from data_utils import DataCollector  # COMMENTED OUT - No longer used for dataset recording
import cv2
import os
import json
# from ultralytics import YOLO  # COMMENTED OUT - No longer used for YOLO robot detection
# import torch  # COMMENTED OUT - No longer used for YOLO

# --- UR3 Denavit-Hartenberg (DH) Parameters ---
UR3_DH_PARAMS = {
    'd': [0.1519, 0, 0, 0.11235, 0.08535, 0.0819],
    'a': [0, -0.24365, -0.21325, 0, 0, 0],
    'alpha': [math.pi/2, 0, 0, math.pi/2, -math.pi/2, 0]
}

# --- Camera Intrinsics (from calibration) ---
# Original calibration: 1920x1080
# Current usage: 1280x720
# Scale factors: 1280/1920 = 0.667, 720/1080 = 0.667
CAMERA_INTRINSICS = {
    'fx': 1370.598596677631 * 0.667,  # Scaled for 1280x720
    'fy': 1365.5183143052989 * 0.667,  # Scaled for 1280x720
    'cx': 962.7444469857406 * 0.667,   # Scaled for 1280x720
    'cy': 527.3742920092868 * 0.667    # Scaled for 1280x720
}

# Camera distortion coefficients
CAMERA_DIST_COEFFS = np.array([0.171684148969008, -0.5443142184876578, 0.0, 0.0, 0.5270278669059221])

# Camera position and orientation
CAMERA_POSITION = np.array([0.51, -0.81, 0.97])  # Camera position in meters (measured)
CAMERA_ROTATION_DOWN = -145 # Slightly adjusted rotation angle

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

left_base_pose = np.array([ 3.23574088e-04, -1.57290537e+00, -1.58544141e+00,  3.14212418e+00,
       -1.57093221e+00,  5.12081207e+02])
right_base_pose = np.array([ 1.51188497e-03, -1.56197960e+00,  1.58790112e+00,  9.43231583e-03,
        1.57371533e+00,  3.14157772e+00])

binary_gripper_pose = True
gripper_config = {
    "gripper_opened_pose": 5,
    "gripper_closed_pose": 155,
    "gripper_pose_threshold": 150
}

def forward_kinematics(joint_angles, gripper_position=None, dh_params=UR3_DH_PARAMS):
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
    
    # Add gripper position if provided
    if gripper_position is not None:
        # Robotiq 2F-85 gripper offset from tool flange
        # Correct dimensions: ~85mm total length, ~170mm from tool flange
        gripper_offset = np.array([0, 0, 0.170])  # 170mm offset in z-direction
        gripper_pos = current_transform[:3, 3] + current_transform[:3, :3] @ gripper_offset
        joint_positions.append(gripper_pos)
        
        # Add gripper finger positions (simplified model)
        if gripper_position > 0:  # If gripper is not fully closed
            # Calculate finger opening based on gripper position (0-255)
            # Fix NumPy deprecation warning by ensuring gripper_position is a scalar
            if hasattr(gripper_position, '__iter__') or hasattr(gripper_position, 'ndim'):
                # If it's an array or has ndim, extract the first element
                gripper_pos_scalar = float(gripper_position[0] if hasattr(gripper_position, '__iter__') else gripper_position.item())
            else:
                gripper_pos_scalar = float(gripper_position)
            finger_opening = float((gripper_pos_scalar / 255.0) * 0.085)  # Max opening 85mm
            finger_offset = float(finger_opening / 2.0)
            
            # Left finger
            left_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([-finger_offset, 0, 0.02])
            joint_positions.append(left_finger_pos)
            
            # Right finger
            right_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([finger_offset, 0, 0.02])
            joint_positions.append(right_finger_pos)
        else:
            # Gripper closed - fingers at center
            left_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([0, 0, 0.02])
            right_finger_pos = gripper_pos + current_transform[:3, :3] @ np.array([0, 0, 0.02])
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
        print(f"Distortion correction disabled - using raw projection")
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
    Draw robot skeleton on the frame including gripper, connected to base.
    
    Args:
        frame: OpenCV image frame
        joint_pixels: Nx2 array of pixel coordinates for joints
        robot_name: Name of the robot (r1 or r2)
        color: BGR color tuple for drawing
        gripper_positions: List of gripper-related joint indices (base, left_finger, right_finger)
        base_pixels: (u, v) coordinates of the robot base
    """
    # Draw robot arm joints as circles (first 6 joints)
    arm_joints = 6  # First 6 joints are the robot arm
    for i in range(min(arm_joints, len(joint_pixels))):
        u, v = joint_pixels[i]
        if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
            cv2.circle(frame, (int(u), int(v)), 5, color, -1)
            
            # Add text annotation with joint name
            joint_name = f"{robot_name}_joint_{i}"
            cv2.putText(frame, joint_name, (int(u) + 10, int(v) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Note: No connection from manually calibrated base to first joint
    # The first joint (joint 0) is already the calculated base position from forward kinematics
    
    # Draw connections between arm joints (robot arm segments)
    for i in range(min(arm_joints - 1, len(joint_pixels) - 1)):
        pt1 = (int(joint_pixels[i][0]), int(joint_pixels[i][1]))
        pt2 = (int(joint_pixels[i+1][0]), int(joint_pixels[i+1][1]))
        
        # Only draw if both points are within frame bounds
        if (0 <= pt1[0] < frame.shape[1] and 0 <= pt1[1] < frame.shape[0] and
            0 <= pt2[0] < frame.shape[1] and 0 <= pt2[1] < frame.shape[0]):
            cv2.line(frame, pt1, pt2, color, 2)
    
    # Draw connection from last arm joint to gripper base (if gripper exists)
    if len(joint_pixels) > 6:
        last_arm_joint = (int(joint_pixels[5][0]), int(joint_pixels[5][1]))  # Joint 5 (last arm joint)
        gripper_base = (int(joint_pixels[6][0]), int(joint_pixels[6][1]))    # Joint 6 (gripper base)
        
        # Only draw if both points are within frame bounds
        if (0 <= last_arm_joint[0] < frame.shape[1] and 0 <= last_arm_joint[1] < frame.shape[0] and
            0 <= gripper_base[0] < frame.shape[1] and 0 <= gripper_base[1] < frame.shape[0]):
            cv2.line(frame, last_arm_joint, gripper_base, color, 2)  # Use same color as arm
    
    # Draw gripper if available (joints 6, 7, 8)
    if len(joint_pixels) > 6:
        gripper_color = (255, 255, 0)  # Yellow for gripper
        
        # Draw gripper base (joint 6)
        if 6 < len(joint_pixels):
            u, v = joint_pixels[6]
            if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                cv2.circle(frame, (int(u), int(v)), 8, gripper_color, 2)
                cv2.putText(frame, f"{robot_name}_gripper", (int(u) + 10, int(v) - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, gripper_color, 1)
        
        # Draw gripper fingers (joints 7 and 8)
        if len(joint_pixels) >= 9:
            # Left finger (joint 7)
            if 7 < len(joint_pixels):
                u, v = joint_pixels[7]
                if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                    cv2.circle(frame, (int(u), int(v)), 3, gripper_color, -1)
            
            # Right finger (joint 8)
            if 8 < len(joint_pixels):
                u, v = joint_pixels[8]
                if 0 <= u < frame.shape[1] and 0 <= v < frame.shape[0]:
                    cv2.circle(frame, (int(u), int(v)), 3, gripper_color, -1)
            
            # Draw connection from gripper base to fingers
            if (6 < len(joint_pixels) and 7 < len(joint_pixels) and 8 < len(joint_pixels)):
                base_pt = (int(joint_pixels[6][0]), int(joint_pixels[6][1]))
                left_pt = (int(joint_pixels[7][0]), int(joint_pixels[7][1]))
                right_pt = (int(joint_pixels[8][0]), int(joint_pixels[8][1]))
                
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
    wrist_camera=None,
):
    if data_from_echo is None:
        return None
    left_arm_position = data_from_echo[0]
    left_gripper_position = data_from_echo[2]
    right_arm_position = data_from_echo[1]
    right_gripper_position = data_from_echo[3]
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
    # COMMENTED OUT - No longer collecting dataset
    # if data_collector is not None:
    #     data_collector.add_sample(
    #         left_arm,
    #         right_arm,
    #         left_arm_new_position,
    #         right_arm_new_position,
    #         left_gripper_position,
    #         right_gripper_position,
    #         main_camera,
    #     )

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
    
    main_camera = RealSenseCamera(capture_frequency=30, width=1280, height=720)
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

    # REALTIME SKELETON VISUALIZATION LOOP
    print("Starting realtime skeleton visualization...")
    print("Press 'q' to quit the visualization.")
    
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
        
        # Capture frame
        frame, depth_frame = main_camera.get_frame(depth=True)  # Get both color and depth frames
        if frame is not None:
            # Project R1 base (0,0,0) and R2 base (1.1,0,0) to 2D pixel coordinates
            try:
                # R1 base at (0,0,0)
                r1_base = np.array([0.0, 0.0, 0.0])
                r1_pixels = project_to_2d(r1_base, camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                
                # R2 base at (1.1,0,0)
                r2_base = np.array([1.1, 0.0, 0.0])
                r2_pixels = project_to_2d(r2_base, camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                
                # Draw R1 base
                if len(r1_pixels) > 0:
                    u1, v1 = int(r1_pixels[0][0]), int(r1_pixels[0][1])
                    if 0 <= u1 < frame.shape[1] and 0 <= v1 < frame.shape[0]:
                        cv2.circle(frame, (u1, v1), 15, (0, 255, 0), 3)  # Green circle outline
                        cv2.circle(frame, (u1, v1), 5, (0, 255, 0), -1)  # Green filled center
                        cv2.putText(frame, "R1_BASE", (u1 + 20, v1), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(frame, f"({u1},{v1})", (u1 + 20, v1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    else:
                        print(f"R1 base ({u1},{v1}) outside frame bounds")
                
                # Draw R2 base
                if len(r2_pixels) > 0:
                    u2, v2 = int(r2_pixels[0][0]), int(r2_pixels[0][1])
                    if 0 <= u2 < frame.shape[1] and 0 <= v2 < frame.shape[0]:
                        cv2.circle(frame, (u2, v2), 15, (255, 0, 0), 3)  # Red circle outline
                        cv2.circle(frame, (u2, v2), 5, (255, 0, 0), -1)  # Red filled center
                        cv2.putText(frame, "R2_BASE", (u2 + 20, v2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                        cv2.putText(frame, f"({u2},{v2})", (u2 + 20, v2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    else:
                        print(f"R2 base ({u2},{v2}) outside frame bounds")
                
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
                    r1_gripper_position = None
                    r2_joint_angles = None
                    r2_gripper_position = None
                
                # Draw R1 skeleton if joint angles are available
                if r1_joint_angles is not None:
                    # Compute forward kinematics for R1 (including gripper)
                    r1_joint_positions_3d = forward_kinematics(r1_joint_angles, r1_gripper_position)
                    
                    # Project 3D joint positions to 2D pixel coordinates
                    r1_joints_2d = project_to_2d(np.array(r1_joint_positions_3d), camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
                    
                    # Draw R1 skeleton with gripper
                    draw_robot_skeleton(frame, r1_joints_2d, robot_name="r1", color=(0, 255, 0))
                    
                    # Add gripper state information
                    if r1_gripper_position is not None:
                        # Use gripper configuration values: opened=5, closed=155
                        gripper_state = "OPEN" if r1_gripper_position <= gripper_config["gripper_opened_pose"] else "CLOSED"
                        gripper_text = f"R1 Gripper: {gripper_state} ({r1_gripper_position})"
                        cv2.putText(frame, gripper_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Draw R2 skeleton if joint angles are available
                if r2_joint_angles is not None:
                    # Compute forward kinematics for R2 (including gripper) - relative to R2's own base
                    r2_joint_positions_3d = forward_kinematics(r2_joint_angles, r2_gripper_position)
                    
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
                    
                    # Draw R2 skeleton with gripper
                    draw_robot_skeleton(frame, r2_joints_2d, robot_name="r2", color=(0, 0, 255))
                    
                    # Add gripper state information
                    if r2_gripper_position is not None:
                        gripper_state = "OPEN" if r2_gripper_position >= 128 else "CLOSED"
                        gripper_text = f"R2 Gripper: {gripper_state} ({r2_gripper_position}/255)"
                        cv2.putText(frame, gripper_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
            except Exception as e:
                print(f"Error projecting robot bases: {e}")
                cv2.putText(frame, f"Base projection error: {str(e)[:30]}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Display the frame with robot bases
            cv2.imshow("Camera Feed with Robot Bases", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Camera feed stopped by user.")
                break
    
    # Clean up
    cv2.destroyAllWindows()
    print("Realtime skeleton visualization ended.")

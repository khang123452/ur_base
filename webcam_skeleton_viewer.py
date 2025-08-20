import numpy as np
import time
import math
import cv2
import os
import json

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
CAMERA_ROTATION_DOWN = -145  # Slightly adjusted rotation angle

WORLD_TO_CAMERA_MATRIX = None  # Will be calculated during initialization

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

def setup_camera_calibration():
    """
    One-time setup for camera calibration.
    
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

def generate_test_joint_angles():
    """
    Generate test joint angles for demonstration.
    Returns realistic UR3 joint angles in radians.
    """
    # Test joint angles (in radians) - you can modify these
    test_angles = np.array([
        0.0,      # Base rotation
        0.5,      # Shoulder
        -1.0,     # Elbow
        0.0,      # Wrist 1
        0.0,      # Wrist 2
        0.0       # Wrist 3
    ])
    return test_angles

def main():
    # Set up camera calibration
    print("Setting up camera calibration...")
    world_to_camera_matrix = setup_camera_calibration()
    
    if world_to_camera_matrix is None:
        print("Error: Failed to set up camera calibration. Exiting.")
        return
    
    # Create camera matrix for projection using calibrated intrinsics
    camera_matrix = np.array([
        [CAMERA_INTRINSICS['fx'], 0, CAMERA_INTRINSICS['cx']],
        [0, CAMERA_INTRINSICS['fy'], CAMERA_INTRINSICS['cy']],
        [0, 0, 1]
    ])

    # Initialize webcam
    print("Initializing webcam...")
    cap = cv2.VideoCapture(8)  # Use default webcam (usually 0)
    
    # Set webcam resolution to match calibration
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting 3D keypoint visualization...")
    print("Press 'q' to quit, 'r' to reset joint angles, '1-6' to adjust joints.")
    
    # Test joint angles
    joint_angles = generate_test_joint_angles()
    gripper_position = 128  # Middle position for testing
    
    while True:
        # Capture frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam.")
            break
            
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
            
            # Draw R2 base
            if len(r2_pixels) > 0:
                u2, v2 = int(r2_pixels[0][0]), int(r2_pixels[0][1])
                if 0 <= u2 < frame.shape[1] and 0 <= v2 < frame.shape[0]:
                    cv2.circle(frame, (u2, v2), 15, (255, 0, 0), 3)  # Red circle outline
                    cv2.circle(frame, (u2, v2), 5, (255, 0, 0), -1)  # Red filled center
                    cv2.putText(frame, "R2_BASE", (u2 + 20, v2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    cv2.putText(frame, f"({u2},{v2})", (u2 + 20, v2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            # Draw R1 skeleton with test joint angles
            r1_joint_positions_3d = forward_kinematics(joint_angles, gripper_position)
            r1_joints_2d = project_to_2d(np.array(r1_joint_positions_3d), camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
            draw_robot_skeleton(frame, r1_joints_2d, robot_name="r1", color=(0, 255, 0))
            
            # Draw R2 skeleton with test joint angles (offset by 1.1m in X)
            r2_joint_positions_3d = forward_kinematics(joint_angles, gripper_position)
            r2_world_offset = np.array([1.1, 0.0, 0.0])
            r2_joint_positions_world = []
            for joint_pos in r2_joint_positions_3d:
                world_pos = joint_pos + r2_world_offset
                r2_joint_positions_world.append(world_pos)
            
            r2_joints_2d = project_to_2d(np.array(r2_joint_positions_world), camera_matrix, WORLD_TO_CAMERA_MATRIX, CAMERA_DIST_COEFFS)
            draw_robot_skeleton(frame, r2_joints_2d, robot_name="r2", color=(0, 0, 255))
            
            # Add information overlay
            gripper_state = "OPEN" if gripper_position <= 5 else "CLOSED"
            cv2.putText(frame, f"R1 Gripper: {gripper_state} ({gripper_position})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"R2 Gripper: {gripper_state} ({gripper_position})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(frame, "Press 'q' to quit, 'r' to reset, '1-6' to adjust joints", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        except Exception as e:
            print(f"Error projecting robot bases: {e}")
            cv2.putText(frame, f"Projection error: {str(e)[:30]}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Display the frame
        cv2.imshow("3D Keypoint Visualization", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('r'):
            joint_angles = generate_test_joint_angles()
            print("Reset joint angles")
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
            joint_idx = key - ord('1')
            joint_angles[joint_idx] += 0.1
            print(f"Joint {joint_idx + 1}: {joint_angles[joint_idx]:.2f}")
        elif key == ord('g'):
            gripper_position = (gripper_position + 20) % 256
            print(f"Gripper position: {gripper_position}")
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("3D keypoint visualization ended.")

if __name__ == "__main__":
    main() 
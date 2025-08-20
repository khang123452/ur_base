import numpy as np
import time
import math
import cv2
import os

# --- UR3 Denavit-Hartenberg (DH) Parameters ---
UR3_DH_PARAMS = {
    'd': [0.1519, 0, 0, 0.11235, 0.08535, 0.0819],
    'a': [0, -0.24365, -0.21325, 0, 0, 0],
    'alpha': [math.pi/2, 0, 0, math.pi/2, -math.pi/2, 0]
}

# --- Camera Intrinsics (from calibration) ---
CAMERA_INTRINSICS = {
    'fx': 1370.598596677631,
    'fy': 1365.5183143052989,
    'cx': 962.7444469857406,
    'cy': 527.3742920092868
}

# Camera distortion coefficients
CAMERA_DIST_COEFFS = np.array([0.171684148969008, -0.5443142184876578, 0.0, 0.0, 0.5270278669059221])

# --- World and Camera Setup ---
# World coordinates of the robot bases
R1_BASE_WORLD_POS = np.array([0.0, 0.0, 0.01])
R2_BASE_WORLD_POS = np.array([1.1, 0.0, 0.01])

# Camera position and orientation relative to the world origin
CAMERA_POSITION = np.array([0.55, -0.8, 1.0])
CAMERA_ROTATION_DOWN = -135  # Degrees Yaw (around X-axis)

# --- Mock Classes for Standalone Execution ---
# These classes simulate the hardware inputs to allow the visualization to run.
# Replace these with your actual hardware classes when deploying.

class MockEcho:
    """ Mocks the Echo teleoperation device. """
    def read_pose_rad(self, **kwargs):
        # Simulate some dummy data
        time.sleep(0.03) # Simulate 30fps
        return [np.zeros(6), np.zeros(6), 128, 128, 0]

class MockRealSenseCamera:
    """ Mocks the RealSense camera to provide a blank frame. """
    def __init__(self, width, height, **kwargs):
        self.width = width
        self.height = height
        # Create a reusable blank frame
        self.blank_frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def get_frame(self, **kwargs):
        # Return a copy of the blank frame
        return self.blank_frame.copy(), None

class MockUR3Teleop:
    """ Mocks the UR3 robot arm to simulate joint angle changes. """
    def __init__(self, **kwargs):
        self.base_pose = kwargs.get('base_pose', np.zeros(6))
        self.joint_angles = self.base_pose.copy()
        self.gripper_pose = 128
        self.start_time = time.time()

    def get_current_joint_angles(self):
        # Simulate a simple sine wave motion for visualization
        elapsed_time = time.time() - self.start_time
        self.joint_angles[1] = self.base_pose[1] + math.sin(elapsed_time) * 0.5  # Elbow motion
        self.joint_angles[3] = self.base_pose[3] + math.cos(elapsed_time) * 0.5  # Wrist motion
        return self.joint_angles

    def get_current_gripper_pose(self):
        return self.gripper_pose

    def move_to_pose(self, **kwargs):
        # In the mock, we don't need to do anything here
        pass

# --- Core Functions ---

def forward_kinematics(joint_angles, gripper_position=None, dh_params=UR3_DH_PARAMS):
    """
    Compute forward kinematics for UR3 robot using DH parameters.
    Returns a list of 3D positions for each joint in the robot's base frame.
    """
    joint_positions = [np.array([0.0, 0.0, 0.0])] # Start with base at origin
    current_transform = np.eye(4)
    
    for i in range(6):
        theta, d, a, alpha = joint_angles[i], dh_params['d'][i], dh_params['a'][i], dh_params['alpha'][i]
        
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
        
        transform = np.array([
            [cos_theta, -sin_theta * cos_alpha, sin_theta * sin_alpha, a * cos_theta],
            [sin_theta, cos_theta * cos_alpha, -cos_theta * sin_alpha, a * sin_theta],
            [0, sin_alpha, cos_alpha, d],
            [0, 0, 0, 1]
        ])
        
        current_transform = current_transform @ transform
        joint_positions.append(current_transform[:3, 3])
    
    if gripper_position is not None:
        gripper_base = joint_positions[-1]
        gripper_offset = np.array([0, 0, 0.170]) # 170mm offset in z-direction
        gripper_center = gripper_base + current_transform[:3, :3] @ gripper_offset
        joint_positions.append(gripper_center)

        finger_opening = (gripper_position / 255.0) * 0.085 / 2.0
        left_finger_pos = gripper_center + current_transform[:3, :3] @ np.array([0, finger_opening, 0.02])
        right_finger_pos = gripper_center + current_transform[:3, :3] @ np.array([0, -finger_opening, 0.02])
        joint_positions.append(left_finger_pos)
        joint_positions.append(right_finger_pos)
        
    return np.array(joint_positions)


def project_to_2d(points_3d, camera_matrix, world_to_camera_matrix, dist_coeffs):
    """
    Projects 3D points from world coordinates to 2D pixel coordinates.
    """
    # Get rotation and translation vectors from the world_to_camera matrix
    rvec, _ = cv2.Rodrigues(world_to_camera_matrix[:3, :3])
    tvec = world_to_camera_matrix[:3, 3]
    
    # Project 3D points to an image plane
    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, camera_matrix, dist_coeffs)
    
    return points_2d.reshape(-1, 2).astype(int)


def draw_robot_skeleton(frame, joint_pixels, color=(0, 255, 0)):
    """
    Draws the robot skeleton on the frame.
    """
    # Define connections between joints for drawing lines
    # Base->Shoulder->Elbow->Wrist1->Wrist2->Wrist3->GripperBase
    arm_connections = [(i, i + 1) for i in range(7)]
    # GripperBase->LeftFinger, GripperBase->RightFinger
    gripper_connections = [(7, 8), (7, 9)]
    all_connections = arm_connections + gripper_connections

    # Draw lines for links
    for start_idx, end_idx in all_connections:
        if start_idx < len(joint_pixels) and end_idx < len(joint_pixels):
            start_point = tuple(joint_pixels[start_idx])
            end_point = tuple(joint_pixels[end_idx])
            cv2.line(frame, start_point, end_point, color, 2)

    # Draw circles for joints
    for i, point in enumerate(joint_pixels):
        cv2.circle(frame, tuple(point), 5, color, -1)
        # Add joint number annotation
        cv2.putText(frame, str(i), (point[0] + 5, point[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def setup_world_to_camera_matrix(camera_pos, rotation_angle_deg):
    """
    Creates the 4x4 world-to-camera transformation matrix.
    NOTE: This is a simplified setup. A real system should use a robust
    calibration method (e.g., with ArUco markers) to find this matrix.
    """
    # Convert rotation angle to radians
    rotation_angle_rad = np.radians(rotation_angle_deg)
    
    # Create rotation matrix for rotation around the X-axis
    # This assumes the camera is looking down. Adjust if your setup is different.
    rot_x = np.array([
        [1, 0, 0],
        [0, np.cos(rotation_angle_rad), -np.sin(rotation_angle_rad)],
        [0, np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)]
    ])
    
    # The camera view matrix is the inverse of the camera's pose in the world
    # Inverse of a rotation matrix is its transpose
    camera_rotation_in_world = rot_x.T
    # Inverse of a translation is its negative, rotated by the inverse rotation
    camera_translation_in_world = -camera_rotation_in_world @ camera_pos
    
    # Create the 4x4 view matrix
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = camera_rotation_in_world
    world_to_camera[:3, 3] = camera_translation_in_world
    
    return world_to_camera


if __name__ == "__main__":
    # Use Mock classes for demonstration
    device = MockEcho()
    main_camera = MockRealSenseCamera(width=1920, height=1080)
    left_arm = MockUR3Teleop(base_pose=np.array([0, -math.pi/2, math.pi/2, -math.pi/2, -math.pi/2, 0]))
    right_arm = MockUR3Teleop(base_pose=np.array([0, -math.pi/2, math.pi/2, -math.pi/2, -math.pi/2, 0]))

    # --- Setup for Visualization ---
    print("Setting up digital twin visualization...")
    
    # 1. Create the world-to-camera transformation matrix
    world_to_camera_matrix = setup_world_to_camera_matrix(CAMERA_POSITION, CAMERA_ROTATION_DOWN)
    
    # 2. Create the camera intrinsic matrix
    camera_matrix = np.array([
        [CAMERA_INTRINSICS['fx'], 0, CAMERA_INTRINSICS['cx']],
        [0, CAMERA_INTRINSICS['fy'], CAMERA_INTRINSICS['cy']],
        [0, 0, 1]
    ])

    print("Starting realtime skeleton visualization...")
    print("Press 'q' to quit the visualization.")
    
    while True:
        # In a real scenario, you would get data from your teleop device here
        data_from_echo = device.read_pose_rad(dof_count=7, read_force_sensor=False)
        
        # Capture frame
        frame, _ = main_camera.get_frame()
        if frame is None:
            continue

        try:
            # --- Get current robot states ---
            left_joint_angles = left_arm.get_current_joint_angles()
            right_joint_angles = right_arm.get_current_joint_angles()
            left_gripper_pos = left_arm.get_current_gripper_pose()
            right_gripper_pos = right_arm.get_current_gripper_pose()
            
            # --- Draw R1 (Left Arm) Skeleton ---
            if left_joint_angles is not None:
                # a. Compute FK to get 3D joint positions in the robot's frame
                joint_pos_3d_local = forward_kinematics(left_joint_angles, left_gripper_pos)
                # b. Transform to world coordinates by adding the base offset
                joint_pos_3d_world = joint_pos_3d_local + R1_BASE_WORLD_POS
                # c. Project 3D world points to 2D pixel coordinates
                joints_2d = project_to_2d(joint_pos_3d_world, camera_matrix, world_to_camera_matrix, CAMERA_DIST_COEFFS)
                # d. Draw the skeleton
                draw_robot_skeleton(frame, joints_2d, color=(0, 255, 0)) # Green for left
            
            # --- Draw R2 (Right Arm) Skeleton ---
            if right_joint_angles is not "None":
                # a. Compute FK
                joint_pos_3d_local = forward_kinematics(right_joint_angles, right_gripper_pos)
                # b. Transform to world coordinates
                joint_pos_3d_world = joint_pos_3d_local + R2_BASE_WORLD_POS
                # c. Project to 2D
                joints_2d = project_to_2d(joint_pos_3d_world, camera_matrix, world_to_camera_matrix, CAMERA_DIST_COEFFS)
                # d. Draw the skeleton
                draw_robot_skeleton(frame, joints_2d, color=(0, 0, 255)) # Red for right

        except Exception as e:
            print(f"Visualization error: {e}")
            cv2.putText(frame, f"Error: {e}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show the frame
        cv2.imshow("Digital Twin Visualization", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Visualization stopped by user.")
            break
    
    cv2.destroyAllWindows()
    print("Realtime skeleton visualization ended.")

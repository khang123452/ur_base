import numpy as np
import time
import math  # Added for DH params
from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
from cameras import RealSenseCamera, WebCamera
import cv2
import os
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading

# --- UR3 Denavit-Hartenberg (DH) Parameters ---
UR3_DH_PARAMS = {
    'd': [0.1519, 0, 0, 0.11235, 0.08535, 0.0819],
    'a': [0, -0.24365, -0.21325, 0, 0, 0],
    'alpha': [math.pi/2, 0, 0, math.pi/2, -math.pi/2, 0]
}

# Teleoperation data storage for plotting
TELEOP_DATA = {
    'timestamps': [],
    'echo_left_joints': [],
    'echo_right_joints': [],
    'echo_left_gripper': [],
    'echo_right_gripper': [],
    'robot_left_joints': [],
    'robot_right_joints': [],
    'robot_left_gripper': [],
    'robot_right_gripper': [],
    'robot_left_pose': [],  # [x, y, z, roll, pitch, yaw]
    'robot_right_pose': [],  # [x, y, z, roll, pitch, yaw]
}

# Plotting setup
plt.ion()  # Interactive mode
fig, axes = plt.subplots(3, 2, figsize=(15, 12))
fig.suptitle('Teleoperation Control Signals vs Robot Response', fontsize=16)

# Initialize plot lines
plot_lines = {}
for i, arm in enumerate(['Left', 'Right']):
    # Joint angles comparison
    axes[0, i].set_title(f'{arm} Arm - Joint Angles')
    axes[0, i].set_xlabel('Time (s)')
    axes[0, i].set_ylabel('Joint Angle (rad)')
    axes[0, i].grid(True)
    
    # Gripper comparison
    axes[1, i].set_title(f'{arm} Arm - Gripper Position')
    axes[1, i].set_xlabel('Time (s)')
    axes[1, i].set_ylabel('Gripper Position')
    axes[1, i].grid(True)
    
    # End-effector pose
    axes[2, i].set_title(f'{arm} Arm - End-Effector Pose')
    axes[2, i].set_xlabel('Time (s)')
    axes[2, i].set_ylabel('Position (m) / Angle (rad)')
    axes[2, i].grid(True)

plt.tight_layout()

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
    
    return joint_positions, current_transform

def get_end_effector_pose(joint_angles, dh_params=UR3_DH_PARAMS):
    """
    Get end-effector pose (position and orientation) from joint angles.
    
    Args:
        joint_angles: Array of 6 joint angles in radians
        dh_params: Dictionary containing d, a, alpha parameters
    
    Returns:
        pose: [x, y, z, roll, pitch, yaw] in meters and radians
    """
    _, transform_matrix = forward_kinematics(joint_angles, None, dh_params)
    
    # Extract position
    position = transform_matrix[:3, 3]
    
    # Extract orientation (rotation matrix to euler angles)
    rotation_matrix = transform_matrix[:3, :3]
    
    # Convert rotation matrix to roll, pitch, yaw
    # Using ZYX convention (roll around X, pitch around Y, yaw around Z)
    sy = np.sqrt(rotation_matrix[0, 0] * rotation_matrix[0, 0] + rotation_matrix[1, 0] * rotation_matrix[1, 0])
    singular = sy < 1e-6
    
    if not singular:
        roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        pitch = np.arctan2(-rotation_matrix[2, 0], sy)
        yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        roll = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        pitch = np.arctan2(-rotation_matrix[2, 0], sy)
        yaw = 0
    
    return np.array([position[0], position[1], position[2], roll, pitch, yaw])

def update_plots():
    """Update the real-time plots with current teleoperation data."""
    global TELEOP_DATA, plot_lines, axes
    
    if len(TELEOP_DATA['timestamps']) == 0:
        return
    
    # Clear previous plots
    for ax in axes.flat:
        ax.clear()
    
    # Re-setup plot titles and labels
    for i, arm in enumerate(['Left', 'Right']):
        # Joint angles comparison
        axes[0, i].set_title(f'{arm} Arm - Joint Angles')
        axes[0, i].set_xlabel('Time (s)')
        axes[0, i].set_ylabel('Joint Angle (rad)')
        axes[0, i].grid(True)
        
        # Gripper comparison
        axes[1, i].set_title(f'{arm} Arm - Gripper Position')
        axes[1, i].set_xlabel('Time (s)')
        axes[1, i].set_ylabel('Gripper Position')
        axes[1, i].grid(True)
        
        # End-effector pose
        axes[2, i].set_title(f'{arm} Arm - End-Effector Pose')
        axes[2, i].set_xlabel('Time (s)')
        axes[2, i].set_ylabel('Position (m) / Angle (rad)')
        axes[2, i].grid(True)
    
    timestamps = np.array(TELEOP_DATA['timestamps'])
    
    # Plot joint angles
    for i, arm in enumerate(['left', 'right']):
        echo_joints = np.array(TELEOP_DATA[f'echo_{arm}_joints'])
        robot_joints = np.array(TELEOP_DATA[f'robot_{arm}_joints'])
        
        if len(echo_joints) > 0 and len(robot_joints) > 0:
            for j in range(6):
                axes[0, i].plot(timestamps, echo_joints[:, j], '--', alpha=0.7, label=f'Echo J{j+1}')
                axes[0, i].plot(timestamps, robot_joints[:, j], '-', alpha=0.7, label=f'Robot J{j+1}')
            axes[0, i].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot gripper positions
    for i, arm in enumerate(['left', 'right']):
        echo_gripper = np.array(TELEOP_DATA[f'echo_{arm}_gripper'])
        robot_gripper = np.array(TELEOP_DATA[f'robot_{arm}_gripper'])
        
        if len(echo_gripper) > 0 and len(robot_gripper) > 0:
            axes[1, i].plot(timestamps, echo_gripper, '--', label='Echo Gripper', alpha=0.7)
            axes[1, i].plot(timestamps, robot_gripper, '-', label='Robot Gripper', alpha=0.7)
            axes[1, i].legend()
    
    # Plot end-effector poses
    for i, arm in enumerate(['left', 'right']):
        robot_pose = np.array(TELEOP_DATA[f'robot_{arm}_pose'])
        
        if len(robot_pose) > 0:
            # Position (x, y, z)
            axes[2, i].plot(timestamps, robot_pose[:, 0], '-', label='X (m)', alpha=0.7)
            axes[2, i].plot(timestamps, robot_pose[:, 1], '-', label='Y (m)', alpha=0.7)
            axes[2, i].plot(timestamps, robot_pose[:, 2], '-', label='Z (m)', alpha=0.7)
            # Orientation (roll, pitch, yaw)
            axes[2, i].plot(timestamps, robot_pose[:, 3], '--', label='Roll (rad)', alpha=0.7)
            axes[2, i].plot(timestamps, robot_pose[:, 4], '--', label='Pitch (rad)', alpha=0.7)
            axes[2, i].plot(timestamps, robot_pose[:, 5], '--', label='Yaw (rad)', alpha=0.7)
            axes[2, i].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.01)



def provide_teleoperation(
    left_arm,
    right_arm,
    left_base_pose,
    right_base_pose,
    data_from_echo,
):
    """Provide teleoperation control to the robots based on Echo device input."""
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
    
    # Initialize wrist cameras
    try:
        left_wrist_camera = WebCamera(camera_id=4)  # Adjust ID based on your setup
        print("Left wrist camera initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize left wrist camera: {e}")
        left_wrist_camera = None
    
    try:
        right_wrist_camera = WebCamera(camera_id=4)  # Adjust ID based on your setup
        print("Right wrist camera initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize right wrist camera: {e}")
        right_wrist_camera = None
    
    left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
    right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)

    # Move arms to base pose
    # left_arm.move_to_base_pose()
    # right_arm.move_to_base_pose()

    # TELEOPERATION AND PLOTTING LOOP
    print("Starting teleoperation with real-time plotting...")
    print("Press 'q' to quit the teleoperation.")
    
    # Echo device functionality
    # Flag to track if we're in fallback mode (no Echo data)
    fallback_mode = False
    consecutive_failures = 0
    max_failures = 10  # Allow 10 consecutive failures before switching to fallback
    start_time = time.time()
    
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
        
        current_time = time.time() - start_time
        
        # Collect teleoperation data
        if not fallback_mode and len(data_from_echo) >= 4:
            # Extract Echo data
            echo_left_joints = np.array(data_from_echo[0][:6])  # First 6 joints
            echo_right_joints = np.array(data_from_echo[1][:6])  # First 6 joints
            echo_left_gripper = data_from_echo[2]
            echo_right_gripper = data_from_echo[3]
            
            # Get robot current state
            try:
                robot_left_joints = left_arm.get_current_joint_angles()
                robot_right_joints = right_arm.get_current_joint_angles()
                robot_left_gripper = left_arm.get_current_gripper_pose()
                robot_right_gripper = right_arm.get_current_gripper_pose()
                
                # Calculate end-effector poses
                robot_left_pose = get_end_effector_pose(robot_left_joints)
                robot_right_pose = get_end_effector_pose(robot_right_joints)
                
                # Store data
                TELEOP_DATA['timestamps'].append(current_time)
                TELEOP_DATA['echo_left_joints'].append(echo_left_joints)
                TELEOP_DATA['echo_right_joints'].append(echo_right_joints)
                TELEOP_DATA['echo_left_gripper'].append(echo_left_gripper)
                TELEOP_DATA['echo_right_gripper'].append(echo_right_gripper)
                TELEOP_DATA['robot_left_joints'].append(robot_left_joints)
                TELEOP_DATA['robot_right_joints'].append(robot_right_joints)
                TELEOP_DATA['robot_left_gripper'].append(robot_left_gripper)
                TELEOP_DATA['robot_right_gripper'].append(robot_right_gripper)
                TELEOP_DATA['robot_left_pose'].append(robot_left_pose)
                TELEOP_DATA['robot_right_pose'].append(robot_right_pose)
                
                # Keep only last 1000 data points to prevent memory issues
                max_points = 1000
                if len(TELEOP_DATA['timestamps']) > max_points:
                    for key in TELEOP_DATA:
                        TELEOP_DATA[key] = TELEOP_DATA[key][-max_points:]
                
                # Update plots every 10 frames
                if len(TELEOP_DATA['timestamps']) % 10 == 0:
                    update_plots()
                    
            except Exception as e:
                print(f"Error getting robot state: {e}")
            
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
            # In fallback mode, just continue without teleoperation
            pass
        
        # Capture and display wrist camera feeds
        left_wrist_frame = None
        right_wrist_frame = None
        
        if left_wrist_camera is not None:
            try:
                left_wrist_frame = left_wrist_camera.get_frame()
            except Exception as e:
                print(f"Error reading left wrist camera: {e}")
        
        if right_wrist_camera is not None:
            try:
                right_wrist_frame = right_wrist_camera.get_frame()
            except Exception as e:
                print(f"Error reading right wrist camera: {e}")
        
        # Display wrist camera feeds
        if left_wrist_frame is not None:
            cv2.imshow("Left Wrist Camera", left_wrist_frame)
        
        if right_wrist_frame is not None:
            cv2.imshow("Right Wrist Camera", right_wrist_frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Teleoperation stopped by user.")
            break
    
    # Clean up
    cv2.destroyAllWindows()
    if left_wrist_camera is not None:
        left_wrist_camera.release()
    if right_wrist_camera is not None:
        right_wrist_camera.release()
    print("Teleoperation ended.")
    print(f"Total data points collected: {len(TELEOP_DATA['timestamps'])}")
    
    # Save final plot
    plt.savefig('teleoperation_analysis.png', dpi=300, bbox_inches='tight')
    print("Final plot saved as 'teleoperation_analysis.png'")

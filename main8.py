import os
import numpy as np
import time
import math  # Added for DH params
from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
import json

# Global frame counter for saving frames
frame_counter = 0

# =============================================================================
# DATASET RECORDING CONTROL
# =============================================================================
# Set ENABLE_DATASET_RECORDING = False to completely disable dataset recording
# When False: No data will be saved even if Echo device triggers collection
# When True: Data will be saved to iw_data/ folder when Echo device triggers collection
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
EPISODE_ACTIONS = []
EPISODE_OBSERVATIONS = []

# Task instruction for current episode
CURRENT_TASK = "Left arm teleoperation only"  # Updated task for single arm
# Create dataset directory
os.makedirs(DATASET_DIR, exist_ok=True)

# --- UR3e Denavit-Hartenberg (DH) Parameters (aligned with visual_ur3.py) ---
UR3_DH_PARAMS = {
    'd': [0.15185, 0.0, 0.0, 0.13105, 0.08535, 0.09210],
    'a': [0.0, -0.24355, -0.21320, 0.0, 0.0, 0.0],
    'alpha': [math.pi/2, 0.0, 0.0, math.pi/2, -math.pi/2, 0.0]
}


# --- Configuration ---
left_ip = "192.168.88.40"   # IP address for the left arm

left_base_pose = np.array([ 1.12726621e-03, -1.59727937e+00, -1.59664518e+00,  3.13690615e+00,
       -1.57519609e+00, -3.03760177e+00])

binary_gripper_pose = True
gripper_config = {
    "gripper_opened_pose": 0,      # Fully open position
    "gripper_closed_pose": 180,    # Fully closed position (maximum closure)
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


def provide_teleoperation_left_arm_only(left_arm, left_base_pose, data_from_echo):
    """
    Provide teleoperation for left arm only.
    
    Args:
        left_arm: Left arm UR3Teleop object
        left_base_pose: Base pose for left arm
        data_from_echo: Data from Echo device [left_arm_position, right_arm_position, left_gripper, right_gripper, start_collection, sensitivity_mode]
    """
    if data_from_echo is None:
        return None
    
    # Extract left arm data from Echo device
    left_arm_position = data_from_echo[0]  # Left arm position
    left_gripper_position = data_from_echo[2]  # Left gripper position
    
    # Apply binary gripper logic: if gripper should be closed, use maximum closure
    if binary_gripper_pose:
        # Convert continuous gripper position to binary (open/closed)
        left_gripper_binary = (
            gripper_config["gripper_closed_pose"] if left_gripper_position >= gripper_config["gripper_pose_threshold"] 
            else gripper_config["gripper_opened_pose"]
        )
        left_gripper_position = left_gripper_binary
    
    # Apply sensitivity mode
    sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0
    if sensitivity_mode == 0:
        left_arm_new_position = left_base_pose + left_arm_position
    elif sensitivity_mode == 1:
        left_arm_new_position = left_base_pose + left_arm_position / 1.25
    else:
        left_arm_new_position = left_base_pose + left_arm_position / 1.75
    
    # Move left arm
    if left_arm is not None:
        left_arm.move_to_pose(
            joints_positions=left_arm_new_position,
            gripper_position=left_gripper_position,
        )

def save_yolo_episode(episode_num, actions, observations):
    """
    Save episode data in YOLO format with organized folder structure.
    
    Args:
        episode_num: Episode number
        actions: List of action arrays
        observations: List of observation dictionaries
    """
    try:
        # Create episode directory
        episode_dir = os.path.join(DATASET_DIR, f"episode_{episode_num:06d}")
        data_dir = os.path.join(episode_dir, "data")
        
        os.makedirs(episode_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)

        # Save actions and states as numpy arrays
        if actions:
            actions_array = np.array(actions, dtype=np.float32)
            np.save(os.path.join(data_dir, "actions.npy"), actions_array)
            print(f"Saved actions: {data_dir}/actions.npy")
        
        if observations:
            # Extract and save states
            states = np.array([obs['state'] for obs in observations], dtype=np.float32)
            np.save(os.path.join(data_dir, "states.npy"), states)
            
            # Save frame metadata with skeleton coordinates
            frame_metadata = []
            for i, obs in enumerate(observations):
                frame_info = {
                    'frame_number': i,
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
            "num_frames": len(observations),
            "task_instruction": CURRENT_TASK,
            "timestamp": time.time(),
            "robot_arms": ["left_arm_only"],
            "state_dimension": 7,  # 6 joints + 1 gripper for left arm only
            "cameras": {
                "main_camera": "disabled",
                "wrist_camera": "disabled",
                "robot_visualization": "disabled"
            }
        }
        
        with open(os.path.join(episode_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Episode {episode_num} saved successfully with {len(observations)} frames")
        print(f"Data structure: {episode_dir}/")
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
    
    # Initialize only left arm
    left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)

    # REALTIME TELEOPERATION LOOP - LEFT ARM ONLY
    print("Starting realtime teleoperation for LEFT ARM ONLY...")
    print(f"Dataset recording: {'ENABLED' if ENABLE_DATASET_RECORDING else 'DISABLED'}")
    if ENABLE_DATASET_RECORDING:
        print(f"Data will be saved to: {DATASET_DIR}/")
        print("  ├── episode_XXXXXX/")
        print("  │   └── data/ (joint angles, gripper states, metadata)")
    print("Press Ctrl+C to stop the teleoperation.")
    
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
                EPISODE_ACTIONS = []
                EPISODE_OBSERVATIONS = []
                print(f"Dataset collection STARTED - Episode {CURRENT_EPISODE}")
            elif not start_dataset_collection and DATASET_COLLECTION_ACTIVE:
                DATASET_COLLECTION_ACTIVE = False
                print(f"Dataset collection STOPPED - Episode {CURRENT_EPISODE} with {len(EPISODE_OBSERVATIONS)} frames")
                # Save episode data
                if len(EPISODE_OBSERVATIONS) > 0:
                    save_yolo_episode(CURRENT_EPISODE, EPISODE_ACTIONS, EPISODE_OBSERVATIONS)
        
        # Provide teleoperation to left arm only
        if not fallback_mode:
            provide_teleoperation_left_arm_only(left_arm, left_base_pose, data_from_echo)
        
        # Collect episode data if collection is active and recording is enabled
        if DATASET_COLLECTION_ACTIVE and ENABLE_DATASET_RECORDING:
            try:
                # Create episode directories if they don't exist
                episode_dir = os.path.join(DATASET_DIR, f"episode_{CURRENT_EPISODE:06d}")
                data_dir = os.path.join(episode_dir, "data")
                
                os.makedirs(data_dir, exist_ok=True)
                
                # Prepare state array: 6 joints + 1 gripper for left arm only (7 total)
                state = np.zeros(7, dtype=np.float32)
                
                # Get left arm joint angles and gripper position
                try:
                    left_joint_angles = left_arm.get_current_joint_angles() if hasattr(left_arm, 'get_current_joint_angles') else None
                    left_gripper_position = left_arm.get_current_gripper_pose() if hasattr(left_arm, 'get_current_gripper_pose') else None
                    
                    if left_joint_angles is not None:
                        state[:6] = left_joint_angles
                    if left_gripper_position is not None:
                        state[6] = float(left_gripper_position[0] if hasattr(left_gripper_position, '__iter__') else left_gripper_position)
                except Exception as e:
                    print(f"Error getting left arm state: {e}")
                
                # For now, action is zeros (can be computed from velocity or previous state)
                action = np.zeros(7, dtype=np.float32)
                
                EPISODE_ACTIONS.append(action)
                
                # Prepare skeleton pixel coordinates (empty for left arm only mode)
                skeleton_data = {}
                
                EPISODE_OBSERVATIONS.append({
                    'state': state,
                    'skeleton_pixels': skeleton_data
                })
                
                DATASET_COUNTER += 1
                print(f"Episode {CURRENT_EPISODE} - Frame {len(EPISODE_OBSERVATIONS)} collected")
            except Exception as e:
                print(f"Episode data collection error: {e}")
        
        # Add a small delay to prevent overwhelming the system
        time.sleep(0.1)
    
    # Clean up
    print("Realtime teleoperation ended.")


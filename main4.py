import os
# Force Qt to use X11 (xcb) when Wayland plugin is unavailable
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
import time
import math  # Added for DH params
from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
from cameras import RealSenseCamera, WebCamera
import cv2
import json
import pandas as pd
import gc  # Add garbage collection

# Try to import psutil for memory monitoring, fallback if not available
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not available. Memory monitoring disabled.")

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
# Dataset recording directories and counter
DATASET_DIR = "my_robot_dataset"
DATASET_COUNTER = 0
# Dataset collection state
DATASET_COLLECTION_ACTIVE = False
# Episode tracking
CURRENT_EPISODE = 0
EPISODE_FRAMES = []  # Keep this for backward compatibility but won't store actual frames
EPISODE_ACTIONS = []
EPISODE_OBSERVATIONS = []
EPISODE_WRIST_LEFT_FRAMES = []  # Keep this for backward compatibility but won't store actual frames
EPISODE_WRIST_RIGHT_FRAMES = []  # Keep this for backward compatibility but won't store actual frames
EPISODE_FRAME_COUNT = 0  # Track number of frames saved to disk
# Task instruction for current episode
CURRENT_TASK = "Put the green cube in the blue box"  # Default task, can be updated

def get_last_episode_number():
    """
    Automatically detect the last episode number from existing data.
    Returns the highest episode number found, or 0 if no episodes exist.
    """
    try:
        # Check temp_frames directory for existing episodes
        frames_dir = "temp_frames"  # Hardcode since FRAMES_DIR is defined later
        if os.path.exists(frames_dir):
            episode_dirs = []
            for item in os.listdir(frames_dir):
                if item.startswith("episode_") and os.path.isdir(os.path.join(frames_dir, item)):
                    try:
                        episode_num = int(item.split('_')[1])
                        episode_dirs.append(episode_num)
                    except (ValueError, IndexError):
                        continue
            
            if episode_dirs:
                last_episode = max(episode_dirs)
                print(f"Found existing episodes up to episode {last_episode}")
                return last_episode
        
        # Also check my_robot_dataset for parquet files
        data_dir = os.path.join(DATASET_DIR, "data", "chunk-000")
        if os.path.exists(data_dir):
            parquet_files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
            episode_numbers = []
            for parquet_file in parquet_files:
                try:
                    episode_num = int(parquet_file.split('_')[1].split('.')[0])
                    episode_numbers.append(episode_num)
                except (ValueError, IndexError):
                    continue
            
            if episode_numbers:
                last_episode = max(episode_numbers)
                print(f"Found existing parquet files up to episode {last_episode}")
                return last_episode
        
        print("No existing episodes found, starting from episode 1")
        return 0
        
    except Exception as e:
        print(f"Error detecting last episode number: {e}")
        return 0

# Initialize episode number to continue from where we left off
CURRENT_EPISODE = get_last_episode_number()

def show_episode_status():
    """Display current episode status and existing data."""
    print("\n" + "="*60)
    print("📊 EPISODE STATUS")
    print("="*60)
    print(f"🎯 Next episode to collect: Episode {CURRENT_EPISODE + 1}")
    
    # Count existing episodes
    temp_episodes = 0
    parquet_episodes = 0
    
    if os.path.exists(FRAMES_DIR):
        temp_episodes = len([d for d in os.listdir(FRAMES_DIR) 
                           if d.startswith("episode_") and os.path.isdir(os.path.join(FRAMES_DIR, d))])
    
    data_dir = os.path.join(DATASET_DIR, "data", "chunk-000")
    if os.path.exists(data_dir):
        parquet_episodes = len([f for f in os.listdir(data_dir) if f.endswith('.parquet')])
    
    print(f"📁 Existing episodes in temp_frames/: {temp_episodes}")
    print(f"📊 Existing episodes in dataset/: {parquet_episodes}")
    
    if CURRENT_EPISODE > 0:
        print(f"✅ Continuing from episode {CURRENT_EPISODE + 1}")
    else:
        print("🆕 Starting fresh from episode 1")
    
    print("="*60)
    print()

# Memory management settings
MAX_EPISODE_FRAMES = 1000  # Reduced limit to prevent memory issues
MEMORY_THRESHOLD = 70  # Reduced percentage before forcing cleanup

# Video settings to reduce memory usage
VIDEO_FPS = 15  # Reduced from 30 to save memory
VIDEO_QUALITY = 0.8  # Reduce video quality to save memory
COMPRESSION_ENABLED = True  # Enable video compression

# Performance settings
PRINT_ROBOT_STATES = False  # Set to False to reduce console spam
PRINT_FRAME_COUNT = 50  # Print frame count every N frames

# Frame saving settings
SAVE_FRAMES_TO_DISK = True  # Save frames to disk instead of keeping in memory
FRAMES_DIR = "temp_frames"  # Directory to store temporary frames
SKIP_VIDEO_CONVERSION = True  # Skip video conversion to prevent crashes - SET TO TRUE FOR STABILITY
AUTO_CLEANUP_FRAMES = False  # Automatically delete frame files after video conversion (WARNING: irreversible)

def check_memory_usage():
    """Check current memory usage and return percentage."""
    if PSUTIL_AVAILABLE:
        try:
            memory = psutil.virtual_memory()
            return memory.percent
        except:
            return 0
    else:
        # Fallback: return 0 if psutil is not available
        return 0

def save_frame_to_disk(frame, episode_num, frame_num, camera_type):
    """
    Save a single frame to disk.
    
    Args:
        frame: The frame to save
        episode_num: Episode number
        frame_num: Frame number within the episode
        camera_type: Type of camera ('main', 'wrist_left', 'wrist_right')
    
    Returns:
        str: Path to the saved frame file
    """
    try:
        # Create episode directory structure: temp_frames/episode_XXXXXX/camera_type/
        episode_dir = os.path.join(FRAMES_DIR, f"episode_{episode_num:06d}", camera_type)
        os.makedirs(episode_dir, exist_ok=True)
        
        # Save frame with episode and frame number in filename
        frame_path = os.path.join(episode_dir, f"episode_{episode_num:06d}_frame_{frame_num:06d}.jpg")
        cv2.imwrite(frame_path, frame)
        
        return frame_path
    except Exception as e:
        print(f"Error saving frame {frame_num} for {camera_type}: {e}")
        return None

def convert_frames_to_video(episode_num, camera_type, fps=VIDEO_FPS):
    """
    Convert saved frames to MP4 video with improved memory management.
    
    Args:
        episode_num: Episode number
        camera_type: Type of camera ('main', 'wrist_left', 'wrist_right')
        fps: Frames per second for the video
    
    Returns:
        str: Path to the created video file
    """
    try:
        # Source directory with frames
        frames_dir = os.path.join(FRAMES_DIR, f"episode_{episode_num:06d}", camera_type)
        
        if not os.path.exists(frames_dir):
            print(f"Frames directory not found: {frames_dir}")
            return None
        
        # Get all frame files
        frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
        
        if not frame_files:
            print(f"No frame files found in {frames_dir}")
            return None
        
        print(f"Converting {len(frame_files)} frames for episode {episode_num}, camera {camera_type}...")
        
        # Read first frame to get dimensions
        first_frame_path = os.path.join(frames_dir, frame_files[0])
        first_frame = cv2.imread(first_frame_path)
        if first_frame is None:
            print(f"Could not read first frame: {first_frame_path}")
            return None
        
        h, w, _ = first_frame.shape
        del first_frame  # Free memory immediately
        
        # Create video file path
        video_path = os.path.join(DATASET_DIR, "videos", "chunk-000", f"camera_{camera_type}", f"episode_{episode_num:06d}.mp4")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        
        # Try different codecs in order of preference
        codecs_to_try = ['mp4v', 'avc1', 'XVID']
        out = None
        
        for codec in codecs_to_try:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
                if out.isOpened():
                    print(f"Using codec: {codec}")
                    break
                else:
                    out.release()
                    out = None
            except Exception as e:
                print(f"Failed to use codec {codec}: {e}")
                if out is not None:
                    out.release()
                    out = None
        
        if out is None:
            print(f"Could not create video writer for {video_path}")
            return None
        
        # Write frames to video with memory management
        frame_count = 0
        batch_size = 20  # Reduced batch size for better memory management
        
        try:
            for i in range(0, len(frame_files), batch_size):
                batch_files = frame_files[i:i + batch_size]
                
                for frame_file in batch_files:
                    frame_path = os.path.join(frames_dir, frame_file)
                    
                    # Read frame
                    frame = cv2.imread(frame_path)
                    
                    if frame is not None:
                        # Ensure frame has correct dimensions
                        if frame.shape[:2] != (h, w):
                            frame = cv2.resize(frame, (w, h))
                        
                        out.write(frame)
                        frame_count += 1
                        
                        # Free frame memory immediately
                        del frame
                    
                    # Memory cleanup every few frames
                    if frame_count % 20 == 0:
                        cleanup_memory()
                
                # More aggressive cleanup between batches
                cleanup_memory()
                
                # Progress update
                if frame_count % 100 == 0:
                    print(f"  Converted {frame_count}/{len(frame_files)} frames...")
            
            out.release()
            print(f"Successfully converted {frame_count} frames to video: {video_path}")
            
            return video_path
            
        except Exception as e:
            print(f"Error during video writing: {e}")
            if out is not None:
                out.release()
            return None
        
    except Exception as e:
        print(f"Error converting frames to video for episode {episode_num}, camera {camera_type}: {e}")
        return None

def cleanup_memory():
    """Force garbage collection and memory cleanup."""
    gc.collect()
    time.sleep(0.1)  # Small delay to allow memory cleanup

# Create dataset directory structure
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "data", "chunk-000"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_main"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_wrist_left"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_wrist_right"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "meta"), exist_ok=True)

# --- UR3 Denavit-Hartenberg (DH) Parameters ---
UR3_DH_PARAMS = {
    'd': [0.15185, 0.0, 0.0, 0.13105, 0.08535, 0.09210],
    'a': [0.0, -0.24355, -0.21320, 0.0, 0.0, 0.0],
    'alpha': [math.pi/2, 0.0, 0.0, math.pi/2, -math.pi/2, 0.0]
}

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

def save_lerobot_episode(episode_num, frame_count, actions, observations, fps=VIDEO_FPS):
    """
    Save episode data in LeRobot format with proper directory structure.
    Frames are already saved to disk, so we just convert them to videos.
    
    Args:
        episode_num: Episode number
        frame_count: Number of frames in the episode
        actions: List of action arrays
        observations: List of observation dictionaries
        fps: Frames per second for video
    """
    try:
        print(f"Starting to save episode {episode_num} with {frame_count} frames...")
        episode_str = f"episode_{episode_num:06d}"
        
        # Check memory before starting
        memory_usage = check_memory_usage()
        print(f"Memory usage before saving: {memory_usage:.1f}%")
        
        # Convert saved frames to videos
        if SAVE_FRAMES_TO_DISK and not SKIP_VIDEO_CONVERSION:
            try:
                # Convert main camera frames to video
                print("Converting main camera frames to video...")
                main_video_path = convert_frames_to_video(episode_num, 'main', fps)
                
                # Convert left wrist camera frames to video
                print("Converting left wrist camera frames to video...")
                left_wrist_video_path = convert_frames_to_video(episode_num, 'wrist_left', fps)
                
                # Convert right wrist camera frames to video
                print("Converting right wrist camera frames to video...")
                right_wrist_video_path = convert_frames_to_video(episode_num, 'wrist_right', fps)
                
            except Exception as e:
                print(f"Error during video conversion: {e}")
                print("Video conversion failed, but frame files are preserved.")
        elif SKIP_VIDEO_CONVERSION:
            print("Skipping video conversion as requested. Frame files preserved in temp_frames/")
        else:
            print("No frames to convert (SAVE_FRAMES_TO_DISK is False)")
        
        # Auto-cleanup frame files if enabled
        if AUTO_CLEANUP_FRAMES and SAVE_FRAMES_TO_DISK and not SKIP_VIDEO_CONVERSION:
            try:
                import shutil
                episode_frames_dir = os.path.join(FRAMES_DIR, f"episode_{episode_num:06d}")
                if os.path.exists(episode_frames_dir):
                    shutil.rmtree(episode_frames_dir)
                    print(f"Auto-cleaned up frame files for episode {episode_num}")
            except Exception as e:
                print(f"Error during auto-cleanup: {e}")
        
        # Create parquet data with error handling
        if observations and actions:
            try:
                # Prepare data for parquet - only save metadata, not image arrays
                data = []
                for i, (obs, action) in enumerate(zip(observations, actions)):
                    row = {
                        'episode_id': episode_num,
                        'step_id': i,
                        'action': action.tolist(),
                        'state': obs['state'].tolist(),
                        # Don't store image arrays in memory - reference frame files instead
                        'frame_main': f"episode_{episode_num:06d}_frame_{i:06d}.jpg",
                        'frame_wrist_left': f"episode_{episode_num:06d}_frame_{i:06d}.jpg", 
                        'frame_wrist_right': f"episode_{episode_num:06d}_frame_{i:06d}.jpg",
                        'task_instruction': CURRENT_TASK
                    }
                    data.append(row)
                    
                    # Memory cleanup every 100 rows to prevent buildup
                    if i % 100 == 0:
                        cleanup_memory()
                
                # Save as parquet
                df = pd.DataFrame(data)
                cleanup_memory()  # Clean up after creating DataFrame
                parquet_path = os.path.join(DATASET_DIR, "data", "chunk-000", f"{episode_str}.parquet")
                # Ensure directory exists before saving
                os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
                df.to_parquet(parquet_path, index=False)
                del df  # Free DataFrame memory immediately
                cleanup_memory()  # Clean up after saving
                print(f"Saved parquet data: {parquet_path}")
                
            except Exception as e:
                print(f"Error saving parquet data: {e}")
        
        # Clear the data lists immediately to free memory
        observations.clear()
        actions.clear()
        cleanup_memory()
        
        print(f"Episode {episode_num} saved successfully with {frame_count} frames")
        
        # Update meta files after each episode
        update_meta_files()
        
    except Exception as e:
        print(f"Critical error saving episode {episode_num}: {e}")
        # Force cleanup even on error
        cleanup_memory()

def update_meta_files():
    """
    Update meta files (info.json, stats.json) after saving episodes.
    """
    try:
        # Ensure meta directory exists
        meta_dir = os.path.join(DATASET_DIR, "meta")
        os.makedirs(meta_dir, exist_ok=True)
        
        # Count episodes
        data_dir = os.path.join(DATASET_DIR, "data", "chunk-000")
        if os.path.exists(data_dir):
            parquet_files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
            num_episodes = len(parquet_files)
        else:
            num_episodes = 0
        
        # Create info.json
        info = {
            "dataset_name": "my_robot_dataset",
            "version": "1.0.0",
            "description": "Robot teleoperation dataset with dual UR3 robots and multiple cameras",
            "num_episodes": num_episodes,
            "created_at": time.time(),
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [14],
                    "names": [
                        "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4", "left_joint_5", "left_joint_6", "left_gripper",
                        "right_joint_1", "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5", "right_joint_6", "right_gripper"
                    ]
                },
                "action": {
                    "dtype": "float32",
                    "shape": [14]
                },
                "observation.images.third_person_camera": {
                    "dtype": "video",
                    "shape": [480, 640, 3]
                },
                "observation.images.left_wrist_camera": {
                    "dtype": "video",
                    "shape": [240, 320, 3]
                },
                "observation.images.right_wrist_camera": {
                    "dtype": "video",
                    "shape": [240, 320, 3]
                }
            },
            "camera_config": {
                "camera_main": "RealSense D435i",
                "camera_wrist_left": "WebCamera (ID: 6)",
                "camera_wrist_right": "WebCamera (ID: 4)",
                "resolution": {
                    "camera_main": [480, 640, 3],
                    "camera_wrist_left": [240, 320, 3],
                    "camera_wrist_right": [240, 320, 3]
                }
            },
            "robot_config": {
                "left_arm": "UR3",
                "right_arm": "UR3",
                "left_gripper": "Robotiq 2F-85",
                "right_gripper": "Robotiq 2F-85"
            }
        }
        
        with open(os.path.join(DATASET_DIR, "meta", "info.json"), "w") as f:
            json.dump(info, f, indent=2)
        
        # Create stats.json
        stats = {
            "total_episodes": num_episodes,
            "total_frames": num_episodes * 100,  # Approximate, can be updated with actual count
            "dataset_size_mb": 0,  # Can be calculated if needed
            "last_updated": time.time()
        }
        
        with open(os.path.join(DATASET_DIR, "meta", "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
            
        print(f"Updated meta files with {num_episodes} episodes")
        
    except Exception as e:
        print(f"Error updating meta files: {e}")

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
    
    # Initialize wrist cameras (adjust camera IDs as needed)
    try:
        left_wrist_camera = WebCamera(camera_id=12)  # Adjust ID based on your setup
        print("Left wrist camera initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize left wrist camera: {e}")
        left_wrist_camera = None
    
    try:
        right_wrist_camera = WebCamera(camera_id=10)  # Adjust ID based on your setup
        print("Right wrist camera initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize right wrist camera: {e}")
        right_wrist_camera = None
    
    left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
    right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200, binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)

    # Move arms to base pose
    # left_arm.move_to_base_pose()
    # right_arm.move_to_base_pose()

    # Show episode status
    show_episode_status()

    # DATASET COLLECTION AND WRIST CAMERA LOOP
    print("Starting dataset collection with wrist camera display...")
    print("Press 'q' to quit the visualization.")
    
    # Echo device functionality
    # Flag to track if we're in fallback mode (no Echo data)
    fallback_mode = False
    consecutive_failures = 0
    max_failures = 10  # Allow 10 consecutive failures before switching to fallback
    
    try:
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
                    CURRENT_EPISODE += 1
                    EPISODE_FRAMES = []
                    EPISODE_ACTIONS = []
                    EPISODE_OBSERVATIONS = []
                    EPISODE_WRIST_LEFT_FRAMES = []
                    EPISODE_WRIST_RIGHT_FRAMES = []
                    EPISODE_FRAME_COUNT = 0  # Reset frame counter
                    print(f"Dataset collection STARTED - Episode {CURRENT_EPISODE}")
                elif not start_dataset_collection and DATASET_COLLECTION_ACTIVE:
                    DATASET_COLLECTION_ACTIVE = False
                    print(f"Dataset collection STOPPED - Episode {CURRENT_EPISODE} with {EPISODE_FRAME_COUNT} frames")
                    # Save episode data
                    if EPISODE_FRAME_COUNT > 0:
                        try:
                            save_lerobot_episode(CURRENT_EPISODE, EPISODE_FRAME_COUNT, EPISODE_ACTIONS, EPISODE_OBSERVATIONS)
                            # Clear episode data after successful save
                            EPISODE_FRAMES.clear()
                            EPISODE_ACTIONS.clear()
                            EPISODE_OBSERVATIONS.clear()
                            EPISODE_WRIST_LEFT_FRAMES.clear()
                            EPISODE_WRIST_RIGHT_FRAMES.clear()
                            EPISODE_FRAME_COUNT = 0
                            cleanup_memory()
                        except Exception as e:
                            print(f"Failed to save episode {CURRENT_EPISODE}: {e}")
                            # Clear data even if save failed to prevent memory buildup
                            EPISODE_FRAMES.clear()
                            EPISODE_ACTIONS.clear()
                            EPISODE_OBSERVATIONS.clear()
                            EPISODE_WRIST_LEFT_FRAMES.clear()
                            EPISODE_WRIST_RIGHT_FRAMES.clear()
                            EPISODE_FRAME_COUNT = 0
                            cleanup_memory()
                
                # Check for episode length limit to prevent memory issues
                if DATASET_COLLECTION_ACTIVE and EPISODE_FRAME_COUNT >= MAX_EPISODE_FRAMES:
                    print(f"Episode {CURRENT_EPISODE} reached maximum length ({MAX_EPISODE_FRAMES} frames). Stopping collection.")
                    DATASET_COLLECTION_ACTIVE = False
                    # Save the episode
                    if EPISODE_FRAME_COUNT > 0:
                        try:
                            save_lerobot_episode(CURRENT_EPISODE, EPISODE_FRAME_COUNT, EPISODE_ACTIONS, EPISODE_OBSERVATIONS)
                            # Clear episode data after successful save
                            EPISODE_FRAMES.clear()
                            EPISODE_ACTIONS.clear()
                            EPISODE_OBSERVATIONS.clear()
                            EPISODE_WRIST_LEFT_FRAMES.clear()
                            EPISODE_WRIST_RIGHT_FRAMES.clear()
                            EPISODE_FRAME_COUNT = 0
                            cleanup_memory()
                        except Exception as e:
                            print(f"Failed to save episode {CURRENT_EPISODE}: {e}")
                            # Clear data even if save failed
                            EPISODE_FRAMES.clear()
                            EPISODE_ACTIONS.clear()
                            EPISODE_OBSERVATIONS.clear()
                            EPISODE_WRIST_LEFT_FRAMES.clear()
                            EPISODE_WRIST_RIGHT_FRAMES.clear()
                            EPISODE_FRAME_COUNT = 0
                            cleanup_memory()
            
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
            
            # Capture wrist camera frames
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
            
            if frame is not None:
                # Get current joint states and gripper states from UR3 robots for dataset collection
                try:
                    # Get R1 (left arm) joint angles and gripper position
                    r1_joint_angles = left_arm.get_current_joint_angles() if hasattr(left_arm, 'get_current_joint_angles') else None
                    r1_gripper_position = left_arm.get_current_gripper_pose() if hasattr(left_arm, 'get_current_gripper_pose') else None
                    
                    # Get R2 (right arm) joint angles and gripper position
                    r2_joint_angles = right_arm.get_current_joint_angles() if hasattr(right_arm, 'get_current_joint_angles') else None
                    r2_gripper_position = right_arm.get_current_gripper_pose() if hasattr(right_arm, 'get_current_gripper_pose') else None
                    
                    if PRINT_ROBOT_STATES:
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
                
                # Collect episode data if collection is active
                if DATASET_COLLECTION_ACTIVE:
                    try:
                        # Check memory usage periodically
                        if EPISODE_FRAME_COUNT % 100 == 0:
                            memory_usage = check_memory_usage()
                            if memory_usage > MEMORY_THRESHOLD:
                                print(f"Warning: High memory usage ({memory_usage:.1f}%). Forcing cleanup...")
                                cleanup_memory()
                        
                        # Resize images to required dimensions
                        # Main camera: resize to (480, 640, 3)
                        main_img_resized = cv2.resize(frame, (640, 480))
                        
                        # Wrist cameras: resize to (240, 320, 3) if available
                        wrist_1_img = np.zeros((240, 320, 3), dtype=np.uint8)
                        wrist_2_img = np.zeros((240, 320, 3), dtype=np.uint8)
                        
                        if left_wrist_frame is not None:
                            wrist_1_img = cv2.resize(left_wrist_frame, (320, 240))
                        if right_wrist_frame is not None:
                            wrist_2_img = cv2.resize(right_wrist_frame, (320, 240))
                        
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
                        
                        # Save frames to disk instead of storing in memory
                        if SAVE_FRAMES_TO_DISK:
                            # Save main camera frame
                            main_frame_path = save_frame_to_disk(main_img_resized, CURRENT_EPISODE, EPISODE_FRAME_COUNT, 'main')
                            
                            # Save left wrist camera frame
                            if left_wrist_frame is not None:
                                left_wrist_resized = cv2.resize(left_wrist_frame, (640, 480))
                                left_wrist_frame_path = save_frame_to_disk(left_wrist_resized, CURRENT_EPISODE, EPISODE_FRAME_COUNT, 'wrist_left')
                            else:
                                # Create black frame if no left wrist camera available
                                black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                                left_wrist_frame_path = save_frame_to_disk(black_frame, CURRENT_EPISODE, EPISODE_FRAME_COUNT, 'wrist_left')
                            
                            # Save right wrist camera frame
                            if right_wrist_frame is not None:
                                right_wrist_resized = cv2.resize(right_wrist_frame, (640, 480))
                                right_wrist_frame_path = save_frame_to_disk(right_wrist_resized, CURRENT_EPISODE, EPISODE_FRAME_COUNT, 'wrist_right')
                            else:
                                # Create black frame if no right wrist camera available
                                black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                                right_wrist_frame_path = save_frame_to_disk(black_frame, CURRENT_EPISODE, EPISODE_FRAME_COUNT, 'wrist_right')
                        
                        # Store episode data (only metadata, not frames)
                        EPISODE_FRAMES.append(None)  # Placeholder for compatibility
                        EPISODE_ACTIONS.append(action)
                        EPISODE_OBSERVATIONS.append({
                            # Don't store image arrays in memory - they're saved to disk
                            'state': state
                        })
                        
                        # Store wrist camera frame placeholders for compatibility
                        EPISODE_WRIST_LEFT_FRAMES.append(None)
                        EPISODE_WRIST_RIGHT_FRAMES.append(None)
                        
                        # Increment frame counter
                        EPISODE_FRAME_COUNT += 1
                        DATASET_COUNTER += 1
                        
                        if PRINT_FRAME_COUNT > 0 and DATASET_COUNTER % PRINT_FRAME_COUNT == 0:
                            print(f"Episode {CURRENT_EPISODE} - Frame {EPISODE_FRAME_COUNT} collected and saved to disk")
                        
                        # Periodic memory cleanup during collection
                        if EPISODE_FRAME_COUNT % 200 == 0:
                            cleanup_memory()
                            
                    except Exception as e:
                        print(f"Episode data collection error: {e}")
                        # Continue collection even if one frame fails
            
            # Display all camera feeds
            if GUI_AVAILABLE:
                # Main camera feed
                cv2.imshow("Main Camera", frame)
                
                # Display wrist cameras if available
                if left_wrist_frame is not None:
                    cv2.imshow("Left Wrist Camera", left_wrist_frame)
                
                if right_wrist_frame is not None:
                    cv2.imshow("Right Wrist Camera", right_wrist_frame)
                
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
                
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C)")
    except Exception as e:
        print(f"Critical error in main loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up resources
        print("Cleaning up resources...")
        
        # Save any remaining episode data
        if DATASET_COLLECTION_ACTIVE and EPISODE_FRAME_COUNT > 0:
            print(f"Saving remaining episode data ({EPISODE_FRAME_COUNT} frames)...")
            try:
                save_lerobot_episode(CURRENT_EPISODE, EPISODE_FRAME_COUNT, EPISODE_ACTIONS, EPISODE_OBSERVATIONS)
            except Exception as e:
                print(f"Failed to save remaining episode: {e}")
        
        # Clear all episode data
        EPISODE_FRAMES.clear()
        EPISODE_ACTIONS.clear()
        EPISODE_OBSERVATIONS.clear()
        EPISODE_WRIST_LEFT_FRAMES.clear()
        EPISODE_WRIST_RIGHT_FRAMES.clear()
        
        # Force memory cleanup
        cleanup_memory()
        
        # Close camera resources
        cv2.destroyAllWindows()
        if left_wrist_camera is not None:
            try:
                left_wrist_camera.release()
            except Exception as e:
                print(f"Error releasing left wrist camera: {e}")
        if right_wrist_camera is not None:
            try:
                right_wrist_camera.release()
            except Exception as e:
                print(f"Error releasing right wrist camera: {e}")
        
        print("Dataset collection and camera visualization ended.")
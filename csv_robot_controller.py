#!/usr/bin/env python3
"""
CSV to Real Robot Controller with Frame Capture
Reads joint commands from CSV file and sends them to real robots via ur_rtde
Captures RGB frames from RealSense camera and saves them to scene folders
Press 'S' to advance to next joint command and capture frame
"""

import os
import cv2
import pandas as pd
import numpy as np
import time
from cameras import RealSenseCamera
from ur_rtde import UR3Teleop

# =============================================================================
# CONFIGURATION - MODIFY THESE PATHS AS NEEDED
# =============================================================================

# Path to CSV file with joint commands
CSV_FILE_PATH = "deployment/smooth_traj/scene_036.csv"

# Path to recorded scenes folder (where captured frames will be saved)
RECORDED_SCENES_PATH = "deployment/recorded_scenes"

# Scene name (will create folder with this name)
SCENE_NAME = "scene_036"

# Robot configuration (same as main2.py)
LEFT_IP = "192.168.88.40"   # IP address for the left arm
RIGHT_IP = "192.168.88.56"  # IP address for the right arm

LEFT_BASE_POSE = np.array([ 1.12726621e-03, -1.59727937e+00, -1.59664518e+00,  3.13690615e+00,
       -1.57519609e+00, -3.03760177e+00])

RIGHT_BASE_POSE = np.array([ 1.42724637e-03, -1.56209928e+00,  1.58802128e+00,  9.54020023e-03,
        1.57366729e+00, -3.09566480e+00])

BINARY_GRIPPER_POSE = True
GRIPPER_CONFIG = {
    "gripper_opened_pose": 0,      # Open position
    "gripper_closed_pose": 255,    # Closed position
    "gripper_pose_threshold": 1.0  # Threshold: >= 1.0 = closed, < 1.0 = open
}

# =============================================================================

class CSVRobotController:
    def __init__(self, csv_path, scene_name, recorded_scenes_path):
        """Initialize the CSV robot controller"""
        self.csv_path = csv_path
        self.scene_name = scene_name
        self.recorded_scenes_path = recorded_scenes_path
        
        # Create scene directory
        self.scene_dir = os.path.join(recorded_scenes_path, scene_name)
        os.makedirs(self.scene_dir, exist_ok=True)
        
        # Load CSV data
        self.df = pd.read_csv(csv_path)
        self.current_frame = 0
        self.total_frames = len(self.df)
        
        print(f"📊 Loaded CSV: {csv_path}")
        print(f"📈 Total frames: {self.total_frames}")
        print(f"📁 Scene directory: {self.scene_dir}")
        
        # Initialize camera
        try:
            self.camera = RealSenseCamera(capture_frequency=30, width=1280, height=720)
            print("✅ RealSense camera initialized")
        except Exception as e:
            print(f"❌ Error initializing RealSense camera: {e}")
            self.camera = None
        
        # Initialize robots
        self.left_arm = None
        self.right_arm = None
        
        try:
            self.left_arm = UR3Teleop(
                ip=LEFT_IP, 
                base_pose=LEFT_BASE_POSE, 
                lookahead_time=0.1, 
                gain=200, 
                binary_gripper_pose=BINARY_GRIPPER_POSE, 
                gripper_config=GRIPPER_CONFIG, 
                use_gripper=True
            )
            print("✅ Left arm initialized")
        except Exception as e:
            print(f"⚠️  Could not initialize left arm: {e}")
        
        try:
            self.right_arm = UR3Teleop(
                ip=RIGHT_IP, 
                base_pose=RIGHT_BASE_POSE, 
                lookahead_time=0.1, 
                gain=200, 
                binary_gripper_pose=BINARY_GRIPPER_POSE, 
                gripper_config=GRIPPER_CONFIG, 
                use_gripper=True
            )
            print("✅ Right arm initialized")
        except Exception as e:
            print(f"⚠️  Could not initialize right arm: {e}")
    
    def normalize_joint_angles(self, joints):
        """Normalize joint angles, handling wrapped joints"""
        normalized = []
        for i, joint in enumerate(joints):
            # Special handling for last joint (wrist_3_joint) - unwrap by subtracting 2π*81
            if i == 5:  # Last joint (index 5)
                joint = joint - (2 * np.pi * 81)
                print(f"🔧 Normalized joint {i}: {joints[i]:.3f} → {joint:.3f}")
            
            # Clamp to reasonable UR3 joint limits (-π to π)
            joint = np.clip(joint, -np.pi, np.pi)
            normalized.append(joint)
        
        return normalized

    def normalize_gripper_value(self, gripper_value):
        """Normalize gripper value from 0-1.5 range to 0-255 range"""
        # Clamp to valid range first
        gripper_value = np.clip(gripper_value, 0.0, 1.5)
        # Normalize to 0-255 range
        normalized_value = (gripper_value / 1.5) * 255.0
        return normalized_value

    def get_joint_commands(self, frame_idx):
        """Extract joint commands for a specific frame"""
        if frame_idx >= self.total_frames:
            return None, None
        
        row = self.df.iloc[frame_idx]
        
        # Extract left arm joints (6 joints + gripper)
        left_joints_raw = [
            row['left_shoulder_pan_joint'],
            row['left_shoulder_lift_joint'],
            row['left_elbow_joint'],
            row['left_wrist_1_joint'],
            row['left_wrist_2_joint'],
            row['left_wrist_3_joint']
        ]
        left_gripper_raw = row['left_finger_joint']
        
        # Extract right arm joints (6 joints + gripper)
        right_joints_raw = [
            row['right_shoulder_pan_joint'],
            row['right_shoulder_lift_joint'],
            row['right_elbow_joint'],
            row['right_wrist_1_joint'],
            row['right_wrist_2_joint'],
            row['right_wrist_3_joint']
        ]
        right_gripper_raw = row['right_finger_joint']
        
        # Normalize joint angles
        left_joints = self.normalize_joint_angles(left_joints_raw)
        right_joints = self.normalize_joint_angles(right_joints_raw)
        
        # Normalize gripper values from 0-1.5 to 0-255
        left_gripper = self.normalize_gripper_value(left_gripper_raw)
        right_gripper = self.normalize_gripper_value(right_gripper_raw)
        
        return (left_joints, left_gripper), (right_joints, right_gripper)
    
    def send_joint_commands(self, left_cmd, right_cmd):
        """Send joint commands to robots"""
        left_joints, left_gripper = left_cmd
        right_joints, right_gripper = right_cmd
        
        # Apply binary gripper control
        if BINARY_GRIPPER_POSE:
            # Binary mode: convert to open/closed based on original CSV values (0-1.5 range)
            # Get original gripper values for threshold comparison
            row = self.df.iloc[self.current_frame]
            left_gripper_orig = row['left_finger_joint']
            right_gripper_orig = row['right_finger_joint']
            
            left_gripper_continuous = (
                GRIPPER_CONFIG["gripper_closed_pose"] if left_gripper_orig >= GRIPPER_CONFIG["gripper_pose_threshold"] 
                else GRIPPER_CONFIG["gripper_opened_pose"]
            )
            right_gripper_continuous = (
                GRIPPER_CONFIG["gripper_closed_pose"] if right_gripper_orig >= GRIPPER_CONFIG["gripper_pose_threshold"] 
                else GRIPPER_CONFIG["gripper_opened_pose"]
            )
        else:
            # Continuous mode: use normalized gripper values, clamped to valid range
            left_gripper_continuous = np.clip(left_gripper, GRIPPER_CONFIG["gripper_opened_pose"], GRIPPER_CONFIG["gripper_closed_pose"])
            right_gripper_continuous = np.clip(right_gripper, GRIPPER_CONFIG["gripper_opened_pose"], GRIPPER_CONFIG["gripper_closed_pose"])
        
        # Send commands to robots
        if self.left_arm is not None:
            try:
                self.left_arm.move_to_pose(
                    joints_positions=np.array(left_joints),
                    gripper_position=left_gripper_continuous
                )
                print(f"🤖 Left arm: {[f'{j:.3f}' for j in left_joints]} | Gripper: {left_gripper_continuous:.1f}")
            except Exception as e:
                print(f"❌ Error sending left arm command: {e}")
        
        if self.right_arm is not None:
            try:
                self.right_arm.move_to_pose(
                    joints_positions=np.array(right_joints),
                    gripper_position=right_gripper_continuous
                )
                print(f"🤖 Right arm: {[f'{j:.3f}' for j in right_joints]} | Gripper: {right_gripper_continuous:.1f}")
            except Exception as e:
                print(f"❌ Error sending right arm command: {e}")
    
    def capture_frame(self, frame_idx):
        """Capture and save a frame from the camera"""
        if self.camera is None:
            print("⚠️  No camera available for frame capture")
            return False
        
        try:
            # Get frame from camera
            frame = self.camera.get_frame()
            if frame is None:
                print("⚠️  No frame received from camera")
                return False
            
            # Save frame
            filename = f"frame_{frame_idx:06d}.jpg"
            filepath = os.path.join(self.scene_dir, filename)
            success = cv2.imwrite(filepath, frame)
            
            if success:
                print(f"📸 Captured frame {frame_idx}: {filename}")
                return True
            else:
                print(f"❌ Failed to save frame {frame_idx}")
                return False
                
        except Exception as e:
            print(f"❌ Error capturing frame: {e}")
            return False
    
    def run_control_loop(self):
        """Main control loop"""
        print(f"\n🎮 Starting control loop for {self.scene_name}")
        print("Controls:")
        print("  S - Send next joint command and capture frame")
        print("  B - Go to previous frame")
        print("  R - Reset to first frame")
        print("  [number] - Jump to specific frame (1-{})".format(self.total_frames))
        print("  Q - Quit")
        print()
        
        try:
            while True:
                # Display current status
                print(f"📍 Frame {self.current_frame + 1}/{self.total_frames}")
                
                if self.current_frame >= self.total_frames:
                    print("✅ Reached end of trajectory!")
                    break
                
                # Get joint commands for current frame
                left_cmd, right_cmd = self.get_joint_commands(self.current_frame)
                
                if left_cmd is None:
                    print("❌ No more frames available")
                    break
                
                # Display current joint commands
                left_joints, left_gripper = left_cmd
                right_joints, right_gripper = right_cmd
                
                # Get original gripper values for display
                row = self.df.iloc[self.current_frame]
                left_gripper_orig = row['left_finger_joint']
                right_gripper_orig = row['right_finger_joint']
                
                # Determine binary gripper state for display
                left_binary_state = "CLOSED" if left_gripper_orig >= GRIPPER_CONFIG["gripper_pose_threshold"] else "OPEN"
                right_binary_state = "CLOSED" if right_gripper_orig >= GRIPPER_CONFIG["gripper_pose_threshold"] else "OPEN"
                
                print(f"📋 Left:  {[f'{j:.3f}' for j in left_joints]} | Gripper: {left_gripper_orig:.3f} → {left_binary_state}")
                print(f"📋 Right: {[f'{j:.3f}' for j in right_joints]} | Gripper: {right_gripper_orig:.3f} → {right_binary_state}")
                
                # Wait for user input
                print("Press 'S' to execute command and capture frame...")
                
                # Simple input loop (since we can't use cv2.waitKey in this context)
                while True:
                    user_input = input("Command (S/B/R/[number]/Q): ").strip().upper()
                    
                    if user_input == 'S':
                        # Send joint commands
                        print("🚀 Sending joint commands...")
                        self.send_joint_commands(left_cmd, right_cmd)
                        
                        # Wait a moment for robots to move
                        print("⏳ Waiting for robots to reach position...")
                        time.sleep(0.5)  # Adjust this delay as needed
                        
                        # Capture frame
                        print("📸 Capturing frame...")
                        self.capture_frame(self.current_frame)
                        
                        # Move to next frame
                        self.current_frame += 1
                        break
                        
                    elif user_input == 'B':
                        # Go to previous frame
                        if self.current_frame > 0:
                            self.current_frame -= 1
                            print(f"⬅️  Moved to previous frame: {self.current_frame + 1}")
                        else:
                            print("⚠️  Already at first frame")
                        break
                        
                    elif user_input == 'Q':
                        print("🛑 Quit requested")
                        return
                        
                    elif user_input == 'R':
                        print("🔄 Resetting to first frame")
                        self.current_frame = 0
                        break
                        
                    else:
                        # Check if input is a number for frame navigation
                        try:
                            frame_number = int(user_input)
                            if 1 <= frame_number <= self.total_frames:
                                self.current_frame = frame_number - 1  # Convert to 0-based index
                                print(f"🎯 Jumped to frame {frame_number}")
                                break
                            else:
                                print(f"❌ Frame number must be between 1 and {self.total_frames}")
                        except ValueError:
                            print("❌ Invalid command. Use S (send), B (back), R (reset), [number] (jump), or Q (quit)")
        
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
        
        print(f"\n✅ Control loop completed")
        print(f"📊 Processed {self.current_frame} frames")
        print(f"📁 Frames saved in: {self.scene_dir}")

def main():
    print("=== CSV to Real Robot Controller with Frame Capture ===")
    print(f"CSV file: {CSV_FILE_PATH}")
    print(f"Scene: {SCENE_NAME}")
    print(f"Output: {RECORDED_SCENES_PATH}")
    print()
    
    # Check if CSV file exists
    if not os.path.exists(CSV_FILE_PATH):
        print(f"❌ CSV file not found: {CSV_FILE_PATH}")
        print("Please update CSV_FILE_PATH in the script")
        return
    
    # Create recorded scenes directory
    os.makedirs(RECORDED_SCENES_PATH, exist_ok=True)
    
    # Initialize controller
    controller = CSVRobotController(
        csv_path=CSV_FILE_PATH,
        scene_name=SCENE_NAME,
        recorded_scenes_path=RECORDED_SCENES_PATH
    )
    
    # Run control loop
    controller.run_control_loop()

if __name__ == "__main__":
    main()

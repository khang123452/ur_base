#!/usr/bin/env python3
"""
Echo to ROS2 Joint Commands Publisher
Reads joint angles from Echo device and publishes to ROS2 topics for simulation
Based on csv_to_ros2_publisher.py structure but with real-time Echo data

This version works around ROS2 library compatibility issues by using subprocess
to run ROS2 commands instead of direct rclpy imports.
"""

import subprocess
import json
import time
import argparse
import os
import sys
from echo_teleoperation import Echo
import numpy as np

class EchoJointPublisher:
    def __init__(self):
        """Initialize publisher without direct ROS2 imports"""
        self.joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint", 
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
            "finger_joint",
        ]
        
        # Base poses for left and right arms (from main2.py)
        self.left_base_pose = np.array([3.23574088e-04, -1.57290537e+00, -1.58544141e+00, 3.14212418e+00, -1.57093221e+00, 5.12081207e+02])
        self.right_base_pose = np.array([1.51188497e-03, -1.56197960e+00, 1.58790112e+00, 9.43231583e-03, 1.57371533e+00, 3.14157772e+00])
        
        # Gripper configuration (from main2.py)
        self.gripper_config = {
            "gripper_opened_pose": 0,
            "gripper_closed_pose": 155,
            "gripper_pose_threshold": 150
        }
        
        print('🤖 Echo Joint Publisher initialized')
        print('📡 Will publish to ROS2 topics:')
        print('   - /joint_command_left')
        print('   - /joint_command_right')
        print(f'🔧 Joint names: {self.joint_names}')
        
    def create_joint_state_message(self, joint_positions, timestamp=None):
        """Create a JointState message as JSON"""
        if timestamp is None:
            timestamp = time.time()
            
        msg = {
            "header": {
                "stamp": {
                    "sec": int(timestamp),
                    "nanosec": int((timestamp - int(timestamp)) * 1e9)
                },
                "frame_id": ""
            },
            "name": self.joint_names,
            "position": [float(x) for x in joint_positions],
            "velocity": [0.0] * len(self.joint_names),
            "effort": [0.0] * len(self.joint_names)
        }
        return msg
        
    def publish_joint_state(self, topic, joint_positions):
        """Publish joint state using ros2 topic pub command"""
        try:
            msg = self.create_joint_state_message(joint_positions)
            msg_json = json.dumps(msg)
            
            # Use ros2 topic pub command
            cmd = [
                'ros2', 'topic', 'pub', '--once',
                topic,
                'sensor_msgs/msg/JointState',
                msg_json
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                print(f"⚠️  Failed to publish to {topic}: {result.stderr}")
                return False
            return True
            
        except subprocess.TimeoutExpired:
            print(f"⚠️  Timeout publishing to {topic}")
            return False
        except Exception as e:
            print(f"⚠️  Error publishing to {topic}: {e}")
            return False
        
    def publish_joint_commands(self, left_joints, right_joints):
        """Publish joint commands for both arms"""
        timestamp = time.time()
        
        # Publish left arm
        left_success = self.publish_joint_state('/joint_command_left', left_joints)
        
        # Publish right arm  
        right_success = self.publish_joint_state('/joint_command_right', right_joints)
        
        if left_success and right_success:
            print('📤 Published joint commands:')
            print(f'   Left:  {[f"{j:.3f}" for j in left_joints]}')
            print(f'   Right: {[f"{j:.3f}" for j in right_joints]}')
            return True
        else:
            print('⚠️  Failed to publish some joint commands')
            return False
        
    def process_echo_data(self, data_from_echo):
        """Process Echo device data and convert to joint commands"""
        if data_from_echo is None:
            return False
            
        # Extract data from Echo (same structure as main2.py)
        left_arm_position = data_from_echo[0]  # 6 joint angles for left arm
        left_gripper_position = data_from_echo[2]  # Gripper position for left arm
        right_arm_position = data_from_echo[1]  # 6 joint angles for right arm  
        right_gripper_position = data_from_echo[3]  # Gripper position for right arm
        sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0
        
        # Apply sensitivity scaling (same as main2.py)
        if sensitivity_mode == 0:
            left_arm_new_position = self.left_base_pose + left_arm_position
            right_arm_new_position = self.right_base_pose + right_arm_position
        elif sensitivity_mode == 1:
            left_arm_new_position = self.left_base_pose + left_arm_position / 1.25
            right_arm_new_position = self.right_base_pose + right_arm_position / 1.25
        else:
            left_arm_new_position = self.left_base_pose + left_arm_position / 1.75
            right_arm_new_position = self.right_base_pose + right_arm_position / 1.75
        
        # Apply binary gripper logic (same as main2.py)
        left_gripper_binary = (
            self.gripper_config["gripper_closed_pose"] if left_gripper_position >= self.gripper_config["gripper_pose_threshold"] 
            else self.gripper_config["gripper_opened_pose"]
        )
        right_gripper_binary = (
            self.gripper_config["gripper_closed_pose"] if right_gripper_position >= self.gripper_config["gripper_pose_threshold"] 
            else self.gripper_config["gripper_opened_pose"]
        )
        
        # Combine joint angles with gripper positions
        left_joints = np.concatenate([left_arm_new_position, [left_gripper_binary]])
        right_joints = np.concatenate([right_arm_new_position, [right_gripper_binary]])
        
        # Publish joint commands
        return self.publish_joint_commands(left_joints, right_joints)
        
    def check_ros2_available(self):
        """Check if ROS2 is available and topics exist"""
        try:
            # Check if ros2 command is available
            result = subprocess.run(['ros2', '--help'], capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                print("❌ ROS2 not available. Please source ROS2 setup:")
                print("   source /opt/ros/humble/setup.bash")
                return False
                
            # Check if topics exist
            result = subprocess.run(['ros2', 'topic', 'list'], capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                print("❌ Cannot list ROS2 topics")
                return False
                
            print("✅ ROS2 is available")
            return True
            
        except subprocess.TimeoutExpired:
            print("❌ ROS2 command timeout")
            return False
        except FileNotFoundError:
            print("❌ ROS2 not found. Please install ROS2 Humble")
            return False
        except Exception as e:
            print(f"❌ Error checking ROS2: {e}")
            return False
        
    def run_echo_publisher(self, publish_rate=10.0):
        """Main loop to read from Echo and publish to ROS2"""
        print(f'🔄 Starting Echo publisher at {publish_rate} Hz')
        
        # Check ROS2 availability
        if not self.check_ros2_available():
            return False
        
        # Initialize Echo device
        try:
            device = Echo()
            # Test connection
            test_data = device.read_pose_rad(dof_count=7, read_force_sensor=False)
            if test_data is not None:
                print('✅ Echo device connected successfully!')
            else:
                print('❌ Echo device may not be properly connected')
                return False
        except Exception as e:
            print(f'❌ Error initializing Echo device: {e}')
            return False
        
        # Main publishing loop
        sleep_time = 1.0 / publish_rate
        consecutive_failures = 0
        max_failures = 10
        
        try:
            while True:
                # Read from Echo device
                try:
                    data_from_echo = device.read_pose_rad(dof_count=7, read_force_sensor=False)
                    if data_from_echo is None:
                        consecutive_failures += 1
                        if consecutive_failures >= max_failures:
                            print(f'❌ Echo device not responding after {max_failures} attempts')
                            break
                        print(f'⚠️  No data from Echo device ({consecutive_failures}/{max_failures})')
                        time.sleep(sleep_time)
                        continue
                    else:
                        consecutive_failures = 0  # Reset failure counter on success
                        
                    # Process and publish data
                    success = self.process_echo_data(data_from_echo)
                    if not success:
                        print('⚠️  Failed to process Echo data')
                        
                except Exception as e:
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        print(f'❌ Echo device error after {max_failures} attempts: {e}')
                        break
                    print(f'⚠️  Error reading from Echo device: {e} ({consecutive_failures}/{max_failures})')
                
                # Wait for next iteration
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print('⏹️  Publisher stopped by user')
        except Exception as e:
            print(f'❌ Unexpected error: {e}')
            
        print('✅ Echo publisher completed')
        return True

def main():
    parser = argparse.ArgumentParser(description='Echo to ROS2 Joint Commands Publisher')
    parser.add_argument('--rate', type=float, default=10.0,
                        help='Publishing rate in Hz (default: 10.0)')
    
    args = parser.parse_args()
    
    print("=== Echo to ROS2 Joint Commands Publisher ===")
    print(f"Publishing rate: {args.rate} Hz")
    print()
    
    # Initialize publisher
    publisher = EchoJointPublisher()
    
    # Run Echo publisher
    success = publisher.run_echo_publisher(publish_rate=args.rate)
    
    if success:
        print("✅ Echo publisher completed successfully!")
    else:
        print("❌ Echo publisher failed!")

if __name__ == "__main__":
    main()
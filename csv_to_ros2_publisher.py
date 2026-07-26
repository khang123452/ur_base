#!/usr/bin/env python3
"""
CSV to ROS2 Joint Commands Publisher
Reads CSV file with joint predictions and publishes to ROS2 topics for simulation
Based on TestROS2Bridge structure
"""

import pandas as pd
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import numpy as np
import argparse
import time
import os

class JointCommandPublisher(Node):
    def __init__(self):
        """Initialize ROS2 node and publishers"""
        super().__init__('manip_controller')
        
        # Publishers for left and right arm joint commands
        self.left_pub = self.create_publisher(JointState, 'joint_command_left', 10)
        self.right_pub = self.create_publisher(JointState, 'joint_command_right', 10)
        
        # Joint names (same as TestROS2Bridge)
        self.joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
            "finger_joint",
        ]
        
        # Create JointState messages
        self.left_joint_state = JointState()
        self.right_joint_state = JointState()
        
        self.left_joint_state.name = self.joint_names
        self.right_joint_state.name = self.joint_names
        
        # Initialize positions
        self.left_joint_state.position = [0.0] * len(self.joint_names)
        self.right_joint_state.position = [0.0] * len(self.joint_names)
        
        self.get_logger().info('🤖 Joint Command Publisher initialized')
        self.get_logger().info('📡 Publishing to topics:')
        self.get_logger().info('   - /joint_command_left')
        self.get_logger().info('   - /joint_command_right')
        self.get_logger().info(f'🔧 Joint names: {self.joint_names}')
        
    def publish_joint_commands(self, left_joints, right_joints):
        """Publish joint commands for both arms (same format as TestROS2Bridge)"""
        # Set timestamp
        self.left_joint_state.header.stamp = self.get_clock().now().to_msg()
        self.right_joint_state.header.stamp = self.get_clock().now().to_msg()
        
        # Set joint positions
        self.left_joint_state.position = [float(x) for x in left_joints]
        self.right_joint_state.position = [float(x) for x in right_joints]
        
        # Publish commands
        self.left_pub.publish(self.left_joint_state)
        self.right_pub.publish(self.right_joint_state)
        
        self.get_logger().info('📤 Published joint commands:')
        self.get_logger().info(f'   Left:  {[f"{j:.3f}" for j in left_joints]}')
        self.get_logger().info(f'   Right: {[f"{j:.3f}" for j in right_joints]}')
        
    def process_csv_file(self, csv_file, playback_rate=1.0, loop=True):
        """Process CSV file and publish joint commands"""
        self.get_logger().info(f'📊 Processing CSV file: {csv_file}')
        
        # Read CSV file
        df = pd.read_csv(csv_file)
        self.get_logger().info(f'📈 Loaded {len(df)} frames')
        
        # Check required columns
        required_cols = []
        for arm in ['left', 'right']:
            for joint in self.joint_names:
                required_cols.append(f'{arm}_{joint}')
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            self.get_logger().error(f'❌ Missing columns: {missing_cols}')
            return False
            
        self.get_logger().info('✅ All required columns found')
        
        # Process frames
        frame_count = 0
        total_frames = len(df)
        
        try:
            while rclpy.ok():
                for idx, row in df.iterrows():
                    if not rclpy.ok():
                        break
                        
                    frame_count += 1
                    self.get_logger().info(f'🎬 Frame {frame_count}/{total_frames}')
                    
                    # Extract joint values for both arms
                    left_joints = []
                    right_joints = []
                    
                    for joint_name in self.joint_names:
                        left_joints.append(row[f'left_{joint_name}'])
                        right_joints.append(row[f'right_{joint_name}'])
                    
                    # Publish joint commands
                    self.publish_joint_commands(left_joints, right_joints)
                    
                    # Wait for next frame (adjust playback rate)
                    if playback_rate > 0:
                        sleep_time = 1.0 / playback_rate
                        time.sleep(sleep_time)
                    
                if not loop:
                    break
                    
                self.get_logger().info('🔄 Reached end of sequence, looping...')
                frame_count = 0
                
        except KeyboardInterrupt:
            self.get_logger().info('⏹️  Playback stopped by user')
        except Exception as e:
            self.get_logger().error(f'❌ Error: {e}')
            
        self.get_logger().info('✅ Playback completed')
        return True

def main():
    parser = argparse.ArgumentParser(description='CSV to ROS2 Joint Commands Publisher')
    parser.add_argument('--csv-file', type=str, required=True,
                        help='CSV file with joint predictions')
    parser.add_argument('--rate', type=float, default=1.0,
                        help='Playback rate in Hz (default: 1.0)')
    parser.add_argument('--no-loop', action='store_true',
                        help='Don\'t loop playback')
    
    args = parser.parse_args()
    
    print("=== CSV to ROS2 Joint Commands Publisher ===")
    print(f"CSV file: {args.csv_file}")
    print(f"Playback rate: {args.rate} Hz")
    print(f"Loop: {not args.no_loop}")
    print()
    
    # Check CSV file
    if not os.path.exists(args.csv_file):
        print(f"❌ CSV file not found: {args.csv_file}")
        return
    
    # Initialize ROS2
    rclpy.init()
    
    # Initialize publisher
    publisher = JointCommandPublisher()
    
    # Wait for ROS2 to be ready
    print("⏳ Waiting for ROS2 to be ready...")
    time.sleep(2)
    
    # Process CSV file
    success = publisher.process_csv_file(
        args.csv_file, 
        playback_rate=args.rate,
        loop=not args.no_loop
    )
    
    # Cleanup
    publisher.destroy_node()
    rclpy.shutdown()
    
    if success:
        print("✅ CSV processing completed successfully!")
    else:
        print("❌ CSV processing failed!")

if __name__ == "__main__":
    main()

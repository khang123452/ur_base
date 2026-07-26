#!/usr/bin/env python3
"""
Simple ROS2 Joint State Subscriber for testing
Listens to the joint command topics published by echo_to_ros2_publisher.py
"""

import subprocess
import json
import time
import sys

def listen_to_topic(topic_name):
    """Listen to a ROS2 topic and print received messages"""
    print(f"🎧 Listening to {topic_name}...")
    
    try:
        # Use ros2 topic echo command
        cmd = ['ros2', 'topic', 'echo', topic_name, 'sensor_msgs/msg/JointState']
        
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        while True:
            line = process.stdout.readline()
            if not line:
                break
            print(f"📥 {topic_name}: {line.strip()}")
            
    except KeyboardInterrupt:
        print(f"\n⏹️  Stopped listening to {topic_name}")
        process.terminate()
    except Exception as e:
        print(f"❌ Error listening to {topic_name}: {e}")

def main():
    print("=== ROS2 Joint State Subscriber ===")
    print("Listening to joint command topics...")
    print("Press Ctrl+C to stop")
    print()
    
    # Check if ROS2 is available
    try:
        result = subprocess.run(['ros2', '--help'], capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            print("❌ ROS2 not available. Please source ROS2 setup:")
            print("   source /opt/ros/humble/setup.bash")
            return
    except Exception as e:
        print(f"❌ Error checking ROS2: {e}")
        return
    
    # Listen to both topics
    try:
        # Start listening to left arm topic
        left_cmd = ['ros2', 'topic', 'echo', '/joint_command_left', 'sensor_msgs/msg/JointState']
        left_process = subprocess.Popen(left_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        # Start listening to right arm topic  
        right_cmd = ['ros2', 'topic', 'echo', '/joint_command_right', 'sensor_msgs/msg/JointState']
        right_process = subprocess.Popen(right_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        print("🎧 Listening to both topics...")
        
        while True:
            # Check left topic
            left_line = left_process.stdout.readline()
            if left_line:
                print(f"📥 LEFT:  {left_line.strip()}")
            
            # Check right topic
            right_line = right_process.stdout.readline()
            if right_line:
                print(f"📥 RIGHT: {right_line.strip()}")
            
            time.sleep(0.01)  # Small delay to prevent busy waiting
            
    except KeyboardInterrupt:
        print("\n⏹️  Stopped listening")
        left_process.terminate()
        right_process.terminate()
    except Exception as e:
        print(f"❌ Error: {e}")
        left_process.terminate()
        right_process.terminate()

if __name__ == "__main__":
    main()


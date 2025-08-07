#!/usr/bin/env python3
"""
Demonstration script for joint coordinate calculation.
This script shows how to use the system with sample joint angles.
"""

import numpy as np
import json
from echo_main_lerobot import calculate_joint_pixel_coordinates

def demo_joint_coordinates():
    """Demonstrate joint coordinate calculation with different robot poses."""
    
    print("=== Joint Coordinate Calculation Demo ===\n")
    
    # Sample 1: Home position
    print("1. Home Position")
    left_joints_home = np.array([0.0, -1.57, 0.0, -1.57, 0.0, 0.0])
    right_joints_home = np.array([0.0, -1.57, 0.0, -1.57, 0.0, 0.0])
    left_gripper_home = 128
    right_gripper_home = 128
    
    coords_home = calculate_joint_pixel_coordinates(
        left_joints_home, right_joints_home,
        left_gripper_home, right_gripper_home
    )
    
    print("Left arm joint coordinates:")
    for joint_name, coords in coords_home['left_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    print("\nRight arm joint coordinates:")
    for joint_name, coords in coords_home['right_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    # Sample 2: Extended position
    print("\n2. Extended Position")
    left_joints_extended = np.array([0.0, -1.0, -1.0, -1.57, 0.0, 0.0])
    right_joints_extended = np.array([0.0, -1.0, -1.0, -1.57, 0.0, 0.0])
    left_gripper_extended = 50  # Open gripper
    right_gripper_extended = 200  # Closed gripper
    
    coords_extended = calculate_joint_pixel_coordinates(
        left_joints_extended, right_joints_extended,
        left_gripper_extended, right_gripper_extended
    )
    
    print("Left arm joint coordinates:")
    for joint_name, coords in coords_extended['left_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    print("\nRight arm joint coordinates:")
    for joint_name, coords in coords_extended['right_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    # Sample 3: Reaching position
    print("\n3. Reaching Position")
    left_joints_reach = np.array([0.5, -0.8, -1.2, -1.57, 0.3, 0.0])
    right_joints_reach = np.array([-0.5, -0.8, -1.2, -1.57, -0.3, 0.0])
    left_gripper_reach = 100
    right_gripper_reach = 150
    
    coords_reach = calculate_joint_pixel_coordinates(
        left_joints_reach, right_joints_reach,
        left_gripper_reach, right_gripper_reach
    )
    
    print("Left arm joint coordinates:")
    for joint_name, coords in coords_reach['left_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    print("\nRight arm joint coordinates:")
    for joint_name, coords in coords_reach['right_arm'].items():
        if joint_name.startswith('joint_'):
            print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f})")
    
    # Save sample data
    print("\n4. Saving Sample Data")
    sample_data = {
        "home_position": coords_home,
        "extended_position": coords_extended,
        "reaching_position": coords_reach
    }
    
    with open("sample_joint_coordinates.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    print("Sample data saved to 'sample_joint_coordinates.json'")
    
    # Show coordinate differences
    print("\n5. Coordinate Analysis")
    
    # Compare home vs extended for left arm joint 5 (end effector)
    home_joint5 = coords_home['left_arm']['joint_5']
    extended_joint5 = coords_extended['left_arm']['joint_5']
    
    print(f"Left arm joint 5 movement:")
    print(f"  Home: ({home_joint5[0]:.1f}, {home_joint5[1]:.1f})")
    print(f"  Extended: ({extended_joint5[0]:.1f}, {extended_joint5[1]:.1f})")
    print(f"  Difference: ({extended_joint5[0] - home_joint5[0]:.1f}, {extended_joint5[1] - home_joint5[1]:.1f})")
    
    # Show gripper state differences
    print(f"\nGripper states:")
    print(f"  Left gripper home: {coords_home['left_arm'].get('gripper_left_finger', 'N/A')}")
    print(f"  Left gripper extended: {coords_extended['left_arm'].get('gripper_left_finger', 'N/A')}")
    print(f"  Right gripper home: {coords_home['right_arm'].get('gripper_left_finger', 'N/A')}")
    print(f"  Right gripper extended: {coords_extended['right_arm'].get('gripper_left_finger', 'N/A')}")

def demo_coordinate_validation():
    """Demonstrate coordinate validation and bounds checking."""
    
    print("\n=== Coordinate Validation Demo ===\n")
    
    # Test with extreme joint angles
    print("Testing with extreme joint angles...")
    
    extreme_joints = np.array([3.14, 3.14, 3.14, 3.14, 3.14, 3.14])  # Max angles
    
    coords_extreme = calculate_joint_pixel_coordinates(
        extreme_joints, extreme_joints,
        0, 255  # Min and max gripper positions
    )
    
    print("Extreme position coordinates:")
    for robot_name, robot_data in coords_extreme.items():
        print(f"\n{robot_name}:")
        for joint_name, coords in robot_data.items():
            if joint_name.startswith('joint_'):
                # Check if coordinates are within reasonable bounds
                in_bounds = -1000 <= coords[0] <= 3000 and -1000 <= coords[1] <= 2000
                status = "✓" if in_bounds else "✗"
                print(f"  {joint_name}: ({coords[0]:.1f}, {coords[1]:.1f}) {status}")

if __name__ == "__main__":
    demo_joint_coordinates()
    demo_coordinate_validation()
    print("\n=== Demo Complete ===") 
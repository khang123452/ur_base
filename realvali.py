import numpy as np
import pandas as pd
import time
import sys
import termios
import tty
from ur_rtde import UR3Teleop

def getch():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch

# Load the parquet file
parquet_path = '/media/isr-lab-4/Main/kngn_ws/Echo-Yolo/bimanual_data/data/chunk-000/episode_000010.parquet'
df = pd.read_parquet(parquet_path)
print(f"Loaded {len(df)} steps from {parquet_path}")

# Robot configurations
left_ip = "192.168.88.40"
right_ip = "192.168.88.56"
binary_gripper_pose = True
gripper_config = {"gripper_opened_pose": 5, "gripper_closed_pose": 185, "gripper_pose_threshold": 150}
left_base_pose = np.array([1.127e-03, -1.5973, -1.5966, 3.1369, -1.5752, -3.0376])
right_base_pose = np.array([1.427e-03, -1.5621,  1.5880, 0.00954, 1.5737, -3.0957])

print("Initializing robots...")
left_arm = None
right_arm = None
try:
    left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200,
                         binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
    print("Left arm initialized successfully")
except Exception as e:
    print(f"Left arm init failed: {e}")

try:
    right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200,
                          binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
    print("Right arm initialized successfully")
except Exception as e:
    print(f"Right arm init failed: {e}")

if left_arm is None and right_arm is None:
    print("No robots initialized. Exiting.")
    exit(1)

# Replay the states
print("Starting validation replay... Press [space] to advance to next step, 'q' to quit.")
for i, row in df.iterrows():
    state = row['observation.state']
    left_joints = state[0:6]
    left_gripper = state[6]
    right_joints = state[7:13]
    right_gripper = state[13]

    print(f"Step {i+1}/{len(df)}: Left joints {left_joints}, gripper {left_gripper}; Right joints {right_joints}, gripper {right_gripper}")
    print("Press [space] to execute this step, 'q' to quit...")

    while True:
        ch = getch()
        if ch == ' ':
            break
        elif ch == 'q':
            print("Quitting replay.")
            sys.exit(0)

    if left_arm is not None:
        left_arm.move_to_pose(joints_positions=left_joints, gripper_position=left_gripper)
    if right_arm is not None:
        right_arm.move_to_pose(joints_positions=right_joints, gripper_position=right_gripper)

    print(f"Executed step {i+1}")

print("Validation replay completed.")
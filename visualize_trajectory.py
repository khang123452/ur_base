#!/usr/bin/env python3
"""
Script to visualize the smoothed trajectory around the constraint frame.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def visualize_trajectory_smoothing(csv_file, target_frame=22, target_pose=None):
    """
    Visualize the smoothed trajectory around the target frame.
    """
    
    # Read the CSV file
    df = pd.read_csv(csv_file)
    
    # Define right gripper joint columns
    right_joint_cols = [
        'right_shoulder_pan_joint',
        'right_shoulder_lift_joint', 
        'right_elbow_joint',
        'right_wrist_1_joint',
        'right_wrist_2_joint',
        'right_wrist_3_joint'
    ]
    
    # Get frame numbers
    frames = df['frame_number'].values
    
    # Find the target frame index
    target_idx = np.where(frames == target_frame)[0][0]
    
    # Create subplots for each joint
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Smoothed Right Gripper Trajectory (Constraint at Frame {target_frame})', fontsize=16)
    
    axes = axes.flatten()
    
    for i, col in enumerate(right_joint_cols):
        joint_values = df[col].values
        
        # Plot the trajectory
        axes[i].plot(frames, joint_values, 'b-', linewidth=2, label='Smoothed trajectory')
        
        # Highlight the constraint frame
        axes[i].axvline(x=target_frame, color='r', linestyle='--', alpha=0.7, label=f'Constraint frame {target_frame}')
        axes[i].plot(target_frame, joint_values[target_idx], 'ro', markersize=8, label='Constraint point')
        
        # Add target pose value if provided
        if target_pose is not None:
            axes[i].plot(target_frame, target_pose[i], 'go', markersize=8, label='Target pose')
        
        axes[i].set_title(col.replace('_', ' ').title())
        axes[i].set_xlabel('Frame Number')
        axes[i].set_ylabel('Joint Value (rad)')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
        
        # Zoom in around the constraint frame
        axes[i].set_xlim(target_frame - 5, target_frame + 5)
    
    plt.tight_layout()
    plt.savefig('trajectory_smoothing_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved as 'trajectory_smoothing_visualization.png'")
    
    # Print constraint verification
    print(f"\nConstraint Verification for Frame {target_frame}:")
    print("Target pose:", target_pose)
    print("Actual pose:", [df.loc[target_idx, col] for col in right_joint_cols])
    
    # Check if constraint is satisfied
    if target_pose is not None:
        tolerance = 1e-6
        constraint_satisfied = all(abs(df.loc[target_idx, col] - target_pose[i]) < tolerance 
                                 for i, col in enumerate(right_joint_cols))
        print(f"Constraint satisfied: {constraint_satisfied}")

if __name__ == "__main__":
    csv_file = "deployment/polished_traj/scene_033.csv"
    target_frame = 22
    target_pose = [-0.01014978, -0.98333866, 1.66980314, -0.35682613, 1.57438755, -3.14200336]
    
    visualize_trajectory_smoothing(csv_file, target_frame, target_pose)

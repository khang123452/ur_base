#!/usr/bin/env python3
"""
Script to visualize the smooth trajectory with constraint at frame 22.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def visualize_smooth_constraint(csv_file, constraint_frame=22, constraint_pose=None):
    """
    Visualize the smooth trajectory with constraint.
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
    
    # Find the constraint frame index
    constraint_idx = np.where(frames == constraint_frame)[0][0]
    
    # Create subplots for each joint
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Smooth Right Gripper Trajectory (Constraint at Frame {constraint_frame})', fontsize=16)
    
    axes = axes.flatten()
    
    for i, col in enumerate(right_joint_cols):
        joint_values = df[col].values
        
        # Plot the entire trajectory
        axes[i].plot(frames, joint_values, 'b-', linewidth=2, label='Smooth trajectory')
        
        # Highlight the constraint frame
        axes[i].axvline(x=constraint_frame, color='r', linestyle='--', alpha=0.7, label=f'Constraint frame {constraint_frame}')
        axes[i].plot(constraint_frame, joint_values[constraint_idx], 'ro', markersize=8, label='Constraint point')
        
        # Add constraint pose value if provided
        if constraint_pose is not None:
            axes[i].plot(constraint_frame, constraint_pose[i], 'go', markersize=8, label='Target pose')
        
        axes[i].set_title(col.replace('_', ' ').title())
        axes[i].set_xlabel('Frame Number')
        axes[i].set_ylabel('Joint Value (rad)')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
        
        # Show the entire trajectory
        axes[i].set_xlim(0, len(frames)-1)
    
    plt.tight_layout()
    plt.savefig('smooth_trajectory_constraint_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved as 'smooth_trajectory_constraint_visualization.png'")
    
    # Print constraint verification
    print(f"\nConstraint Verification for Frame {constraint_frame}:")
    print("Target pose:", constraint_pose)
    print("Actual pose:", [df.loc[constraint_idx, col] for col in right_joint_cols])
    
    # Check if constraint is satisfied
    if constraint_pose is not None:
        tolerance = 1e-6
        constraint_satisfied = all(abs(df.loc[constraint_idx, col] - constraint_pose[i]) < tolerance 
                                 for i, col in enumerate(right_joint_cols))
        print(f"Constraint satisfied: {constraint_satisfied}")
    
    # Show some values around the constraint
    print(f"\nValues around constraint point (frames {constraint_frame-2} to {constraint_frame+2}):")
    for frame_offset in range(-2, 3):
        frame_num = constraint_frame + frame_offset
        if 0 <= frame_num < len(frames):
            idx = np.where(frames == frame_num)[0][0]
            print(f"Frame {frame_num}: {[df.loc[idx, col] for col in right_joint_cols]}")

if __name__ == "__main__":
    csv_file = "deployment/polished_traj/scene_033.csv"
    constraint_frame = 22
    constraint_pose = [-0.01014978, -0.98333866, 1.66980314, -0.35682613, 1.57438755, -3.14200336]
    
    visualize_smooth_constraint(csv_file, constraint_frame, constraint_pose)

#!/usr/bin/env python3
"""
Script to smooth entire trajectory while ensuring it passes through exact pose at frame 22.
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import argparse
import os

def smooth_trajectory_with_constraint(csv_file, constraint_frame=22, constraint_pose=None, output_file=None):
    """
    Smooth entire trajectory while ensuring it passes through exact pose at constraint frame.
    
    Args:
        csv_file: Path to the CSV trajectory file
        constraint_frame: Frame number where exact pose must be preserved
        constraint_pose: The exact pose that must be preserved at constraint_frame
        output_file: Output file path (if None, overwrites input file)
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
    constraint_idx = np.where(frames == constraint_frame)[0]
    if len(constraint_idx) == 0:
        raise ValueError(f"Constraint frame {constraint_frame} not found in trajectory")
    constraint_idx = constraint_idx[0]
    
    # Set the constraint pose at the constraint frame
    if constraint_pose is not None:
        for i, col in enumerate(right_joint_cols):
            df.loc[constraint_idx, col] = constraint_pose[i]
    
    # Smooth each right gripper joint separately
    for col in right_joint_cols:
        joint_values = df[col].values
        
        # Create interpolation function for the entire trajectory
        interp_func = interp1d(frames, joint_values, kind='cubic', 
                              bounds_error=False, fill_value='extrapolate')
        
        # Generate smooth trajectory for all frames
        smooth_values = interp_func(frames)
        
        # Apply Savitzky-Golay filter for additional smoothing
        window_length = min(11, len(frames) if len(frames) % 2 == 1 else len(frames) - 1)
        if window_length >= 3:
            smooth_values = savgol_filter(smooth_values, window_length, 3)
        
        # Ensure the constraint frame has the exact pose
        if constraint_pose is not None:
            smooth_values[constraint_idx] = constraint_pose[right_joint_cols.index(col)]
        
        # Update the dataframe
        df[col] = smooth_values
    
    # Save the smoothed trajectory
    if output_file is None:
        output_file = csv_file
    
    df.to_csv(output_file, index=False)
    print(f"Smoothed trajectory with constraint saved to: {output_file}")
    print(f"Constraint frame {constraint_frame} preserved with exact pose")
    print(f"All other frames smoothed for better trajectory")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Smooth trajectory with constraint')
    parser.add_argument('csv_file', help='Path to CSV trajectory file')
    parser.add_argument('--constraint-frame', type=int, default=22, 
                       help='Frame number where exact pose must be preserved')
    parser.add_argument('--constraint-pose', nargs=6, type=float, 
                       help='Exact pose values for right gripper joints')
    parser.add_argument('--output', help='Output file path (default: overwrite input)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.csv_file):
        print(f"Error: File {args.csv_file} not found")
        return
    
    try:
        smooth_trajectory_with_constraint(
            args.csv_file, 
            args.constraint_frame, 
            args.constraint_pose, 
            args.output
        )
        print("Trajectory smoothing with constraint completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

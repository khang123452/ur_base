#!/usr/bin/env python3
"""
Script to smooth trajectory while ensuring it passes through a specific pose at frame 22.
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import argparse
import os

def smooth_trajectory_with_constraint(csv_file, target_frame=22, target_pose=None, output_file=None):
    """
    Smooth trajectory while ensuring it passes through the exact pose at the target frame.
    
    Args:
        csv_file: Path to the CSV trajectory file
        target_frame: Frame number where the exact pose must be preserved
        target_pose: The exact pose that must be preserved at target_frame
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
    
    # Find the target frame index
    target_idx = np.where(frames == target_frame)[0]
    if len(target_idx) == 0:
        raise ValueError(f"Target frame {target_frame} not found in trajectory")
    target_idx = target_idx[0]
    
    # If target_pose is provided, set it at the target frame
    if target_pose is not None:
        for i, col in enumerate(right_joint_cols):
            df.loc[target_idx, col] = target_pose[i]
    
    # Smooth each right gripper joint separately
    for col in right_joint_cols:
        joint_values = df[col].values
        
        # Create interpolation function
        # Use cubic spline interpolation for smooth curves
        interp_func = interp1d(frames, joint_values, kind='cubic', 
                              bounds_error=False, fill_value='extrapolate')
        
        # Generate smooth trajectory
        smooth_values = interp_func(frames)
        
        # Apply Savitzky-Golay filter for additional smoothing
        # Use window length that's odd and less than the number of points
        window_length = min(11, len(frames) if len(frames) % 2 == 1 else len(frames) - 1)
        if window_length >= 3:
            smooth_values = savgol_filter(smooth_values, window_length, 3)
        
        # Ensure the target frame has the exact pose
        if target_pose is not None:
            smooth_values[target_idx] = target_pose[right_joint_cols.index(col)]
        
        # Update the dataframe
        df[col] = smooth_values
    
    # Save the smoothed trajectory
    if output_file is None:
        output_file = csv_file
    
    df.to_csv(output_file, index=False)
    print(f"Smoothed trajectory saved to: {output_file}")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Smooth trajectory with constraint')
    parser.add_argument('csv_file', help='Path to CSV trajectory file')
    parser.add_argument('--target-frame', type=int, default=22, 
                       help='Frame number where exact pose must be preserved')
    parser.add_argument('--target-pose', nargs=6, type=float, 
                       help='Exact pose values for right gripper joints')
    parser.add_argument('--output', help='Output file path (default: overwrite input)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.csv_file):
        print(f"Error: File {args.csv_file} not found")
        return
    
    try:
        smooth_trajectory_with_constraint(
            args.csv_file, 
            args.target_frame, 
            args.target_pose, 
            args.output
        )
        print("Trajectory smoothing completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

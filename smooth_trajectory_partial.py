#!/usr/bin/env python3
"""
Script to smooth trajectory from frame 0 to frame 22 while preserving original values from frame 23 onwards.
"""

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
import argparse
import os

def smooth_trajectory_partial(csv_file, target_frame=22, target_pose=None, output_file=None):
    """
    Smooth trajectory from frame 0 to target_frame while preserving original values after target_frame.
    
    Args:
        csv_file: Path to the CSV trajectory file
        target_frame: Frame number where smoothing ends and original values are preserved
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
    
    # Store original values from frame 23 onwards
    original_values_after_target = {}
    for col in right_joint_cols:
        original_values_after_target[col] = df[col].values[target_idx+1:].copy()
    
    # If target_pose is provided, set it at the target frame
    if target_pose is not None:
        for i, col in enumerate(right_joint_cols):
            df.loc[target_idx, col] = target_pose[i]
    
    # Smooth each right gripper joint separately, but only for frames 0 to target_frame
    for col in right_joint_cols:
        # Get values for frames 0 to target_frame (inclusive)
        frames_to_smooth = frames[:target_idx+1]
        joint_values_to_smooth = df[col].values[:target_idx+1]
        
        # Create interpolation function for the first part
        interp_func = interp1d(frames_to_smooth, joint_values_to_smooth, kind='cubic', 
                              bounds_error=False, fill_value='extrapolate')
        
        # Generate smooth trajectory for frames 0 to target_frame
        smooth_values = interp_func(frames_to_smooth)
        
        # Apply Savitzky-Golay filter for additional smoothing
        window_length = min(11, len(frames_to_smooth) if len(frames_to_smooth) % 2 == 1 else len(frames_to_smooth) - 1)
        if window_length >= 3:
            smooth_values = savgol_filter(smooth_values, window_length, 3)
        
        # Ensure the target frame has the exact pose
        if target_pose is not None:
            smooth_values[-1] = target_pose[right_joint_cols.index(col)]
        
        # Update only the first part of the dataframe (frames 0 to target_frame)
        df.loc[:target_idx, col] = smooth_values
        
        # Restore original values from frame 23 onwards
        df.loc[target_idx+1:, col] = original_values_after_target[col]
    
    # Save the smoothed trajectory
    if output_file is None:
        output_file = csv_file
    
    df.to_csv(output_file, index=False)
    print(f"Partially smoothed trajectory saved to: {output_file}")
    print(f"Smoothed frames: 0 to {target_frame}")
    print(f"Preserved original values from frame {target_frame+1} onwards")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Smooth trajectory partially with constraint')
    parser.add_argument('csv_file', help='Path to CSV trajectory file')
    parser.add_argument('--target-frame', type=int, default=22, 
                       help='Frame number where smoothing ends and original values are preserved')
    parser.add_argument('--target-pose', nargs=6, type=float, 
                       help='Exact pose values for right gripper joints')
    parser.add_argument('--output', help='Output file path (default: overwrite input)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.csv_file):
        print(f"Error: File {args.csv_file} not found")
        return
    
    try:
        smooth_trajectory_partial(
            args.csv_file, 
            args.target_frame, 
            args.target_pose, 
            args.output
        )
        print("Partial trajectory smoothing completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

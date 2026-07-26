#!/usr/bin/env python3
"""
Trajectory Normalization and Smoothing Tool
Reads CSV trajectory files, normalizes joint angles, and applies smoothing
"""

import os
import pandas as pd
import numpy as np
import glob
from scipy import interpolate
from scipy.signal import savgol_filter
import argparse

# =============================================================================
# CONFIGURATION
# =============================================================================

# Input and output directories
TRAJECTORIES_DIR = "deployment/trajectories"
NORM_TRAJ_DIR = "deployment/norm_traj"
SMOOTH_TRAJ_DIR = "deployment/smooth_traj"

# Normalization parameters
UNWRAP_FACTOR = 81  # Factor for unwrapping joint angles (81 * 2π)

# Smoothing parameters
SMOOTH_WINDOW_LENGTH = 5  # Must be odd number
SMOOTH_POLYORDER = 2      # Must be less than window_length

# =============================================================================

class TrajectoryProcessor:
    def __init__(self, trajectories_dir, norm_dir, smooth_dir, unwrap_factor=UNWRAP_FACTOR, smooth_window=SMOOTH_WINDOW_LENGTH, smooth_poly=SMOOTH_POLYORDER):
        """Initialize trajectory processor"""
        self.trajectories_dir = trajectories_dir
        self.norm_dir = norm_dir
        self.smooth_dir = smooth_dir
        self.unwrap_factor = unwrap_factor
        self.smooth_window_length = smooth_window
        self.smooth_polyorder = smooth_poly
        
        # Create output directories
        os.makedirs(norm_dir, exist_ok=True)
        os.makedirs(smooth_dir, exist_ok=True)
        
        print(f"📁 Input directory: {trajectories_dir}")
        print(f"📁 Normalized output: {norm_dir}")
        print(f"📁 Smoothed output: {smooth_dir}")
    
    def normalize_joint_angles(self, joints_array):
        """Normalize joint angles by unwrapping the last joint"""
        normalized = joints_array.copy()
        
        # Apply unwrapping to the last joint (wrist_3_joint) for both arms
        # Left arm last joint (index 5)
        normalized[:, 5] = joints_array[:, 5] - (self.unwrap_factor * 2 * np.pi)
        
        # Right arm last joint (index 11, which is 6 + 5)
        normalized[:, 11] = joints_array[:, 11] - (self.unwrap_factor * 2 * np.pi)
        
        # Clamp all joints to reasonable UR3 limits (-π to π)
        normalized = np.clip(normalized, -np.pi, np.pi)
        
        return normalized
    
    def smooth_trajectory(self, joints_array):
        """Apply Savitzky-Golay smoothing to joint trajectories"""
        smoothed = joints_array.copy()
        
        # Apply smoothing to each joint separately
        for joint_idx in range(joints_array.shape[1]):
            joint_trajectory = joints_array[:, joint_idx]
            
            # Apply Savitzky-Golay filter
            smoothed[:, joint_idx] = savgol_filter(
                joint_trajectory, 
                window_length=self.smooth_window_length, 
                polyorder=self.smooth_polyorder
            )
        
        return smoothed
    
    def process_csv_file(self, csv_path):
        """Process a single CSV trajectory file"""
        filename = os.path.basename(csv_path)
        print(f"\n📊 Processing: {filename}")
        
        # Read CSV file
        df = pd.read_csv(csv_path)
        print(f"   📈 Loaded {len(df)} frames")
        
        # Extract joint columns (6 joints per arm)
        joint_columns = [
            'left_shoulder_pan_joint', 'left_shoulder_lift_joint', 'left_elbow_joint',
            'left_wrist_1_joint', 'left_wrist_2_joint', 'left_wrist_3_joint',
            'right_shoulder_pan_joint', 'right_shoulder_lift_joint', 'right_elbow_joint',
            'right_wrist_1_joint', 'right_wrist_2_joint', 'right_wrist_3_joint'
        ]
        
        # Check if all required columns exist
        missing_cols = [col for col in joint_columns if col not in df.columns]
        if missing_cols:
            print(f"   ❌ Missing columns: {missing_cols}")
            return False
        
        # Extract joint data
        joints_array = df[joint_columns].values
        print(f"   🔧 Joint data shape: {joints_array.shape}")
        
        # Show original values for first frame
        print(f"   📋 Original first frame:")
        print(f"      Left wrist_3:  {joints_array[0, 5]:.3f}")
        print(f"      Right wrist_3: {joints_array[0, 11]:.3f}")
        
        # Normalize joint angles
        normalized_joints = self.normalize_joint_angles(joints_array)
        print(f"   🔧 Normalized first frame:")
        print(f"      Left wrist_3:  {normalized_joints[0, 5]:.3f}")
        print(f"      Right wrist_3: {normalized_joints[0, 11]:.3f}")
        
        # Create normalized dataframe
        norm_df = df.copy()
        norm_df[joint_columns] = normalized_joints
        
        # Save normalized trajectory
        norm_output_path = os.path.join(self.norm_dir, filename)
        norm_df.to_csv(norm_output_path, index=False)
        print(f"   💾 Saved normalized: {norm_output_path}")
        
        # Apply smoothing
        smoothed_joints = self.smooth_trajectory(normalized_joints)
        print(f"   🌊 Applied smoothing (window={self.smooth_window_length}, poly={self.smooth_polyorder})")
        
        # Create smoothed dataframe
        smooth_df = df.copy()
        smooth_df[joint_columns] = smoothed_joints
        
        # Save smoothed trajectory
        smooth_output_path = os.path.join(self.smooth_dir, filename)
        smooth_df.to_csv(smooth_output_path, index=False)
        print(f"   💾 Saved smoothed: {smooth_output_path}")
        
        return True
    
    def get_unprocessed_files(self, force_reprocess=False):
        """Get list of files that haven't been processed yet"""
        # Find all CSV files
        csv_pattern = os.path.join(self.trajectories_dir, "*.csv")
        csv_files = glob.glob(csv_pattern)
        
        if not csv_files:
            print(f"❌ No CSV files found in {self.trajectories_dir}")
            return []
        
        unprocessed_files = []
        
        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            norm_path = os.path.join(self.norm_dir, filename)
            smooth_path = os.path.join(self.smooth_dir, filename)
            
            # Check if both normalized and smoothed versions exist
            norm_exists = os.path.exists(norm_path)
            smooth_exists = os.path.exists(smooth_path)
            
            if force_reprocess or not (norm_exists and smooth_exists):
                unprocessed_files.append(csv_file)
                status = "🆕 NEW" if not (norm_exists and smooth_exists) else "🔄 REPROCESS"
                print(f"   {status}: {filename}")
            else:
                print(f"   ✅ SKIPPED: {filename} (already processed)")
        
        return unprocessed_files
    
    def process_all_trajectories(self, force_reprocess=False):
        """Process all CSV files in the trajectories directory"""
        # Find all CSV files
        csv_pattern = os.path.join(self.trajectories_dir, "*.csv")
        csv_files = glob.glob(csv_pattern)
        
        if not csv_files:
            print(f"❌ No CSV files found in {self.trajectories_dir}")
            return False
        
        print(f"🔍 Found {len(csv_files)} CSV files:")
        
        # Get unprocessed files
        unprocessed_files = self.get_unprocessed_files(force_reprocess)
        
        if not unprocessed_files:
            print(f"\n✅ All files already processed! Use --force to reprocess.")
            return True
        
        print(f"\n📊 Processing {len(unprocessed_files)} files...")
        
        # Process each unprocessed file
        success_count = 0
        for csv_file in unprocessed_files:
            try:
                if self.process_csv_file(csv_file):
                    success_count += 1
            except Exception as e:
                print(f"❌ Error processing {os.path.basename(csv_file)}: {e}")
        
        print(f"\n✅ Processing completed!")
        print(f"📊 Successfully processed: {success_count}/{len(unprocessed_files)} files")
        print(f"📁 Normalized trajectories: {self.norm_dir}/")
        print(f"📁 Smoothed trajectories: {self.smooth_dir}/")
        
        return success_count > 0

def main():
    parser = argparse.ArgumentParser(description='Trajectory Normalization and Smoothing Tool')
    parser.add_argument('--trajectories-dir', type=str, default=TRAJECTORIES_DIR,
                        help=f'Directory containing trajectory CSV files (default: {TRAJECTORIES_DIR})')
    parser.add_argument('--norm-dir', type=str, default=NORM_TRAJ_DIR,
                        help=f'Output directory for normalized trajectories (default: {NORM_TRAJ_DIR})')
    parser.add_argument('--smooth-dir', type=str, default=SMOOTH_TRAJ_DIR,
                        help=f'Output directory for smoothed trajectories (default: {SMOOTH_TRAJ_DIR})')
    parser.add_argument('--unwrap-factor', type=int, default=UNWRAP_FACTOR,
                        help=f'Unwrap factor for joint normalization (default: {UNWRAP_FACTOR})')
    parser.add_argument('--smooth-window', type=int, default=SMOOTH_WINDOW_LENGTH,
                        help=f'Smoothing window length (default: {SMOOTH_WINDOW_LENGTH})')
    parser.add_argument('--smooth-poly', type=int, default=SMOOTH_POLYORDER,
                        help=f'Smoothing polynomial order (default: {SMOOTH_POLYORDER})')
    parser.add_argument('--force', action='store_true',
                        help='Force reprocessing of all files, even if already processed')
    
    args = parser.parse_args()
    
    print("=== Trajectory Normalization and Smoothing Tool ===")
    print(f"Unwrap factor: {args.unwrap_factor} (subtract {args.unwrap_factor} * 2π)")
    print(f"Smoothing: window={args.smooth_window}, polyorder={args.smooth_poly}")
    print()
    
    # Update parameters
    unwrap_factor = args.unwrap_factor
    smooth_window_length = args.smooth_window
    smooth_polyorder = args.smooth_poly
    
    # Check if trajectories directory exists
    if not os.path.exists(args.trajectories_dir):
        print(f"❌ Trajectories directory not found: {args.trajectories_dir}")
        return
    
    # Initialize processor
    processor = TrajectoryProcessor(
        trajectories_dir=args.trajectories_dir,
        norm_dir=args.norm_dir,
        smooth_dir=args.smooth_dir,
        unwrap_factor=unwrap_factor,
        smooth_window=smooth_window_length,
        smooth_poly=smooth_polyorder
    )
    
    # Process all trajectories
    success = processor.process_all_trajectories(force_reprocess=args.force)
    
    if success:
        print("\n🎉 All trajectories processed successfully!")
    else:
        print("\n❌ Some trajectories failed to process!")

if __name__ == "__main__":
    main()

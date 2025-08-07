#!/usr/bin/env python3
"""
Generate Calibration Board
Creates printable calibration board images for camera calibration.
"""

import cv2
import numpy as np
import os
import sys
import yaml
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.calibration_utils import create_calibration_board


def load_config(config_path: str = "configs/camera_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def generate_calibration_boards(config: dict):
    """
    Generate calibration boards with different sizes and formats.
    
    Args:
        config: Configuration dictionary
    """
    pattern_size = (config['calibration']['checkerboard']['width'], 
                   config['calibration']['checkerboard']['height'])
    
    # Create output directory
    boards_dir = "data/calibration_boards"
    os.makedirs(boards_dir, exist_ok=True)
    
    print(f"Generating calibration boards for pattern size: {pattern_size[0]}x{pattern_size[1]}")
    print(f"Output directory: {boards_dir}")
    
    # Generate different sizes
    sizes = [30, 40, 50, 60]  # pixels per square
    
    for size in sizes:
        output_path = os.path.join(boards_dir, f"checkerboard_{pattern_size[0]}x{pattern_size[1]}_{size}px.png")
        create_calibration_board(pattern_size, size, output_path)
    
    # Generate high-resolution version for printing
    print_path = os.path.join(boards_dir, f"checkerboard_{pattern_size[0]}x{pattern_size[1]}_print.png")
    create_calibration_board(pattern_size, 100, print_path)
    
    print(f"\nGenerated {len(sizes) + 1} calibration boards:")
    for size in sizes:
        print(f"  - {size}px squares: checkerboard_{pattern_size[0]}x{pattern_size[1]}_{size}px.png")
    print(f"  - Print version: checkerboard_{pattern_size[0]}x{pattern_size[1]}_print.png")
    
    print(f"\nInstructions:")
    print(f"1. Print the 'print.png' version on a rigid, flat surface")
    print(f"2. Ensure the board is not wrinkled or bent")
    print(f"3. Mount the board on a flat surface for calibration")
    print(f"4. Measure the actual size of squares and update config if needed")


def main():
    """Main function for generating calibration boards."""
    try:
        # Load configuration
        config = load_config()
        
        # Generate calibration boards
        generate_calibration_boards(config)
        
        print(f"\nCalibration board generation completed!")
        
    except Exception as e:
        print(f"Error generating calibration boards: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
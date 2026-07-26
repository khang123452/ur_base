#!/usr/bin/env python3
"""
Image to MP4 Converter

This script takes a directory path containing images and converts them into an MP4 video file.
The images are sorted by filename and combined into a video with configurable frame rate.

Usage:
    python images_to_mp4.py <input_directory> [output_file] [fps]

Example:
    python images_to_mp4.py /media/isr-lab-4/Main/kngn_ws/Echo-Yolo/yolo_data/episode_000001/raw_images
    python images_to_mp4.py /path/to/images output.mp4 30
"""

import os
import sys
import cv2
import argparse
from pathlib import Path
import glob


def get_image_files(directory):
    """
    Get all image files from the directory, sorted by filename.
    
    Args:
        directory (str): Path to directory containing images
        
    Returns:
        list: Sorted list of image file paths
    """
    # Supported image extensions
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    
    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(directory, ext)
        image_files.extend(glob.glob(pattern))
        # Also check uppercase extensions
        pattern = os.path.join(directory, ext.upper())
        image_files.extend(glob.glob(pattern))
    
    # Sort files by filename (natural sorting)
    image_files.sort()
    
    return image_files


def images_to_mp4(input_directory, output_file=None, fps=30):
    """
    Convert images in a directory to MP4 video.
    
    Args:
        input_directory (str): Path to directory containing images
        output_file (str, optional): Output MP4 file path. If None, uses directory name + '.mp4'
        fps (int): Frames per second for the output video
        
    Returns:
        bool: True if successful, False otherwise
    """
    # Validate input directory
    if not os.path.exists(input_directory):
        print(f"Error: Directory '{input_directory}' does not exist.")
        return False
    
    if not os.path.isdir(input_directory):
        print(f"Error: '{input_directory}' is not a directory.")
        return False
    
    # Get all image files
    image_files = get_image_files(input_directory)
    
    if not image_files:
        print(f"Error: No image files found in '{input_directory}'")
        print("Supported formats: JPG, JPEG, PNG, BMP, TIFF")
        return False
    
    print(f"Found {len(image_files)} image files")
    
    # Set default output filename if not provided
    if output_file is None:
        dir_name = os.path.basename(os.path.normpath(input_directory))
        output_file = f"{dir_name}.mp4"
    
    # Ensure output file has .mp4 extension
    if not output_file.lower().endswith('.mp4'):
        output_file += '.mp4'
    
    # Read first image to get dimensions
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"Error: Could not read first image '{image_files[0]}'")
        return False
    
    height, width, channels = first_image.shape
    print(f"Image dimensions: {width}x{height}")
    print(f"Output video: {output_file}")
    print(f"Frame rate: {fps} fps")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print(f"Error: Could not initialize video writer for '{output_file}'")
        return False
    
    # Process each image
    processed_count = 0
    failed_count = 0
    
    for i, image_path in enumerate(image_files):
        # Read image
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Warning: Could not read image '{image_path}'")
            failed_count += 1
            continue
        
        # Resize image if dimensions don't match (shouldn't happen with sorted images)
        if image.shape[:2] != (height, width):
            print(f"Warning: Resizing image '{image_path}' from {image.shape[:2]} to {(height, width)}")
            image = cv2.resize(image, (width, height))
        
        # Write frame to video
        video_writer.write(image)
        processed_count += 1
        
        # Progress indicator
        if (i + 1) % 100 == 0 or (i + 1) == len(image_files):
            print(f"Processed {i + 1}/{len(image_files)} images...")
    
    # Release video writer
    video_writer.release()
    
    # Summary
    print(f"\nConversion completed!")
    print(f"Successfully processed: {processed_count} images")
    if failed_count > 0:
        print(f"Failed to process: {failed_count} images")
    print(f"Output video: {output_file}")
    
    # Calculate video duration
    duration = processed_count / fps
    print(f"Video duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    
    return True


def main():
    """Main function to handle command line arguments and execute conversion."""
    parser = argparse.ArgumentParser(
        description="Convert images in a directory to MP4 video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python images_to_mp4.py /path/to/images
  python images_to_mp4.py /path/to/images output.mp4
  python images_to_mp4.py /path/to/images output.mp4 30
        """
    )
    
    parser.add_argument(
        'input_directory',
        help='Path to directory containing images'
    )
    
    parser.add_argument(
        'output_file',
        nargs='?',
        default=None,
        help='Output MP4 file path (optional, defaults to directory name + .mp4)'
    )
    
    parser.add_argument(
        'fps',
        nargs='?',
        type=int,
        default=30,
        help='Frames per second for output video (default: 30)'
    )
    
    args = parser.parse_args()
    
    # Validate FPS
    if args.fps <= 0:
        print("Error: FPS must be a positive number")
        sys.exit(1)
    
    # Convert images to MP4
    success = images_to_mp4(args.input_directory, args.output_file, args.fps)
    
    if success:
        print("Video conversion completed successfully!")
        sys.exit(0)
    else:
        print("Video conversion failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()

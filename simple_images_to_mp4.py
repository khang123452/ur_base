#!/usr/bin/env python3
"""
Simple Image to MP4 Converter

Quick script to convert images in a directory to MP4 video.
"""

import os
import cv2
import glob
import sys


def convert_images_to_mp4(image_dir, output_name=None, fps=30):
    """
    Convert all images in a directory to MP4 video.
    
    Args:
        image_dir (str): Directory containing images
        output_name (str): Output MP4 filename (optional)
        fps (int): Frames per second
    """
    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
        image_files.extend(glob.glob(os.path.join(image_dir, ext.upper())))
    
    image_files.sort()
    
    if not image_files:
        print("No images found!")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Read first image to get dimensions
    first_img = cv2.imread(image_files[0])
    h, w, _ = first_img.shape
    
    # Set output filename
    if output_name is None:
        output_name = os.path.basename(image_dir) + ".mp4"
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_name, fourcc, fps, (w, h))
    
    # Process images
    for i, img_path in enumerate(image_files):
        img = cv2.imread(img_path)
        if img is not None:
            out.write(img)
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_files)}")
    
    out.release()
    print(f"Video saved as: {output_name}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python simple_images_to_mp4.py <image_directory> [output_name] [fps]")
        print("Example: python simple_images_to_mp4.py /path/to/images my_video.mp4 30")
        sys.exit(1)
    
    image_dir = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else None
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    
    convert_images_to_mp4(image_dir, output_name, fps)


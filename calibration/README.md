# RealSense RGB Camera Calibration

This folder contains a comprehensive calibration system for Intel RealSense RGB cameras.

## Folder Structure

```
calibration/
├── data/                    # Calibration data
│   ├── raw_images/         # Original captured images
│   ├── processed_images/   # Preprocessed images for calibration
│   └── calibration_boards/ # Calibration board templates
├── scripts/                # Calibration scripts
│   ├── capture_images.py   # Image capture utility
│   ├── calibrate_intrinsics.py  # Intrinsic calibration
│   ├── calibrate_extrinsics.py  # Extrinsic calibration
│   └── validate_calibration.py  # Calibration validation
├── results/                # Calibration results
│   ├── intrinsics/         # Intrinsic parameters
│   ├── extrinsics/         # Extrinsic parameters
│   └── validation/         # Validation results
├── configs/                # Configuration files
│   ├── camera_config.yaml  # Camera-specific settings
│   └── calibration_config.yaml  # Calibration parameters
├── utils/                  # Utility functions
│   ├── image_processing.py # Image preprocessing utilities
│   └── calibration_utils.py # Calibration helper functions
└── requirements.txt        # Python dependencies
```

## Quick Start

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Camera Settings:**
   - Edit `configs/camera_config.yaml` with your RealSense camera parameters

3. **Capture Calibration Images:**
   ```bash
   python scripts/capture_images.py
   ```

4. **Run Intrinsic Calibration:**
   ```bash
   python scripts/calibrate_intrinsics.py
   ```

5. **Run Extrinsic Calibration (if multiple cameras):**
   ```bash
   python scripts/calibrate_extrinsics.py
   ```

6. **Validate Calibration:**
   ```bash
   python scripts/validate_calibration.py
   ```

## Calibration Board Requirements

- Use a standard checkerboard pattern
- Recommended size: 9x6 or 8x6 internal corners
- Print on rigid, flat surface
- Ensure good contrast and lighting

## Best Practices

1. **Image Capture:**
   - Capture 15-30 images per camera
   - Vary board positions and orientations
   - Ensure board is fully visible in all images
   - Avoid motion blur

2. **Environment:**
   - Good, consistent lighting
   - Avoid reflections on calibration board
   - Stable camera mounting

3. **Validation:**
   - Check reprojection error < 1.0 pixels
   - Verify undistorted images look correct
   - Test with real-world scenes

## File Naming Convention

- Raw images: `camera_{id}_image_{number:03d}.png`
- Calibration results: `camera_{id}_intrinsics.json`
- Validation results: `validation_report_{timestamp}.html` 
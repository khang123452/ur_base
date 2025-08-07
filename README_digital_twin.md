# Digital Twin Visualization for Echo-Yolo Robotics System

This document describes the real-time "digital twin" visualization overlay that has been integrated into the Echo-Yolo robotics teleoperation system.

## Overview

The digital twin visualization feature provides real-time 3D skeleton overlays of two UR3 robotic arms onto the live video feed being recorded. This enables:

1. **Real-time visualization** of robot joint positions and movements
2. **3D coordinate annotations** showing the exact world coordinates of each joint
3. **Synchronized recording** of both the live video and the digital twin overlay
4. **LeRobot format compatibility** for training data collection

## Features

### Real-time Robot Skeleton Visualization
- **Green skeleton**: Left UR3 arm (r1)
- **Red skeleton**: Right UR3 arm (r2)
- **Yellow gripper**: Robotiq 2F-85 gripper with finger positions
- **Joint markers**: Circles at each joint position
- **Arm segments**: Lines connecting adjacent joints
- **Gripper fingers**: Visual representation of gripper opening/closing
- **Coordinate annotations**: 3D world coordinates displayed next to each joint
- **Gripper state**: Real-time display of gripper positions (0-255)

### Technical Implementation

#### Forward Kinematics
- Uses UR3 Denavit-Hartenberg (DH) parameters for accurate joint position calculation
- Computes 3D positions of all 6 joints in real-time
- Includes Robotiq 2F-85 gripper kinematics with finger positions
- Handles both arms with proper world coordinate transformations

#### 3D to 2D Projection
- Projects 3D joint positions to 2D pixel coordinates
- Uses calibrated camera intrinsics for accurate projection
- Applies camera distortion correction
- Uses actual camera position: (550, -800, 1000) mm, 45° down rotation

#### YOLO Integration (Future Enhancement)
- Framework for YOLO-based robot base detection
- Automatic camera calibration using detected robot bases
- Depth data integration for improved accuracy

## Installation

### Dependencies
Install the required packages:

```bash
pip install -r requirements.txt
```

### Key Dependencies
- `ultralytics`: YOLO model support
- `torch`: PyTorch for deep learning
- `opencv-python`: Computer vision and image processing
- `numpy`: Numerical computations
- `tqdm`: Progress bars

## Usage

### Running the Main Script
```bash
python echo_main_lerobot.py
```

The script will:
1. Initialize the Echo device and UR3 robots
2. Set up camera calibration and YOLO model
3. Start real-time teleoperation with digital twin visualization
4. Record episodes in LeRobot format with annotated video

### Testing the Visualization
Test the visualization functions without robot hardware:

```bash
python test_visualization.py
```

## Configuration

### Camera Configuration
The system uses calibrated camera intrinsics from the calibration folder:

```python
CAMERA_INTRINSICS = {
    'fx': 1370.598596677631,  # Focal length x
    'fy': 1365.5183143052989, # Focal length y
    'cx': 962.7444469857406,  # Principal point x
    'cy': 527.3742920092868   # Principal point y
}

# Camera position and orientation
CAMERA_POSITION = [550, -800, 1000]  # mm (converted from cm)
CAMERA_ROTATION_DOWN = 45  # degrees

# Robot base positions
# r1_base: (0, 0, 10) mm
# r2_base: (1100, 0, 10) mm
```

### World Coordinate System
- **r1_base**: Origin at (0, 0, 10) mm
- **r2_base**: Offset at (1100, 0, 10) mm

### UR3 DH Parameters
The system uses standard UR3 Denavit-Hartenberg parameters:

```python
UR3_DH_PARAMS = {
    'd': [0.1519, 0, 0, 0.11235, 0.08535, 0.0819],
    'a': [0, -0.24365, -0.21325, 0, 0, 0],
    'alpha': [math.pi/2, 0, 0, math.pi/2, -math.pi/2, 0]
}
```

## File Structure

```
Echo/
├── echo_main_lerobot.py      # Main script with digital twin integration
├── test_visualization.py     # Test script for visualization functions
├── requirements.txt          # Python dependencies
├── README_digital_twin.md    # This documentation
├── cameras.py               # Camera interface
├── ur_rtde.py              # UR3 robot interface
└── lerobot_dataset/        # Output directory for recorded episodes
    └── episode_XXXX/
        ├── rgb.mp4         # Video with digital twin overlay
        ├── actions.npz     # Action data
        └── observations.npz # Observation data
```

## Troubleshooting

### Common Issues

1. **Visualization not appearing**: Check camera calibration and world-to-camera transformation matrix
2. **Incorrect joint positions**: Verify UR3 DH parameters and forward kinematics
3. **YOLO model errors**: Ensure YOLO model is properly trained for robot base detection
4. **Performance issues**: Reduce camera resolution or frame rate if needed

### Debug Mode
Enable debug output by setting environment variable:
```bash
export DEBUG_VISUALIZATION=1
python echo_main_lerobot.py
```

## Future Enhancements

1. **Improved YOLO Integration**: Train custom YOLO model for robot base detection
2. **Dynamic Calibration**: Real-time camera calibration updates
3. **Collision Detection**: Visual warnings for potential robot collisions
4. **Trajectory Planning**: Visualization of planned robot trajectories
5. **Multi-camera Support**: Support for multiple camera viewpoints

## Contributing

When contributing to the digital twin visualization:

1. Test changes with `test_visualization.py`
2. Update documentation for new features
3. Ensure backward compatibility with existing LeRobot format
4. Add error handling for robust operation

## License

This project follows the same license as the main Echo-Yolo repository. 
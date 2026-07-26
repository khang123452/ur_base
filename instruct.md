# Instructions for `main2.py` to `main10.py`

This repository contains several teleoperation and dataset-recording entry points. They are variants of the same Echo + UR3 workflow, so choose the script that matches the robot/camera setup and dataset format you need.

## Quick Choice

| Script | Use case | Robot control | Cameras | Output format/location |
| --- | --- | --- | --- | --- |
| `main2.py` | Bimanual teleoperation with RealSense view and robot skeleton overlay | Left + right UR3 | RealSense RGB/depth | YOLO-style episode folders in `yolo_data/` |
| `main3.py` | Bimanual teleoperation debug with live plots | Left + right UR3 | Wrist cameras only | Saves `teleoperation_analysis.png`; no dataset episode export |
| `main4.py` | Bimanual dataset collection with main + two wrist cameras | Left + right UR3 | RealSense + two WebCameras | LeRobot-style dataset in `dataset_040925/` plus `temp_frames/` |
| `main5.py` | Improved bimanual RGB-only collector with device auto-detection and delete support | Left + right UR3 | RealSense + C930e + C920 | LeRobot-style dataset in `masha/share_left_book/` plus `temp_frames/` |
| `main6.py` | Bimanual skeleton-overlay collector with dataset recording enabled immediately | Left + right UR3 | RealSense RGB/depth | YOLO-style episode folders in `yolo_data/` |
| `main7.py` | Bimanual collector with one wrist camera and no skeleton drawing on display | Left + right UR3 | RealSense + one Logitech wrist camera | YOLO-style episode folders in `iw_data/` |
| `main8.py` | Left-arm-only teleoperation and state recording | Left UR3 only | None | State/action episode folders in `iw_data/` |
| `main9.py` | Right-arm-only ACT dataset collection | Right UR3 only | RealSense RGB | HDF5 ACT files in `single_right_data/processed/` |
| `main10.py` | Right-arm-only Gr00t/LeRobot dataset collection | Right UR3 only | RealSense RGB | Gr00t/LeRobot dataset in `gr00t_data/` |

## Before Running

1. Activate the Python environment:

   ```bash
   conda activate echo
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   Scripts that write parquet files also need a parquet engine:

   ```bash
   pip install pyarrow
   ```

3. Connect hardware:

   - Echo teleoperation device.
   - UR3 robots on the configured network:
     - left arm: `192.168.88.40`
     - right arm: `192.168.88.56`
   - Intel RealSense camera for scripts that use a main camera.
   - Logitech wrist cameras for scripts that need them.

4. Check camera IDs when using older scripts with fixed camera IDs:

   ```bash
   ls /dev/video*
   ```

   `main5.py`, `main9.py`, and `main10.py` auto-detect RealSense. `main5.py` also tries to auto-detect C930e and C920 wrist cameras. `main3.py`, `main4.py`, and `main7.py` use hard-coded wrist camera IDs that may need editing.

5. For GUI display, run from a desktop session. The scripts set `QT_QPA_PLATFORM=xcb`. If no OpenCV GUI is available, some scripts save frames instead of displaying windows.

## Common Echo Controls

The scripts read Echo data with this expected layout:

```text
[left_arm_delta, right_arm_delta, left_gripper, right_gripper, start_collection, sensitivity_mode]
```

- `start_collection` at index `4` starts an episode when true and stops/saves it when false.
- `sensitivity_mode` changes motion scaling:
  - `0`: full motion
  - `1`: divided by `1.25`
  - other: divided by `1.75`

OpenCV window keys used by the newer scripts:

- `q`: quit.
- `r`: delete latest episode in `main5.py`.
- `d`: delete latest episode in `main10.py`.
- `g`: toggle manual gripper open/closed in `main5.py` and `main9.py`.

For non-GUI or terminal-only scripts, use `Ctrl+C` to stop.

## Running Each Script

### `main2.py`

Run:

```bash
python main2.py
```

Purpose:

- Bimanual Echo teleoperation.
- Uses RealSense at `1280x720`.
- Builds a camera projection and overlays left/right robot skeletons on the main camera frame.
- Records raw frames, skeleton frames, states, actions, and metadata.

Output:

```text
yolo_data/
└── episode_XXXXXX/
    ├── raw_images/
    ├── skeleton_images/
    └── data/
        ├── actions.npy
        ├── states.npy
        ├── frame_metadata.json
        └── metadata.json
```

Notes:

- Press `q` in the camera window to quit.
- Dataset collection starts/stops from the Echo `start_collection` flag.
- Calibration/projection constants are inside the file.

### `main3.py`

Run:

```bash
python main3.py
```

Purpose:

- Bimanual teleoperation debug script.
- Plots Echo command data against robot joint/gripper response and end-effector pose.
- Opens wrist camera views.

Output:

```text
teleoperation_analysis.png
```

Notes:

- Press `q` to quit.
- It initializes both wrist cameras with `camera_id=4`; edit those IDs if your setup differs.
- This script is for analysis/debugging, not episode dataset recording.

### `main4.py`

Run:

```bash
python main4.py
```

Purpose:

- Bimanual LeRobot-style dataset collection.
- Uses RealSense plus two wrist cameras.
- Saves frames to disk to reduce memory use, then writes parquet/video metadata on episode stop.

Output:

```text
dataset_040925/
├── data/chunk-000/episode_XXXXXX.parquet
├── videos/chunk-000/camera_main/
├── videos/chunk-000/camera_wrist_left/
├── videos/chunk-000/camera_wrist_right/
└── meta/

temp_frames/
└── episode_XXXXXX/
```

Notes:

- Press `q` to quit.
- Wrist cameras are hard-coded as `camera_id=12` and `camera_id=10`.
- `SKIP_VIDEO_CONVERSION = True` in the file, so confirm this setting if you expect MP4 videos.

### `main5.py`

Run:

```bash
python main5.py
```

Purpose:

- Cleaner bimanual RGB-only dataset collector.
- Auto-detects Linux video devices.
- Uses RealSense SDK first, then V4L2 fallback.
- Attempts to detect C930e as left wrist and C920 as right wrist.

Output:

```text
masha/share_left_book/
├── data/chunk-000/episode_XXXXXX.parquet
├── videos/chunk-000/camera_main/
├── videos/chunk-000/camera_left_wrist/
├── videos/chunk-000/camera_right_wrist/
└── meta/

temp_frames/
└── episode_XXXXXX/
```

Controls:

- Echo `start_collection`: start/stop/save episode.
- `q`: quit.
- `r`: delete most recent saved episode.
- `g`: toggle manual gripper state used by this script.

This is the best starting point for bimanual RGB-only LeRobot-style collection.

### `main6.py`

Run:

```bash
python main6.py
```

Purpose:

- Similar to `main2.py`, with dataset collection active by default.
- Bimanual RealSense skeleton-overlay collection.
- Uses gripper closed pose `230`.

Output:

```text
yolo_data/
└── episode_XXXXXX/
    ├── raw_images/
    ├── skeleton_images/
    └── data/
```

Notes:

- Press `q` to quit.
- Because `DATASET_COLLECTION_ACTIVE = True`, it may start collecting immediately.

### `main7.py`

Run:

```bash
python main7.py
```

Purpose:

- Bimanual dataset collection with RealSense plus one wrist camera.
- Skeleton calculations remain in metadata, but skeleton drawing is disabled on the displayed frame.
- Main camera uses `640x480`.

Output:

```text
iw_data/
└── episode_XXXXXX/
    ├── raw_images/
    ├── wrist_images/
    └── data/
        ├── actions.npy
        ├── states.npy
        ├── frame_metadata.json
        └── metadata.json
```

Notes:

- Press `q` to quit.
- Default wrist camera is `WRIST_CAMERA_ID = 6`; edit it if needed.
- Dataset collection starts/stops from the Echo `start_collection` flag.

### `main8.py`

Run:

```bash
python main8.py
```

Purpose:

- Left-arm-only Echo teleoperation.
- Records only 7-D state/action arrays: 6 joints + 1 gripper.
- Does not use cameras.

Output:

```text
iw_data/
└── episode_XXXXXX/
    └── data/
        ├── actions.npy
        ├── states.npy
        ├── frame_metadata.json
        └── metadata.json
```

Notes:

- Stop with `Ctrl+C`.
- Dataset collection starts/stops from the Echo `start_collection` flag.
- Because there is no camera stream, this is useful for quick left-arm motion/state tests.

### `main9.py`

Run:

```bash
python main9.py
```

Purpose:

- Right-arm-only ACT dataset collection.
- Uses RealSense RGB.
- Stores images in memory during an episode and writes one HDF5 file on stop.

Output:

```text
single_right_data/
└── processed/
    └── episode_N.h5
```

HDF5 layout:

```text
observations/images/top   uint8, N x 224 x 224 x 3
observations/qpos         float32, N x 7
action                    float32, N x 7
```

Controls:

- Echo `start_collection`: start/stop/save episode.
- `q`: quit.
- `g`: toggle manual gripper state.

### `main10.py`

Run:

```bash
python main10.py
```

Purpose:

- Right-arm-only Gr00t/LeRobot-style dataset collection.
- Uses RealSense RGB at `1280x720`.
- Crops the center `720x720` square and resizes to `256x256`.

Output:

```text
gr00t_data/
├── temp_frames/episode_XXXXXX/main/
├── data/chunk-000/episode_XXXXXX.parquet
├── videos/chunk-000/observation.images.main/
└── meta/
```

Parquet columns include:

```text
episode_id
step_id
action
observation.state
observation.images.main
task_instruction
```

Controls:

- Echo `start_collection`: start/stop/save episode.
- `q`: quit.
- `d`: delete most recent saved episode.

This is the best starting point for right-arm-only Gr00t-format collection.

## Recommended Defaults

- For bimanual LeRobot-style RGB collection: use `main5.py`.
- For right-arm ACT data: use `main9.py`.
- For right-arm Gr00t data: use `main10.py`.
- For left-arm-only state collection: use `main8.py`.
- For visual skeleton/debug overlay: use `main2.py` or `main6.py`.
- For live diagnostics and response plots: use `main3.py`.

## Safety Checklist

- Verify the robot IP addresses before running.
- Keep the robot workspace clear before enabling teleoperation.
- Confirm the base poses in the script match the physical setup.
- Test Echo readings before moving the robots.
- Start with a low sensitivity mode if unsure.
- Watch the terminal for camera or robot initialization failures.
- Stop collection cleanly by releasing the Echo `start_collection` flag before quitting when possible.

## Common Problems

- `No usable RealSense main camera`: check RealSense connection, permissions, and whether another process owns the camera.
- Wrist camera not found: check `/dev/video*` and edit the hard-coded camera ID in older scripts.
- Parquet save error: install `pyarrow`.
- OpenCV GUI error: run from a desktop session or use a script path that can work without GUI.
- Echo data is `None`: check Echo connection and permissions.
- Robot does not move: verify network connectivity to `192.168.88.40` and/or `192.168.88.56`.

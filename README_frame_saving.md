# Frame-to-Disk Dataset Collection

This document explains the new memory-efficient approach for dataset collection in `main4.py`.

## Overview

Instead of keeping all video frames in memory during recording (which caused crashes), the system now:

1. **Saves frames to disk immediately** as they are captured
2. **Keeps only metadata in memory** (robot states, actions, observations)
3. **Converts frames to MP4 videos** after recording is complete (optional)
4. **Cleans up temporary frame files** after video conversion

## Benefits

- **Much lower memory usage** - No frames stored in memory
- **Safer operation** - Reduced risk of crashes
- **Better error recovery** - Frames are saved immediately
- **More flexible** - Can adjust video settings during conversion
- **Scalable** - Can record longer episodes without memory issues

## How It Works

### During Recording
1. Each frame is immediately saved to disk as a JPEG file
2. Only metadata (robot states, actions) is kept in memory
3. Frame files are organized by episode and camera type:
   ```
   temp_frames/
   ├── episode_000001/
   │   ├── main/
   │   │   ├── frame_000000.jpg
   │   │   ├── frame_000001.jpg
   │   │   └── ...
   │   ├── wrist_left/
   │   │   ├── frame_000000.jpg
   │   │   └── ...
   │   └── wrist_right/
   │       ├── frame_000000.jpg
   │       └── ...
   └── episode_000002/
       └── ...
   ```

### After Recording
1. Frames are converted to MP4 videos using OpenCV (optional)
2. Videos are saved in the LeRobot format structure
3. Parquet files are created with metadata
4. Temporary frame files can be cleaned up

## Configuration

The frame saving behavior is controlled by these settings in `main4.py`:

```python
# Frame saving settings
SAVE_FRAMES_TO_DISK = True  # Set to False to use old memory-based approach
FRAMES_DIR = "temp_frames"  # Directory to store temporary frames
SKIP_VIDEO_CONVERSION = False  # Skip video conversion to prevent crashes
```

## Usage

### Normal Operation
1. Run `main4.py` as usual
2. Frames are automatically saved to disk during recording
3. Videos are automatically converted after each episode (if not skipped)
4. Temporary frame files remain for potential re-conversion

### Skip Video Conversion (Recommended for Stability)
If you're experiencing crashes during video conversion, set:

```python
SKIP_VIDEO_CONVERSION = True
```

This will:
- Save all frames to disk during recording
- Skip automatic video conversion
- Preserve frame files for later conversion
- Prevent crashes during recording

### Manual Video Conversion
Use the standalone conversion script to convert frames to videos later:

```bash
# Convert all episodes
python convert_frames_to_videos.py

# Convert specific episode
python convert_frames_to_videos.py --episode 000001

# Convert specific camera for specific episode
python convert_frames_to_videos.py --episode 000001 --camera main

# Convert with different settings
python convert_frames_to_videos.py --fps 30 --batch-size 20
```

### Cleanup After Recording
After all episodes are recorded and converted, you can clean up temporary frame files:

```bash
# Interactive cleanup (asks for confirmation)
python cleanup_frames.py

# Automatic cleanup (no confirmation)
python cleanup_frames.py --no-confirm

# Clean up different frames directory
python cleanup_frames.py --frames-dir my_temp_frames
```

### Manual Video Conversion
If you need to re-convert frames to videos with different settings:

```python
from main4 import convert_frames_to_video

# Convert with different FPS
convert_frames_to_video(episode_num=1, camera_type='main', fps=30)

# Convert wrist camera frames
convert_frames_to_video(episode_num=1, camera_type='wrist_left', fps=15)
convert_frames_to_video(episode_num=1, camera_type='wrist_right', fps=15)
```

## File Structure

After recording and conversion:

```
my_robot_dataset/
├── data/
│   └── chunk-000/
│       ├── episode_000001.parquet
│       └── ...
├── videos/
│   └── chunk-000/
│       ├── camera_main/
│       │   ├── episode_000001.mp4
│       │   └── ...
│       ├── camera_wrist_left/
│       │   ├── episode_000001.mp4
│       │   └── ...
│       └── camera_wrist_right/
│           ├── episode_000001.mp4
│           └── ...
└── meta/
    ├── info.json
    └── stats.json

temp_frames/  # Temporary files (can be deleted after conversion)
├── episode_000001/
│   ├── main/
│   ├── wrist_left/
│   └── wrist_right/
└── ...
```

## Memory Usage Comparison

| Approach | Memory Usage | Risk of Crashes | Recovery |
|----------|-------------|-----------------|----------|
| **Old (Memory-based)** | High (keeps all frames) | High | Poor (lose all data) |
| **New (Frame-to-disk)** | Low (only metadata) | Low | Good (frames saved immediately) |
| **Skip Video Conversion** | Very Low | Very Low | Excellent (no conversion crashes) |

## Troubleshooting

### System Crashes During Video Conversion
**Solution**: Set `SKIP_VIDEO_CONVERSION = True` in `main4.py` and use the standalone conversion script:

```bash
# After recording, convert frames to videos separately
python convert_frames_to_videos.py --batch-size 20
```

### High Disk Usage
- Temporary frame files can use significant disk space
- Run `cleanup_frames.py` after conversion
- Monitor disk space during long recording sessions

### Video Conversion Issues
- Check that frame files exist in `temp_frames/` directory
- Verify OpenCV video writer compatibility
- Try different video codecs if needed
- Use smaller batch sizes in the conversion script

### Performance
- Frame saving adds some I/O overhead
- Consider using SSD for better performance
- Adjust `PRINT_FRAME_COUNT` to reduce console output
- Use `SKIP_VIDEO_CONVERSION = True` for maximum stability

## Migration from Old Approach

If you were using the old memory-based approach:

1. Set `SAVE_FRAMES_TO_DISK = True` in `main4.py`
2. For maximum stability, also set `SKIP_VIDEO_CONVERSION = True`
3. The system will automatically use the new approach
4. No changes needed to your recording workflow
5. Videos and parquet files are created in the same format

## Recommended Workflow for Stability

1. **Set these options in `main4.py`:**
   ```python
   SAVE_FRAMES_TO_DISK = True
   SKIP_VIDEO_CONVERSION = True  # Prevent crashes during recording
   ```

2. **Record your dataset** - frames will be saved to disk safely

3. **Convert frames to videos later:**
   ```bash
   python convert_frames_to_videos.py --batch-size 20
   ```

4. **Clean up temporary files:**
   ```bash
   python cleanup_frames.py
   ```

This approach ensures maximum stability during recording while still providing all the functionality you need. 
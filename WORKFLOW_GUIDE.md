# Dataset Collection Workflow Guide

## Current Setup (Recommended - Most Stable)

### **Settings:**
```python
SKIP_VIDEO_CONVERSION = True    # ✅ Prevents crashes
AUTO_CLEANUP_FRAMES = False     # ✅ Keeps frame files safe
```

### **Workflow:**
1. **Record multiple episodes** without interruption
2. **Convert videos later** when convenient
3. **Clean up frames** when done

### **Commands:**
```bash
# 1. Record episodes (can record many episodes in one session)
python main4.py

# 2. Convert all videos at once (after recording is complete)
python convert_frames_to_videos.py

# 3. Clean up all frame files (optional)
python cleanup_frames.py
```

### **Benefits:**
- ✅ **No crashes** during recording
- ✅ **Can record many episodes** without interruption
- ✅ **All data preserved** safely
- ✅ **Batch video conversion** is more efficient
- ✅ **Automatic episode continuation** - continues from where you left off

---

## Automatic Episode Continuation

### **How It Works:**
The system automatically detects the last episode number and continues from the next episode.

**Example:**
- You have episodes 1-19 completed
- Episode 20 was interrupted/broken
- When you restart `main4.py`, it will automatically start collecting **Episode 21**

### **Episode Detection:**
The system checks both:
- `temp_frames/` directory for frame files
- `my_robot_dataset/data/chunk-000/` for parquet files

### **Status Check Commands:**
```bash
# Check current episode status
python check_episode_status.py

# Check specific episode details
python check_episode_status.py 20

# Show episode structure and frame counts
python show_episode_structure.py
```

### **What You'll See When Starting:**
```
============================================================
📊 EPISODE STATUS
============================================================
🎯 Next episode to collect: Episode 21
📁 Existing episodes in temp_frames/: 20
📊 Existing episodes in dataset/: 20
✅ Continuing from episode 21
============================================================
```

---

## Alternative Setup (Automatic - Risk of Crashes)

### **Settings:**
```python
SKIP_VIDEO_CONVERSION = False   # ⚠️ May cause crashes
AUTO_CLEANUP_FRAMES = True      # ⚠️ Deletes frame files automatically
```

### **Workflow:**
1. **Record one episode** at a time
2. **Videos created automatically** after each episode
3. **Frame files deleted automatically**

### **Benefits:**
- ✅ **Videos ready immediately** after each episode
- ✅ **No manual conversion needed**
- ✅ **Automatic cleanup**

### **Risks:**
- ⚠️ **May crash** during video conversion
- ⚠️ **Frame files deleted** (irreversible)
- ⚠️ **Slower recording** due to video conversion

---

## Recommended Approach

### **For Production Recording:**
Use **Current Setup** (SKIP_VIDEO_CONVERSION = True)

**Why?**
- Record many episodes without interruption
- No risk of crashes
- All data preserved safely
- More efficient batch processing
- Automatic episode continuation

### **For Testing/Development:**
Use **Alternative Setup** (SKIP_VIDEO_CONVERSION = False)

**Why?**
- Immediate video output
- Faster iteration
- Automatic cleanup

---

## File Structure After Recording

### **With Current Setup:**
```
temp_frames/
├── episode_000001/
│   ├── main/
│   │   ├── episode_000001_frame_000000.jpg
│   │   ├── episode_000001_frame_000001.jpg
│   │   └── ...
│   ├── wrist_left/
│   │   ├── episode_000001_frame_000000.jpg
│   │   ├── episode_000001_frame_000001.jpg
│   │   └── ...
│   └── wrist_right/
│       ├── episode_000001_frame_000000.jpg
│       ├── episode_000001_frame_000001.jpg
│       └── ...
└── episode_000002/
    ├── main/
    ├── wrist_left/
    └── wrist_right/

my_robot_dataset/
├── data/chunk-000/
│   ├── episode_000001.parquet
│   └── episode_000002.parquet
└── meta/
    ├── info.json
    └── stats.json
```

### **After Video Conversion:**
```
my_robot_dataset/
├── data/chunk-000/
├── videos/chunk-000/
│   ├── camera_main/
│   │   ├── episode_000001.mp4
│   │   └── episode_000002.mp4
│   ├── camera_wrist_left/
│   │   ├── episode_000001.mp4
│   │   └── episode_000002.mp4
│   └── camera_wrist_right/
│       ├── episode_000001.mp4
│       └── episode_000002.mp4
└── meta/
```

---

## Quick Commands

### **Check what episodes you have:**
```bash
ls temp_frames/
```

### **Check current episode status:**
```bash
python check_episode_status.py
```

### **Check frames in a specific episode:**
```bash
ls temp_frames/episode_000001/main/
ls temp_frames/episode_000001/wrist_left/
ls temp_frames/episode_000001/wrist_right/
```

### **Convert specific episode:**
```bash
python convert_frames_to_videos.py --episode 000001
```

### **Convert all episodes:**
```bash
python convert_frames_to_videos.py
```

### **Check disk usage:**
```bash
du -sh temp_frames/
du -sh temp_frames/episode_000001/
```

### **Clean up specific episode frames:**
```bash
rm -rf temp_frames/episode_000001/
```

### **Count frames in an episode:**
```bash
ls temp_frames/episode_000001/main/ | wc -l
```

---

## Summary

**For your use case, I recommend keeping the current setup:**

1. **Record episodes** with `main4.py` (automatically continues from last episode)
2. **Check status** with `python check_episode_status.py`
3. **Convert videos later** with `convert_frames_to_videos.py`
4. **Clean up when done** with `cleanup_frames.py`

This gives you the most stable and efficient workflow for collecting large datasets.

### **Key Features:**
- **Episode-based organization**: All frames from one episode are stored together
- **Camera separation**: Each camera type has its own subfolder within the episode
- **Clear naming**: Frame files include episode and frame numbers for easy identification
- **Safe storage**: Frame files are preserved until you manually convert and clean up
- **Automatic continuation**: System automatically detects and continues from the last episode
- **Status monitoring**: Easy commands to check episode status and frame counts 
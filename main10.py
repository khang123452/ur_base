import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
import time
import cv2
import gc
import platform
import glob
import sys
import re
import json
import pandas as pd
import shutil

from echo_teleoperation import Echo
from ur_rtde import UR3Teleop
from camera import RealSenseCamera, WebCamera  # RGB only (no depth)

# Optional memory monitor
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


# ---------- GUI ----------
def check_opencv_gui():
    try:
        win = "test_gui"
        cv2.namedWindow(win)
        cv2.destroyWindow(win)
        return True
    except cv2.error:
        return False

GUI_AVAILABLE = check_opencv_gui()

# ---------- Paths & constants (LeRobot/Gr00t format) ----------
DATASET_DIR = "gr00t_data"
FRAMES_DIR = os.path.join(DATASET_DIR, "temp_frames")
DATA_CHUNK = os.path.join(DATASET_DIR, "data", "chunk-000")
VIDEO_MAIN_DIR = os.path.join(DATASET_DIR, "videos", "chunk-000", "observation.images.main")
META_DIR = os.path.join(DATASET_DIR, "meta")

for p in (FRAMES_DIR, DATASET_DIR, DATA_CHUNK, VIDEO_MAIN_DIR, META_DIR):
    os.makedirs(p, exist_ok=True)

# Image processing constants
CROP_SIZE = 720  # Crop to 720x720 square (center)
IMAGE_SIZE = 256  # Final size for Gr00t (256x256)
MAIN_W, MAIN_H = 1280, 720  # RealSense RGB capture size
FPS_VIDEO = 30
CURRENT_TASK = "Right arm teleoperation only (Gr00t format)"

# ---------- Utils ----------
def cleanup_memory():
    gc.collect()
    time.sleep(0.01)

def check_memory_usage():
    if not PSUTIL_AVAILABLE:
        return 0
    try:
        return psutil.virtual_memory().percent
    except Exception:
        return 0

# ---------- Linux video discovery ----------
def list_linux_video_devices():
    devs = []
    if platform.system().lower() != "linux":
        return devs
    for name_file in glob.glob("/sys/class/video4linux/video*/name"):
        try:
            idx = int(os.path.basename(os.path.dirname(name_file)).replace("video", ""))
        except ValueError:
            continue
        try:
            with open(name_file, "r") as f:
                cam_name = f.read().strip()
        except Exception:
            cam_name = ""
        devs.append({"idx": idx, "name": cam_name})
    return sorted(devs, key=lambda d: d["idx"])

def print_detected_devices(devs):
    print("\nDetected video devices:")
    for d in devs:
        print(f"  /dev/video{d['idx']}: {d['name']}")

def choose_indices(devs):
    main_id = None
    for d in devs:
        n = (d["name"] or "").lower()
        if "realsense" in n and main_id is None:
            main_id = d["idx"]
    return main_id

def probe_cv2_index(idx, width=MAIN_W, height=MAIN_H, prefer_mjpg=True, tries=8):
    api = cv2.CAP_V4L2 if hasattr(cv2, "CAP_V4L2") else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, api)
    if not cap.isOpened():
        return False, None
    if prefer_mjpg:
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        except Exception:
            pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ok = False
    shape = None
    for _ in range(max(1, tries)):
        ret, frame = cap.read()
        if ret and frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
            ok = True
            shape = frame.shape
            break
        time.sleep(0.05)
    cap.release()
    return ok, shape

def pick_realsense_color_node(devs):
    rs_nodes = [d["idx"] for d in devs if "realsense" in (d["name"] or "").lower()]
    for idx in rs_nodes:
        ok, shape = probe_cv2_index(idx, width=MAIN_W, height=MAIN_H, prefer_mjpg=True)
        if ok:
            return idx, shape
    return None, None

# ---------- Image processing (crop center 720x720, resize to 256x256) ----------
def process_frame_for_gr00t(frame):
    """
    Process frame for Gr00t format:
    1. Crop to center 720x720 square
    2. Resize to 256x256
    """
    if frame is None:
        return None
    
    orig_h, orig_w = frame.shape[:2]
    
    # Crop to center square (720x720)
    crop_size = min(CROP_SIZE, orig_w, orig_h)
    start_x = (orig_w - crop_size) // 2
    start_y = (orig_h - crop_size) // 2
    
    # Crop the center square
    frame_cropped = frame[start_y:start_y + crop_size, start_x:start_x + crop_size]
    
    # Resize to 256x256 (Gr00t format requirement)
    frame_256 = cv2.resize(frame_cropped, (IMAGE_SIZE, IMAGE_SIZE))
    
    return frame_256

# ---------- Teleop (Right arm only) ----------
def provide_teleoperation_right_arm_only(right_arm, right_base_pose, data_from_echo, binary_gripper_pose, gripper_config):
    """
    Provide teleoperation for right arm only.
    
    Args:
        right_arm: Right arm UR3Teleop object
        right_base_pose: Base pose for right arm
        data_from_echo: Data from Echo device [left_arm_position, right_arm_position, left_gripper, right_gripper, start_collection, sensitivity_mode]
        binary_gripper_pose: Whether to use binary gripper control
        gripper_config: Gripper configuration dictionary
    """
    if data_from_echo is None:
        return
    
    # Extract right arm data from Echo device
    right_arm_position = data_from_echo[1]  # Right arm position (index 1)
    right_gripper_position = data_from_echo[3]  # Use Echo device gripper input
    
    # Apply binary gripper logic if enabled
    if binary_gripper_pose:
        # Convert continuous gripper position to binary (open/closed)
        right_gripper_binary = (
            gripper_config["gripper_closed_pose"] if right_gripper_position >= gripper_config["gripper_pose_threshold"] 
            else gripper_config["gripper_opened_pose"]
        )
        right_gripper_position = right_gripper_binary
    
    # Apply sensitivity mode
    sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0
    if sensitivity_mode == 0:
        right_arm_new_position = right_base_pose + right_arm_position
    elif sensitivity_mode == 1:
        right_arm_new_position = right_base_pose + right_arm_position / 1.25
    else:
        right_arm_new_position = right_base_pose + right_arm_position / 1.75

    # Move right arm only
    if right_arm is not None:
        right_arm.move_to_pose(joints_positions=right_arm_new_position, gripper_position=right_gripper_position)

# ---------- Dataset helpers (LeRobot/Gr00t format) ----------
EPISODE_NAME_RE = re.compile(r"^episode_(\d{6})$")

def next_episode_number():
    """Find the next available episode number."""
    episodes = set()
    if os.path.exists(FRAMES_DIR):
        for d in os.listdir(FRAMES_DIR):
            m = EPISODE_NAME_RE.match(d)
            if m:
                episodes.add(int(m.group(1)))
    if os.path.exists(DATA_CHUNK):
        for f in os.listdir(DATA_CHUNK):
            if f.startswith("episode_") and f.endswith(".parquet"):
                try:
                    episodes.add(int(f.split("_")[1].split(".")[0]))
                except Exception:
                    pass
    return (max(episodes) + 1) if episodes else 1

def convert_frames_to_video(episode_num, camera_key, target_size):
    """
    Convert saved frames to MP4 video.
    camera_key: 'main' (for Gr00t format)
    target_size: (w, h) - should be (256, 256) for Gr00t
    """
    ep = f"episode_{episode_num:06d}"
    frames_dir = os.path.join(FRAMES_DIR, ep, camera_key)
    files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith(".jpg")]) if os.path.exists(frames_dir) else []
    if not files:
        return None, 0

    w, h = target_size
    out_path = os.path.join(VIDEO_MAIN_DIR, f"{ep}.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    writer = None
    for cod in ('mp4v', 'avc1', 'XVID'):
        fourcc = cv2.VideoWriter_fourcc(*cod)
        writer = cv2.VideoWriter(out_path, fourcc, FPS_VIDEO, (w, h))
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        return None, 0

    count = 0
    for fn in files:
        p = os.path.join(frames_dir, fn)
        im = cv2.imread(p)
        if im is None:
            continue
        if im.shape[1] != w or im.shape[0] != h:
            im = cv2.resize(im, (w, h))
        writer.write(im)
        count += 1
        if (count % 100) == 0:
            cleanup_memory()
    writer.release()
    return out_path, count

def write_episode_parquet(episode_num, steps, states_list, actions_list):
    """
    LeRobot/Gr00t format: one row per step.
    Columns:
      - episode_id, step_id, action, observation.state
      - observation.images.main (frame reference)
      - task_instruction
    """
    ep = f"episode_{episode_num:06d}"
    rows = []
    for i in range(steps):
        row = {
            "episode_id": episode_num,
            "step_id": i,
            "action": actions_list[i].tolist(),
            "observation.state": states_list[i].tolist(),
            "observation.images.main": f"{ep}_frame_{i:06d}.jpg",
            "task_instruction": CURRENT_TASK
        }
        rows.append(row)
        if (i % 200) == 0:
            cleanup_memory()

    df = pd.DataFrame(rows)
    out_path = os.path.join(DATA_CHUNK, f"{ep}.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    del df
    cleanup_memory()
    return out_path

def update_meta_files():
    """Update LeRobot/Gr00t metadata files."""
    if os.path.exists(DATA_CHUNK):
        n_eps = len([f for f in os.listdir(DATA_CHUNK) if f.endswith(".parquet")])
    else:
        n_eps = 0

    features = {
        "observation.state": {"dtype": "float32", "shape": [7]},  # 6 joints + 1 gripper for right arm
        "action": {"dtype": "float32", "shape": [7]},
        "observation.images.main": {"dtype": "image_jpg", "shape": [IMAGE_SIZE, IMAGE_SIZE, 3]},
    }

    info = {
        "dataset_name": "gr00t_right_arm",
        "version": "1.0.0",
        "description": "LeRobot/Gr00t format dataset with right UR3 arm and RealSense RGB camera",
        "num_episodes": n_eps,
        "created_at": time.time(),
        "features": features,
        "camera_config": {
            "camera_main": f"Intel RealSense RGB (processed to {IMAGE_SIZE}x{IMAGE_SIZE})"
        },
        "robot_config": {
            "right_arm": "UR3 + Robotiq 2F-85"
        },
        "image_processing": {
            "crop_size": CROP_SIZE,
            "final_size": IMAGE_SIZE,
            "processing": "Center crop 720x720, then resize to 256x256"
        }
    }
    with open(os.path.join(META_DIR, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    stats = {
        "total_episodes": n_eps,
        "last_updated": time.time()
    }
    with open(os.path.join(META_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    
    # Create episodes.jsonl (one line per episode)
    episodes_path = os.path.join(META_DIR, "episodes.jsonl")
    with open(episodes_path, "w") as f:
        for ep_num in range(1, n_eps + 1):
            episode_data = {
                "episode_id": ep_num,
                "task": CURRENT_TASK,
                "video_path": f"videos/chunk-000/observation.images.main/episode_{ep_num:06d}.mp4"
            }
            f.write(json.dumps(episode_data) + "\n")
    
    # Create tasks.jsonl
    tasks_path = os.path.join(META_DIR, "tasks.jsonl")
    with open(tasks_path, "w") as f:
        task_data = {
            "task_id": 0,
            "description": CURRENT_TASK
        }
        f.write(json.dumps(task_data) + "\n")

def latest_existing_episode_id():
    """Find the highest episode id present in parquet OR temp_frames."""
    episodes = set()
    if os.path.exists(DATA_CHUNK):
        for f in os.listdir(DATA_CHUNK):
            if f.startswith("episode_") and f.endswith(".parquet"):
                try:
                    episodes.add(int(f.split("_")[1].split(".")[0]))
                except Exception:
                    pass
    if os.path.exists(FRAMES_DIR):
        for d in os.listdir(FRAMES_DIR):
            m = EPISODE_NAME_RE.match(d)
            if m:
                episodes.add(int(m.group(1)))
    return max(episodes) if episodes else None

def delete_episode(ep_id):
    """Delete parquet, videos, and temp_frames for a specific episode id."""
    ep = f"episode_{ep_id:06d}"
    # parquet
    pq = os.path.join(DATA_CHUNK, f"{ep}.parquet")
    if os.path.exists(pq):
        os.remove(pq)
        print(f"[DELETE] Removed {pq}")
    # videos
    vp = os.path.join(VIDEO_MAIN_DIR, f"{ep}.mp4")
    if os.path.exists(vp):
        os.remove(vp)
        print(f"[DELETE] Removed {vp}")
    # frames
    ep_dir = os.path.join(FRAMES_DIR, ep)
    if os.path.exists(ep_dir):
        shutil.rmtree(ep_dir, ignore_errors=True)
        print(f"[DELETE] Removed {ep_dir}")

def delete_most_recent_episode(ep_state):
    """Delete the most recent episode (highest episode number).
    
    Args:
        ep_state: Episode state dictionary to check if recording is active
    """
    if ep_state["active"]:
        print("[DELETE] Cannot delete while recording is active. Stop the episode first.")
        return
    last_id = latest_existing_episode_id()
    if last_id is None:
        print("[DELETE] No episodes to delete.")
        return
    print(f"[DELETE] Deleting most recent episode: {last_id:06d}")
    delete_episode(last_id)
    update_meta_files()

# ---------- Main ----------
if __name__ == "__main__":
    print("Initializing Echo device...")
    device = None
    try:
        device = Echo()
        td = device.read_pose_rad(dof_count=7, read_force_sensor=False)
        print("Echo device connected successfully!" if td is not None else "Warning: Echo may not be connected")
    except Exception as e:
        print(f"Error initializing Echo device: {e}")
        device = None

    # Enumerate cameras
    devs = list_linux_video_devices()
    print_detected_devices(devs)
    main_id_guess = choose_indices(devs)
    print(f"Chosen main (RealSense): {main_id_guess}\n")

    # Main (RealSense) — SDK first (configure at 1280x720)
    main_camera = None
    try:
        main_camera = RealSenseCamera(width=MAIN_W, height=MAIN_H, capture_frequency=FPS_VIDEO)  # RGB only
        print("Main camera (Intel RealSense RGB via SDK) initialized successfully.")
    except Exception as e:
        print(f"[INIT] RealSense SDK init failed: {e}")
        main_camera = None
    if main_camera is None:
        rs_idx, _ = pick_realsense_color_node(devs)
        if rs_idx is not None:
            try:
                main_camera = WebCamera(rs_idx)  # fallback, will resize on save
                print(f"Main camera fallback: RealSense color via /dev/video{rs_idx}")
            except Exception as e:
                print(f"[INIT] RealSense V4L2 fallback failed on /dev/video{rs_idx}: {e}")
                main_camera = None
    if main_camera is None:
        print("❌ No usable RealSense main camera (SDK or V4L2). Exiting.")
        sys.exit(1)

    # Robot (Right arm only)
    right_ip = "192.168.88.56"
    binary_gripper_pose = True
    gripper_config = {"gripper_opened_pose": 5, "gripper_closed_pose": 155, "gripper_pose_threshold": 150}
    right_base_pose = np.array([1.427e-03, -1.5621,  1.5880, 0.00954, 1.5737, -3.0957])

    print("Initializing right arm robot...")
    try:
        right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200,
                              binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
        print("Right arm initialized successfully")
    except Exception as e:
        print(f"⚠️  Right arm init failed: {e}")
        right_arm = None

    # Episode state
    ep = {
        "active": False,
        "id": next_episode_number(),
        "images": [],
        "states": [],
        "actions": [],
        "frames": 0
    }

    def start_episode():
        ep["active"] = True
        ep["id"] = next_episode_number()
        ep["images"] = []
        ep["states"] = []
        ep["actions"] = []
        ep["frames"] = 0
        print(f"[DATASET] START Episode {ep['id']:06d}")
        base = os.path.join(FRAMES_DIR, f"episode_{ep['id']:06d}")
        os.makedirs(os.path.join(base, "main"), exist_ok=True)

    def stop_and_save_episode():
        ep["active"] = False
        steps = len(ep["states"])
        print(f"[DATASET] STOP Episode {ep['id']:06d} — {steps} steps, {ep['frames']} frames")
        if steps > 0 and ep["frames"] > 0:
            # Save parquet
            pq = write_episode_parquet(ep["id"], steps, ep["states"], ep["actions"])
            print(f"[DATASET] parquet: {pq}")
            # Convert frames to video
            mp4m, nm = convert_frames_to_video(ep["id"], "main", (IMAGE_SIZE, IMAGE_SIZE))
            if mp4m:
                print(f"[DATASET] video main: {mp4m}  ({nm} frames)")
            update_meta_files()
        ep["images"].clear()
        ep["states"].clear()
        ep["actions"].clear()
        ep["frames"] = 0
        cleanup_memory()

    # Loop rates
    print("\nStarting camera visualization + dataset recording (press 'q' to quit, 'd' to delete latest episode)…")
    print(f"Dataset will be saved to: {DATASET_DIR}/")
    print(f"Format: LeRobot/Gr00t (videos/, data/, meta/)")
    print(f"Image processing: Crop center {CROP_SIZE}x{CROP_SIZE}, resize to {IMAGE_SIZE}x{IMAGE_SIZE}")
    TELEOP_UPDATE_RATE = 100
    CAMERA_CAPTURE_RATE = 30
    DISPLAY_UPDATE_RATE = 30
    teleop_interval = 1.0 / TELEOP_UPDATE_RATE
    camera_interval = 1.0 / CAMERA_CAPTURE_RATE
    display_interval = 1.0 / DISPLAY_UPDATE_RATE
    last_teleop_time = last_camera_time = last_display_time = 0

    try:
        while True:
            now = time.time()

            # Echo + start/stop flag (index 4)
            data_from_echo = None
            if now - last_teleop_time >= teleop_interval and device:
                last_teleop_time = now
                try:
                    data_from_echo = device.read_pose_rad(dof_count=7, read_force_sensor=False)
                except Exception:
                    data_from_echo = None

                if data_from_echo is not None and len(data_from_echo) > 4:
                    start_flag = bool(data_from_echo[4])
                    if start_flag and not ep["active"]:
                        start_episode()
                    elif (not start_flag) and ep["active"]:
                        stop_and_save_episode()

                if data_from_echo is not None:
                    provide_teleoperation_right_arm_only(right_arm, right_base_pose, data_from_echo, binary_gripper_pose, gripper_config)

            # Camera reads (RGB only)
            if now - last_camera_time >= camera_interval:
                last_camera_time = now
                frame_main = None

                # MAIN
                try:
                    if isinstance(main_camera, RealSenseCamera):
                        frame_main = main_camera.get_frame(depth=False)  # BGR np.array
                    else:
                        frame_main = main_camera.get_frame()
                except Exception as e:
                    print(f"[MAIN] RealSense read error: {e}")
                    try:
                        if isinstance(main_camera, RealSenseCamera):
                            main_camera.recover()
                            print("[MAIN] RealSense pipeline restarted.")
                    except Exception as e2:
                        print(f"[MAIN] Recovery failed: {e2}")
                    frame_main = None

                # Record step if active and main available
                if ep["active"] and frame_main is not None:
                    # Process frame: crop 720x720 center, resize to 256x256
                    frame_processed = process_frame_for_gr00t(frame_main)
                    
                    if frame_processed is not None:
                        # Build 7-d state: right arm 6 joints + 1 gripper
                        state = np.zeros(7, dtype=np.float32)
                        try:
                            if right_arm and hasattr(right_arm, "get_current_joint_angles"):
                                rj = right_arm.get_current_joint_angles()
                                if rj is not None: state[:6] = rj
                            if right_arm and hasattr(right_arm, "get_current_gripper_pose"):
                                rg = right_arm.get_current_gripper_pose()
                                if rg is not None: 
                                    # Normalize gripper to 0-1 range (0=open, 1=closed)
                                    gripper_val = float(rg[0] if hasattr(rg, "__iter__") else rg)
                                    if gripper_val > 100:  # Likely 0-255 range
                                        state[6] = np.clip(gripper_val / 255.0, 0.0, 1.0)
                                    else:  # Likely 5-155 range
                                        state[6] = np.clip((gripper_val - 5) / 150.0, 0.0, 1.0)
                        except Exception as e:
                            print(f"[DATASET] get robot states error: {e}")

                        # Action is the target state (same as state for now)
                        action = state.copy()

                        # Save processed frame to disk
                        ep_dir = os.path.join(FRAMES_DIR, f"episode_{ep['id']:06d}")
                        main_dir = os.path.join(ep_dir, "main")
                        os.makedirs(main_dir, exist_ok=True)

                        idx = ep["frames"]
                        fname = f"episode_{ep['id']:06d}_frame_{idx:06d}.jpg"
                        cv2.imwrite(os.path.join(main_dir, fname), frame_processed)

                        # Store data
                        ep["images"].append(frame_processed.copy())
                        ep["states"].append(state)
                        ep["actions"].append(action)
                        ep["frames"] += 1

                        if (ep["frames"] % 200) == 0:
                            mu = check_memory_usage()
                            if mu > 80:
                                print(f"[DATASET] High memory {mu:.1f}%, GC…")
                            cleanup_memory()

            # Display + key handling
            if GUI_AVAILABLE and now - last_display_time >= display_interval:
                last_display_time = now
                if 'frame_main' in locals() and frame_main is not None:
                    # Process frame for display
                    frame_display = process_frame_for_gr00t(frame_main)
                    if frame_display is not None:
                        # Show recording status
                        status_text = f"Recording: Episode {ep['id']:06d} - Frame {ep['frames']}" if ep["active"] else "Idle"
                        cv2.putText(frame_display, status_text, (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ep["active"] else (0, 0, 255), 2)
                        cv2.putText(frame_display, f"Size: {IMAGE_SIZE}x{IMAGE_SIZE} (Gr00t)", (10, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.imshow("Main (RealSense RGB) - Gr00t Format - Right Arm Only", frame_display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Camera feeds stopped by user.")
                    break
                elif key == ord('d'):
                    delete_most_recent_episode(ep)

            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C)")
    except Exception as e:
        print(f"Critical error in main loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nCleaning up resources...")
        # finalize active episode
        try:
            if ep["active"] and ep["frames"] > 0:
                print(f"[DATASET] Finalizing Episode {ep['id']:06d} on exit…")
                stop_and_save_episode()
        except Exception as e:
            print(f"[DATASET] finalize error: {e}")

        # Release cameras
        try:
            if main_camera and hasattr(main_camera, "release"):
                main_camera.release()
                print("[CLEANUP] Released main_camera")
        except Exception as e:
            print(f"[CLEANUP] main_camera release error: {e}")

        cv2.destroyAllWindows()
        cleanup_memory()
        print("Dataset collection and camera visualization ended.")


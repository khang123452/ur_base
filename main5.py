
import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
import time
import json
import cv2
import pandas as pd
import gc
import platform
import glob
import sys
import re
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

# ---------- Paths & constants ----------
FRAMES_DIR = "temp_frames"
DATASET_DIR = "masha/share_left_book"
DATA_CHUNK = os.path.join(DATASET_DIR, "data", "chunk-000")
VIDEO_MAIN_DIR = os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_main")
VIDEO_LW_DIR = os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_left_wrist")
VIDEO_RW_DIR = os.path.join(DATASET_DIR, "videos", "chunk-000", "camera_right_wrist")
META_DIR = os.path.join(DATASET_DIR, "meta")

for p in (FRAMES_DIR, DATASET_DIR, DATA_CHUNK, VIDEO_MAIN_DIR, VIDEO_LW_DIR, VIDEO_RW_DIR, META_DIR):
    os.makedirs(p, exist_ok=True)

# Target sizes on disk
MAIN_W, MAIN_H = 1280, 720         # RealSense RGB
WRIST_W, WRIST_H = 640, 480        # C930e (left) & C920 (right)
FPS_VIDEO = 30
CURRENT_TASK = "Bimanual teleoperation via Echo (RGB only)"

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
    main_id = left_id = right_id = None
    for d in devs:
        n = (d["name"] or "").lower()
        if "realsense" in n and main_id is None:
            main_id = d["idx"]
        elif "c930" in n and left_id is None:
            left_id = d["idx"]
        elif "c920" in n and right_id is None:
            right_id = d["idx"]
    return main_id, left_id, right_id

def probe_cv2_index(idx, width=WRIST_W, height=WRIST_H, prefer_mjpg=True, tries=8):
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

# ---------- Teleop ----------
def provide_teleoperation(left_arm, right_arm, left_base_pose, right_base_pose, data_from_echo):
    global gripper_open
    if data_from_echo is None:
        return
    left_arm_position = data_from_echo[0]
    left_gripper_position = 5 if gripper_open else 155
    right_arm_position = data_from_echo[1]
    right_gripper_position = 5 if gripper_open else 155
    sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0

    if sensitivity_mode == 0:
        left_arm_new_position = left_base_pose + left_arm_position
        right_arm_new_position = right_base_pose + right_arm_position
    elif sensitivity_mode == 1:
        left_arm_new_position = left_base_pose + left_arm_position / 1.25
        right_arm_new_position = right_base_pose + right_arm_position / 1.25
    else:
        left_arm_new_position = left_base_pose + left_arm_position / 1.75
        right_arm_new_position = right_base_pose + right_arm_position / 1.75

    if left_arm is not None:
        left_arm.move_to_pose(joints_positions=left_arm_new_position, gripper_position=left_gripper_position)
    if right_arm is not None:
        right_arm.move_to_pose(joints_positions=right_arm_new_position, gripper_position=right_gripper_position)

# ---------- Dataset helpers ----------
EPISODE_NAME_RE = re.compile(r"^episode_(\d{6})$")

def next_episode_number():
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

def convert_frames_to_video(episode_num, camera_key, target_size):
    """
    camera_key in {'main','left_wrist','right_wrist'}
    target_size = (w, h)
    """
    ep = f"episode_{episode_num:06d}"
    frames_dir = os.path.join(FRAMES_DIR, ep, camera_key)
    files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith(".jpg")]) if os.path.exists(frames_dir) else []
    if not files:
        return None, 0

    w, h = target_size
    # pick out dir
    out_dir = VIDEO_MAIN_DIR if camera_key == "main" else (VIDEO_LW_DIR if camera_key == "left_wrist" else VIDEO_RW_DIR)
    out_path = os.path.join(out_dir, f"{ep}.mp4")
    os.makedirs(out_dir, exist_ok=True)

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

def write_episode_parquet(episode_num, steps, states_list, actions_list, have_lw, have_rw):
    """
    LeRobot-like: one row per step; store relative frame names per camera.
    Columns:
      - episode_id, step_id, action, observation.state
      - observation.images.main
      - observation.images.left_wrist (if available)
      - observation.images.right_wrist (if available)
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
        if have_lw:
            row["observation.images.left_wrist"] = f"{ep}_frame_{i:06d}.jpg"
        if have_rw:
            row["observation.images.right_wrist"] = f"{ep}_frame_{i:06d}.jpg"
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

def update_meta_files(have_lw, have_rw):
    if os.path.exists(DATA_CHUNK):
        n_eps = len([f for f in os.listdir(DATA_CHUNK) if f.endswith(".parquet")])
    else:
        n_eps = 0

    features = {
        "observation.state": {"dtype": "float32", "shape": [14]},
        "action": {"dtype": "float32", "shape": [14]},
        "observation.images.main": {"dtype": "image_jpg", "shape": [MAIN_H, MAIN_W, 3]},
    }
    if have_lw:
        features["observation.images.left_wrist"] = {"dtype": "image_jpg", "shape": [WRIST_H, WRIST_W, 3]}
    if have_rw:
        features["observation.images.right_wrist"] = {"dtype": "image_jpg", "shape": [WRIST_H, WRIST_W, 3]}

    info = {
        "dataset_name": "bimanual_data",
        "version": "3.0.0",
        "description": "LeRobot-style dataset with dual UR3 and three RGB cameras (no depth)",
        "num_episodes": n_eps,
        "created_at": time.time(),
        "features": features,
        "camera_config": {
            "camera_main": "Intel RealSense RGB (1280x720)",
            "camera_left_wrist": "Logitech C930e (640x480)",
            "camera_right_wrist": "Logitech C920 (640x480)"
        },
        "robot_config": {
            "left_arm": "UR3 + Robotiq 2F-85",
            "right_arm": "UR3 + Robotiq 2F-85"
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

def delete_episode(ep_id):
    """Delete parquet, videos, and temp_frames for a specific episode id."""
    ep = f"episode_{ep_id:06d}"
    # parquet
    pq = os.path.join(DATA_CHUNK, f"{ep}.parquet")
    if os.path.exists(pq):
        os.remove(pq)
        print(f"[DELETE] Removed {pq}")
    # videos
    for vdir in (VIDEO_MAIN_DIR, VIDEO_LW_DIR, VIDEO_RW_DIR):
        vp = os.path.join(vdir, f"{ep}.mp4")
        if os.path.exists(vp):
            os.remove(vp)
            print(f"[DELETE] Removed {vp}")
    # frames
    ep_dir = os.path.join(FRAMES_DIR, ep)
    if os.path.exists(ep_dir):
        shutil.rmtree(ep_dir, ignore_errors=True)
        print(f"[DELETE] Removed {ep_dir}")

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
    main_id_guess, left_id, right_id = choose_indices(devs)
    print(f"Chosen main (RealSense): {main_id_guess}")
    print(f"Left wrist (C930e): {left_id}")
    print(f"Right wrist (C920): {right_id}\n")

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

    # Wrist cams (we'll resize on save to 640x480)
    left_wrist_camera = None
    right_wrist_camera = None
    have_lw = have_rw = False

    if left_id is not None:
        try:
            left_wrist_camera = WebCamera(left_id)
            have_lw = True
            print(f"Left wrist camera (C930e) on /dev/video{left_id}")
        except Exception as e:
            print(f"⚠️  Left wrist (C930e) failed: {e}")
    if right_id is not None:
        try:
            right_wrist_camera = WebCamera(right_id)
            have_rw = True
            print(f"Right wrist camera (C920) on /dev/video{right_id}")
        except Exception as e:
            print(f"⚠️  Right wrist (C920) failed: {e}")

    # Robots
    left_ip = "192.168.88.40"
    right_ip = "192.168.88.56"
    binary_gripper_pose = True
    gripper_config = {"gripper_opened_pose": 5, "gripper_closed_pose": 155, "gripper_pose_threshold": 150}
    left_base_pose = np.array([1.127e-03, -1.5973, -1.5966, 3.1369, -1.5752, -3.0376])
    right_base_pose = np.array([1.427e-03, -1.5621,  1.5880, 0.00954, 1.5737, -3.0957])

    print("Initializing robots...")
    try:
        left_arm = UR3Teleop(ip=left_ip, base_pose=left_base_pose, lookahead_time=0.1, gain=200,
                             binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
        print("Left arm initialized successfully")
    except Exception as e:
        print(f"⚠️  Left arm init failed: {e}")
        left_arm = None
    try:
        right_arm = UR3Teleop(ip=right_ip, base_pose=right_base_pose, lookahead_time=0.1, gain=200,
                              binary_gripper_pose=binary_gripper_pose, gripper_config=gripper_config, use_gripper=True)
        print("Right arm initialized successfully")
    except Exception as e:
        print(f"⚠️  Right arm init failed: {e}")
        right_arm = None

    # Episode state (no nonlocal/global)
    ep = {
        "active": False,
        "id": next_episode_number(),
        "actions": [],
        "states": [],
        "frames": 0
    }

    # Gripper state
    gripper_open = False

    def start_episode():
        ep["active"] = True
        ep["id"] = next_episode_number()
        ep["actions"] = []
        ep["states"] = []
        ep["frames"] = 0
        print(f"[DATASET] START Episode {ep['id']:06d}")
        base = os.path.join(FRAMES_DIR, f"episode_{ep['id']:06d}")
        os.makedirs(os.path.join(base, "main"), exist_ok=True)
        if have_lw: os.makedirs(os.path.join(base, "left_wrist"), exist_ok=True)
        if have_rw: os.makedirs(os.path.join(base, "right_wrist"), exist_ok=True)

    def stop_and_save_episode():
        ep["active"] = False
        steps = len(ep["actions"])
        print(f"[DATASET] STOP Episode {ep['id']:06d} — {steps} steps, {ep['frames']} frames")
        if steps > 0 and ep["frames"] > 0:
            pq = write_episode_parquet(ep["id"], steps, ep["states"], ep["actions"], have_lw, have_rw)
            print(f"[DATASET] parquet: {pq}")
            mp4m, nm = convert_frames_to_video(ep["id"], "main", (MAIN_W, MAIN_H))
            if mp4m:
                print(f"[DATASET] video main:        {mp4m}  ({nm} frames)")
            if have_lw:
                mp4l, nl = convert_frames_to_video(ep["id"], "left_wrist", (WRIST_W, WRIST_H))
                if mp4l:
                    print(f"[DATASET] video left_wrist: {mp4l}  ({nl} frames)")
            if have_rw:
                mp4r, nr = convert_frames_to_video(ep["id"], "right_wrist", (WRIST_W, WRIST_H))
                if mp4r:
                    print(f"[DATASET] video right_wrist:{mp4r}  ({nr} frames)")
            update_meta_files(have_lw, have_rw)
        ep["actions"].clear()
        ep["states"].clear()
        ep["frames"] = 0
        cleanup_memory()

    def delete_most_recent_episode():
        if ep["active"]:
            print("[DELETE] Cannot delete while recording is active. Stop the episode first.")
            return
        last_id = latest_existing_episode_id()
        if last_id is None:
            print("[DELETE] No episodes to delete.")
            return
        print(f"[DELETE] Deleting most recent episode: {last_id:06d}")
        delete_episode(last_id)
        update_meta_files(have_lw, have_rw)

    # Loop rates
    print("\nStarting camera visualization + dataset recording (press 'q' to quit, 'r' to delete latest episode)…")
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
                    provide_teleoperation(left_arm, right_arm, left_base_pose, right_base_pose, data_from_echo)

            # Camera reads (RGB only)
            if now - last_camera_time >= camera_interval:
                last_camera_time = now
                frame_main = frame_lw = frame_rw = None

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

                # Left wrist
                if have_lw and left_wrist_camera:
                    try:
                        frame_lw = left_wrist_camera.get_frame()
                    except Exception as e:
                        print(f"[LEFT WRIST C930e] read error: {e}")
                        frame_lw = None

                # Right wrist
                if have_rw and right_wrist_camera:
                    try:
                        frame_rw = right_wrist_camera.get_frame()
                    except Exception as e:
                        print(f"[RIGHT WRIST C920] read error: {e}")
                        frame_rw = None

                # Record step if active and main available (require main as key stream)
                if ep["active"] and frame_main is not None:
                    # Build 14-d state
                    state = np.zeros(14, dtype=np.float32)
                    try:
                        if left_arm and hasattr(left_arm, "get_current_joint_angles"):
                            lj = left_arm.get_current_joint_angles()
                            if lj is not None: state[:6] = lj
                        if left_arm and hasattr(left_arm, "get_current_gripper_pose"):
                            lg = left_arm.get_current_gripper_pose()
                            if lg is not None: state[6] = float(lg[0] if hasattr(lg, "__iter__") else lg)
                        if right_arm and hasattr(right_arm, "get_current_joint_angles"):
                            rj = right_arm.get_current_joint_angles()
                            if rj is not None: state[7:13] = rj
                        if right_arm and hasattr(right_arm, "get_current_gripper_pose"):
                            rg = right_arm.get_current_gripper_pose()
                            if rg is not None: state[13] = float(rg[0] if hasattr(rg, "__iter__") else rg)
                    except Exception as e:
                        print(f"[DATASET] get robot states error: {e}")

                    action = np.zeros(14, dtype=np.float32)  # placeholder

                    # Ensure target sizes
                    if frame_main is not None and (frame_main.shape[1] != MAIN_W or frame_main.shape[0] != MAIN_H):
                        frame_main = cv2.resize(frame_main, (MAIN_W, MAIN_H))
                    if frame_lw is not None and (frame_lw.shape[1] != WRIST_W or frame_lw.shape[0] != WRIST_H):
                        frame_lw = cv2.resize(frame_lw, (WRIST_W, WRIST_H))
                    if frame_rw is not None and (frame_rw.shape[1] != WRIST_W or frame_rw.shape[0] != WRIST_H):
                        frame_rw = cv2.resize(frame_rw, (WRIST_W, WRIST_H))

                    # Save frames
                    ep_dir = os.path.join(FRAMES_DIR, f"episode_{ep['id']:06d}")
                    main_dir = os.path.join(ep_dir, "main")
                    lw_dir   = os.path.join(ep_dir, "left_wrist")
                    rw_dir   = os.path.join(ep_dir, "right_wrist")
                    os.makedirs(main_dir, exist_ok=True)
                    if have_lw: os.makedirs(lw_dir, exist_ok=True)
                    if have_rw: os.makedirs(rw_dir, exist_ok=True)

                    idx = ep["frames"]
                    fname = f"episode_{ep['id']:06d}_frame_{idx:06d}.jpg"
                    cv2.imwrite(os.path.join(main_dir, fname), frame_main)
                    if have_lw and frame_lw is not None:
                        cv2.imwrite(os.path.join(lw_dir,   fname), frame_lw)
                    if have_rw and frame_rw is not None:
                        cv2.imwrite(os.path.join(rw_dir,   fname), frame_rw)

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
                    cv2.imshow("Main (RealSense RGB 1280x720)", frame_main)
                if have_lw and frame_lw is not None:
                    cv2.imshow("Left Wrist (C930e 640x480)", frame_lw)
                if have_rw and frame_rw is not None:
                    cv2.imshow("Right Wrist (C920 640x480)", frame_rw)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Camera feeds stopped by user.")
                    break
                elif key == ord('r'):
                    delete_most_recent_episode()
                elif key == ord('g'):
                    gripper_open = not gripper_open
                    print(f"Gripper {'open' if gripper_open else 'closed'}")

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
        for nm, cam in {
            "main_camera": main_camera,
            "left_wrist_camera": left_wrist_camera,
            "right_wrist_camera": right_wrist_camera,
        }.items():
            try:
                if cam and hasattr(cam, "release"):
                    cam.release()
                    print(f"[CLEANUP] Released {nm}")
            except Exception as e:
                print(f"[CLEANUP] {nm} release error: {e}")

        cv2.destroyAllWindows()
        cleanup_memory()
        print("Dataset collection and camera visualization ended.")

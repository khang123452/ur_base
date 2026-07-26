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
import h5py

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
DATASET_DIR = "single_right_data"
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ACT Dataset format constants
IMAGE_SIZE = 224  # ACT format requires 224x224 images
MAIN_W, MAIN_H = 1280, 720  # RealSense RGB capture size (will be resized to 224x224)
FPS_CAPTURE = 30
CURRENT_TASK = "Right arm teleoperation only (ACT format)"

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

# ---------- Teleop (Right arm only) ----------
def provide_teleoperation_right_arm_only(right_arm, right_base_pose, data_from_echo):
    """
    Provide teleoperation for right arm only.
    
    Args:
        right_arm: Right arm UR3Teleop object
        right_base_pose: Base pose for right arm
        data_from_echo: Data from Echo device [left_arm_position, right_arm_position, left_gripper, right_gripper, start_collection, sensitivity_mode]
    """
    global gripper_open
    if data_from_echo is None:
        return
    
    # Extract right arm data from Echo device
    right_arm_position = data_from_echo[1]  # Right arm position (index 1)
    right_gripper_position = 5 if gripper_open else 155
    sensitivity_mode = data_from_echo[5] if len(data_from_echo) > 5 else 0

    # Apply sensitivity mode
    if sensitivity_mode == 0:
        right_arm_new_position = right_base_pose + right_arm_position
    elif sensitivity_mode == 1:
        right_arm_new_position = right_base_pose + right_arm_position / 1.25
    else:
        right_arm_new_position = right_base_pose + right_arm_position / 1.75

    # Move right arm only
    if right_arm is not None:
        right_arm.move_to_pose(joints_positions=right_arm_new_position, gripper_position=right_gripper_position)

# ---------- Dataset helpers (ACT HDF5 format) ----------
EPISODE_NAME_RE = re.compile(r"^episode_(\d+)$")

def next_episode_number():
    """Find the next available episode number by checking existing HDF5 files."""
    episodes = set()
    if os.path.exists(PROCESSED_DIR):
        for f in os.listdir(PROCESSED_DIR):
            if f.startswith("episode_") and f.endswith(".h5"):
                try:
                    # Extract episode number from filename like "episode_0.h5"
                    episode_num = int(f.split("_")[1].split(".")[0])
                    episodes.add(episode_num)
                except (ValueError, IndexError):
                    pass
    return (max(episodes) + 1) if episodes else 0

def save_episode_hdf5(episode_num, images, qpos_list, actions_list):
    """
    Save episode data in ACT HDF5 format.
    
    Args:
        episode_num: Episode number
        images: List of RGB images (will be resized to 224x224)
        qpos_list: List of qpos arrays (N, 7) - 6 joints + 1 gripper for right arm
        actions_list: List of action arrays (N, 7) - same format
    """
    if len(images) == 0 or len(qpos_list) == 0 or len(actions_list) == 0:
        print(f"[HDF5] Skipping episode {episode_num}: no data collected")
        return None
    
    if len(images) != len(qpos_list) or len(images) != len(actions_list):
        print(f"[HDF5] Warning: Mismatched lengths - images:{len(images)}, qpos:{len(qpos_list)}, actions:{len(actions_list)}")
        min_len = min(len(images), len(qpos_list), len(actions_list))
        images = images[:min_len]
        qpos_list = qpos_list[:min_len]
        actions_list = actions_list[:min_len]
    
    N = len(images)
    episode_path = os.path.join(PROCESSED_DIR, f"episode_{episode_num}.h5")
    
    try:
        with h5py.File(episode_path, 'w') as f:
            # Prepare images array: resize to 224x224 and convert BGR to RGB
            images_array = np.zeros((N, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            for i, img in enumerate(images):
                # Resize to 224x224
                img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                # Convert BGR to RGB (OpenCV uses BGR, ACT expects RGB)
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                images_array[i] = img_rgb
            
            # Create observations group
            obs_group = f.create_group('observations')
            images_group = obs_group.create_group('images')
            images_group.create_dataset('top', data=images_array, dtype=np.uint8)
            
            # Create qpos dataset (N, 7) - right arm 6 joints + 1 gripper
            qpos_array = np.array(qpos_list, dtype=np.float32)
            obs_group.create_dataset('qpos', data=qpos_array, dtype=np.float32)
            
            # Create action dataset (N, 7)
            actions_array = np.array(actions_list, dtype=np.float32)
            f.create_dataset('action', data=actions_array, dtype=np.float32)
        
        print(f"[HDF5] Saved episode {episode_num}: {episode_path} ({N} timesteps)")
        return episode_path
    except Exception as e:
        print(f"[HDF5] Error saving episode {episode_num}: {e}")
        import traceback
        traceback.print_exc()
        return None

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
        main_camera = RealSenseCamera(width=MAIN_W, height=MAIN_H, capture_frequency=FPS_CAPTURE)  # RGB only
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
        "qpos": [],
        "actions": [],
        "frames": 0
    }

    # Gripper state
    gripper_open = False

    def start_episode():
        ep["active"] = True
        ep["id"] = next_episode_number()
        ep["images"] = []
        ep["qpos"] = []
        ep["actions"] = []
        ep["frames"] = 0
        print(f"[DATASET] START Episode {ep['id']}")

    def stop_and_save_episode():
        ep["active"] = False
        steps = len(ep["qpos"])
        print(f"[DATASET] STOP Episode {ep['id']} — {steps} steps, {ep['frames']} frames")
        if steps > 0 and ep["frames"] > 0:
            h5_path = save_episode_hdf5(ep["id"], ep["images"], ep["qpos"], ep["actions"])
            if h5_path:
                print(f"[DATASET] HDF5 saved: {h5_path}")
        ep["images"].clear()
        ep["qpos"].clear()
        ep["actions"].clear()
        ep["frames"] = 0
        cleanup_memory()

    # Loop rates
    print("\nStarting camera visualization + dataset recording (press 'q' to quit)…")
    print(f"Dataset will be saved to: {PROCESSED_DIR}/")
    print(f"Format: ACT HDF5 (episode_N.h5 with observations/images/top, observations/qpos, action)")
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
                    provide_teleoperation_right_arm_only(right_arm, right_base_pose, data_from_echo)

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
                    # Build 7-d qpos: right arm 6 joints + 1 gripper
                    qpos = np.zeros(7, dtype=np.float32)
                    try:
                        if right_arm and hasattr(right_arm, "get_current_joint_angles"):
                            rj = right_arm.get_current_joint_angles()
                            if rj is not None: qpos[:6] = rj
                        if right_arm and hasattr(right_arm, "get_current_gripper_pose"):
                            rg = right_arm.get_current_gripper_pose()
                            if rg is not None: 
                                # Normalize gripper to 0-1 range (0=open, 1=closed)
                                gripper_val = float(rg[0] if hasattr(rg, "__iter__") else rg)
                                # Map from [0, 255] or [5, 155] to [0, 1]
                                if gripper_val > 100:  # Likely 0-255 range
                                    qpos[6] = np.clip(gripper_val / 255.0, 0.0, 1.0)
                                else:  # Likely 5-155 range
                                    qpos[6] = np.clip((gripper_val - 5) / 150.0, 0.0, 1.0)
                    except Exception as e:
                        print(f"[DATASET] get robot states error: {e}")

                    # Action is the target state (same as qpos for now, or can be computed from velocity)
                    action = qpos.copy()

                    # Ensure target size for display (will be resized to 224x224 in HDF5)
                    if frame_main.shape[1] != MAIN_W or frame_main.shape[0] != MAIN_H:
                        frame_main = cv2.resize(frame_main, (MAIN_W, MAIN_H))

                    # Store data
                    ep["images"].append(frame_main.copy())
                    ep["qpos"].append(qpos)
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
                    # Show recording status
                    status_text = f"Recording: Episode {ep['id']} - Frame {ep['frames']}" if ep["active"] else "Idle"
                    frame_display = frame_main.copy()
                    cv2.putText(frame_display, status_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if ep["active"] else (0, 0, 255), 2)
                    cv2.imshow("Main (RealSense RGB 1280x720) - Right Arm Only", frame_display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Camera feeds stopped by user.")
                    break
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
                print(f"[DATASET] Finalizing Episode {ep['id']} on exit…")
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


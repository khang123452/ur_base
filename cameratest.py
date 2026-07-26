# camera_picker_plus.py
import os, glob, platform, time
import cv2

# Quiet down OpenCV logging during probe
try:
    if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

IS_LINUX = platform.system().lower() == "linux"

def list_sysfs_devices():
    """Return [{'idx':int,'name':str,'path':str}] from /sys/class/video4linux (Linux)."""
    devs = []
    if not IS_LINUX:
        return devs
    for name_file in glob.glob("/sys/class/video4linux/video*/name"):
        vdir = os.path.dirname(name_file)
        try:
            idx = int(os.path.basename(vdir).replace("video", ""))
        except ValueError:
            continue
        try:
            with open(name_file, "r") as f:
                cam_name = f.read().strip()
        except Exception:
            cam_name = ""
        devs.append({"idx": idx, "name": cam_name, "path": f"/dev/video{idx}"})
    return sorted(devs, key=lambda d: d["idx"])

def probe_cv2(index, w=640, h=480):
    """Try to open a camera index and grab a frame via OpenCV."""
    api = cv2.CAP_V4L2 if IS_LINUX else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        cap.release()
        return False, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return False, None
    size = (frame.shape[1], frame.shape[0])
    cap.release()
    return True, size

def list_usable_indices():
    """Return dict idx -> {'name': str, 'size': (w,h)} for indices that produce frames."""
    found = {}
    devs = list_sysfs_devices()
    if not devs:  # Non-Linux fallback: probe first 12 indices
        candidates = list(range(12))
        names = {}
    else:
        candidates = [d["idx"] for d in devs]
        names = {d["idx"]: d["name"] for d in devs}

    for idx in candidates:
        ok, size = probe_cv2(idx)
        if ok:
            found[idx] = {"name": names.get(idx, ""), "size": size}
    return found

def stream_cv2(index, w=None, h=None):
    api = cv2.CAP_V4L2 if IS_LINUX else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        print(f"[!] Could not open camera index {index}")
        return
    if w and h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    print(f"Streaming /dev/video{index} … press 'q' to quit.")
    last = time.time(); frames = 0; fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[!] Failed to read frame.")
            break
        frames += 1
        now = time.time()
        if now - last >= 1.0:
            fps = frames / (now - last)
            frames = 0
            last = now
        overlay = f"/dev/video{index}  {frame.shape[1]}x{frame.shape[0]}  {fps:.1f} FPS"
        cv2.putText(frame, overlay, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.imshow(f"Camera {index}", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def stream_realsense_color(width=640, height=480, fps=30):
    """Stream RealSense color using pyrealsense2 (RGB)."""
    try:
        import pyrealsense2 as rs
    except Exception as e:
        print("pyrealsense2 not available:", e)
        return
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    try:
        pipeline.start(config)
    except Exception as e:
        print("Failed to start RealSense pipeline:", e)
        return

    print("Streaming RealSense color … press 'q' to quit.")
    last = time.time(); frames = 0; rt_fps = 0.0
    win = "RealSense Color"
    try:
        while True:
            frameset = pipeline.wait_for_frames(5000)
            cf = frameset.get_color_frame()
            if not cf:
                continue
            frame = cv2.cvtColor(
                cv2.resize(
                    cv2.imdecode(
                        None,  # not used, just keeping structure clear
                        1
                    ), (width, height)
                ), cv2.COLOR_BGR2RGB
            )
            # Simpler: use data directly
            import numpy as np
            frame = np.asanyarray(cf.get_data())

            frames += 1
            now = time.time()
            if now - last >= 1.0:
                rt_fps = frames / (now - last)
                frames = 0
                last = now
            cv2.putText(frame, f"RealSense Color  {frame.shape[1]}x{frame.shape[0]}  {rt_fps:.1f} FPS",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

def main():
    while True:
        usable = list_usable_indices()
        print("\nUsable cameras via OpenCV:")
        if not usable:
            print("  (none)")
        else:
            for idx in sorted(usable.keys()):
                nm = usable[idx]["name"]
                w, h = usable[idx]["size"]
                label = f"/dev/video{idx}" if IS_LINUX else f"index {idx}"
                if nm:
                    print(f"  [{idx}] {label}  —  {nm}  —  {w}x{h}")
                else:
                    print(f"  [{idx}] {label}  —  {w}x{h}")

        print("\nEnter camera index to stream, 'rs' for RealSense color, 'r' to rescan, or 'q' to quit.")
        choice = input("> ").strip().lower()
        if choice == "q":
            break
        if choice == "r":
            continue
        if choice == "rs":
            # Stream RealSense color via SDK
            res = input("RealSense WxH (default 640x480): ").strip().lower() or "640x480"
            try:
                W, H = map(int, res.replace(" ", "").split("x"))
            except Exception:
                W, H = 640, 480
            stream_realsense_color(W, H, 30)
            continue

        # OpenCV stream by index
        try:
            idx = int(choice)
        except Exception:
            print("Please enter an integer index, 'rs', 'r', or 'q'.")
            continue

        res = input("Optional WxH (e.g. 1280x720). Enter to use default: ").strip().lower()
        W = H = None
        if res:
            try:
                W, H = map(int, res.replace(" ", "").split("x"))
            except Exception:
                print("Invalid WxH; using default capture size.")
                W = H = None
        stream_cv2(idx, W, H)

if __name__ == "__main__":
    main()

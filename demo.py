import time
import cv2
import torch
from ultralytics import YOLO

# Configuration
MODEL_NAME = "yolov10n.pt"
FRAME_WIDTH = 640       # Requested capture width 
FRAME_HEIGHT = 640      # Requested capture height 
IMG_SIZE = 640          # Size the frame is resized to before going into the network
CONF_THRESHOLD = 0.45   # Detections below this confidence are discarded

# Draw a semi-transparent box with info: model, GPU, FPS and inference time
def draw_hud(frame, lines):
    box_w = 300
    box_h = 80

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    # Print each line 
    for idx, (text, color) in enumerate(lines):
        y = 32 + idx * 22
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 2, cv2.LINE_AA)


# Scan camera indexes and let the user pick one if more than one works
def search_for_cams(max_index=10):
    cams = []

    for i in range(max_index):
        cap = cv2.VideoCapture(i)

        if cap.isOpened():
            # check if opened camera delivers frames
            ret, _ = cap.read()
            if ret:
                cams.append(i)
        cap.release()

    if not cams:
        print("There is no available camera.")
        return None

    if len(cams) == 1:
        cam_idx = cams[0]
        print(f"Found one available camera with index: {cam_idx}.")
        return cam_idx

    print(f"Found multiple available cameras: {cams}.")
    while True:
        try:
            cam_idx = int(input("Choose one: "))
            if cam_idx in cams:
                return cam_idx
            else:
                print("Wrong index.")
        except ValueError:
            print("Enter a valid index.")


def main():
    if torch.cuda.is_available():
        device = 0
        device_name = torch.cuda.get_device_name(0).replace("GPU:", "")
    else:
        device = "cpu"
        device_name = "CPU"
        print("[INFO] No CUDA GPU found, running on CPU.")

    print(f"[INFO] Loading {MODEL_NAME} on {device_name}...")
    model = YOLO(MODEL_NAME)

    cam_idx = search_for_cams()
    if cam_idx is None:
        raise RuntimeError("No camera found.")

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Camera with given index is unavailable: {cam_idx}.")

    # Request a capture resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    window_name = "YOLO Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Timestamp of the previous iteration - needed to measure how long one full loop takes (for FPS)
    prev_time = time.perf_counter()
    smooth_fps = 0.0

    print("[INFO] Demo is running. To close it press q or ESC.")

    try:
        while True:
            # frame of image as a BGR pixel matrix, ret true if the read succeeded
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Can't get frame.")
                break

            results = model.predict(
                source=frame,
                device=device,
                conf=CONF_THRESHOLD,
                imgsz=IMG_SIZE,
                verbose=False,
            )
            res = results[0]

            # Draw bounding boxes, class names and confidence scores on the image
            boxes = res.plot()

            # Measure real FPS of the whole pipeline (camera read + GPU + drawing)
            now = time.perf_counter()
            duration_time = now - prev_time 
            prev_time = now
            inst_fps = 1.0 / duration_time if duration_time > 0 else 0.0
            smooth_fps = inst_fps if smooth_fps == 0.0 else (0.85 * smooth_fps + 0.15 * inst_fps)

            inf_ms = res.speed.get("inference", 0.0)
            gpu_max_fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0

            # Show model name, active GPU and FPS on the video frame
            hud_lines = [
                (f"Model: {MODEL_NAME} | {device_name}", (80, 255, 80)),
                (f"FPS camera: {smooth_fps:.1f}", (0, 255, 255)),
                (f"GPU Inference: {inf_ms:.1f} ms ({gpu_max_fps:.0f} FPS max)", (255, 255, 255)),
            ]
            draw_hud(boxes, hud_lines)

            cv2.imshow(window_name, boxes)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped from the terminal.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
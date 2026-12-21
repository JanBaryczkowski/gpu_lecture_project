# YOLO GPU Demo

Real-time object detection from a webcam using YOLO (Ultralytics) on a GPU, with automatic CPU fallback.
The window shows bounding boxes with class names and confidence, the model name, the active device, camera FPS and pure inference time.

## Requirements
- Python 3.10+
- Webcam
- NVIDIA GPU with CUDA (optional, without it the demo runs on the CPU with much lower FPS)

## Installation
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU support install PyTorch with CUDA (pick the command for your CUDA version at https://pytorch.org/get-started/locally/). Check that it works:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
The second value should be `True`.

## Model
The demo uses `yolov10n.pt` by default.

**Automatic download (default):** nothing to do. On the first run Ultralytics downloads the weights into the project folder. An internet connection is required for that first run.

**Manual download (offline use):** download the `.pt` file from the Ultralytics assets releases (https://github.com/ultralytics/assets/releases) and put it in the project folder next to `demo.py`.

**Other models:** change `MODEL_NAME` at the top of `demo.py`, for example `yolov8n.pt` or `yolov9t.pt`. They are downloaded automatically the same way.

If loading a model fails, update the package:
```powershell
pip install -U ultralytics
```

Model weights (`*.pt`) are not stored in this repository (see `.gitignore`).

## Usage
```powershell
python demo.py
```
Press `q` or `ESC` to quit. If more than one camera is found, the program asks which one to use.

## Configuration
Edit the constants at the top of `demo.py`:

| Constant | Meaning |
|---|---|
| `MODEL_NAME` | Weights file to load |
| `FRAME_WIDTH`, `FRAME_HEIGHT` | Requested camera resolution (the driver may pick the closest supported mode) |
| `IMG_SIZE` | Size the frame is resized to before going into the network |
| `CONF_THRESHOLD` | Detections below this confidence are discarded |

## How it works
1. The program picks the GPU if CUDA is available, otherwise the CPU.
2. It scans camera indexes and opens the chosen camera with OpenCV.
3. Each frame (a BGR pixel matrix) is passed to YOLO.
4. Boxes, class names and confidence are drawn on the frame.
5. A HUD shows the model, device, camera FPS and inference time in ms.

The two numbers on the HUD mean different things. **FPS camera** measures the whole pipeline (camera read, inference, drawing) and is often limited by the camera. **Inference** is the time of the network alone, and "FPS max" is its theoretical upper limit.

## Screenshot
![demo](./images/example.png)

## License
This project uses Ultralytics YOLO, which is licensed under AGPL-3.0. See https://github.com/ultralytics/ultralytics.

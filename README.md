# Pose-Colab (Google Colab NVIDIA T4 Edition)

Multi-person pose estimation and position tracking ported from DirectML/Windows to **Google Colab with an NVIDIA Tesla T4 GPU** using **ONNX Runtime CUDA** (`onnxruntime-gpu[cuda,cudnn]`).

## Key Changes Made for Google Colab T4

1. **CUDA + Optional TensorRT FP16 Backend** ([pose_colab/cuda.py](pose_colab/cuda.py)):
   - Replaced Windows DirectML (`onnxruntime-directml` + DXGI COM) with **`onnxruntime-gpu[cuda,cudnn]`** (`CUDAExecutionProvider`, plus optional `--trt` `TensorrtExecutionProvider` FP16 Tensor Cores on T4 SM 7.5).
   - Calls `onnxruntime.preload_dlls(cuda=True, cudnn=True)` automatically so pip-installed CUDA 12 / cuDNN 9 libraries resolve cleanly on Colab.
   - Enables `enable_mem_pattern = True` and `arena_extend_strategy = "kSameAsRequested"` for T4's 15 GB VRAM.
   - Upgrades default model to **`yolo11s-pose`** (much higher pose accuracy than nano while still blazingly fast on a T4!).
2. **Headless Colab Compatibility & Browser-Playable H.264 Output** ([pose_colab/outputs.py](pose_colab/outputs.py), [pose_colab/sources.py](pose_colab/sources.py)):
   - Switched to **`opencv-python-headless`** (eliminates missing `libGL` / Qt GUI crashes on Colab Linux).
   - Automatically fast-transcodes OpenCV `.mp4` output to browser-playable **H.264 (`libx264`, `yuv420p`, `+faststart`)** via Colab's pre-installed `ffmpeg` so videos play inline inside Colab notebooks and Gradio.
3. **Interactive Gradio Web App Replacing Desktop Tkinter** ([pose_colab/web_ui.py](pose_colab/web_ui.py)):
   - **Live Browser Webcam → Colab T4 → Live Annotated Video + Live JSON** (solves Colab's inability to open your laptop's USB webcam via `cv2.VideoCapture(0)`).
   - **Video Upload / Google Drive Path → Inline Playable H.264 Video + Downloadable JSON / JSONL**.
   - **Live RTSP/RTMP/HTTP Stream Capture** + built-in MJPEG viewer embeddable in Colab (`display_mjpeg_iframe`).
4. **Ready-to-Run Colab Notebook** ([colab_pose_t4.ipynb](colab_pose_t4.ipynb)):
   - Configured with `accelerator: GPU` / `gpuType: T4` metadata and step-by-step cells for install, T4 benchmark, Gradio web UI, Google Drive video batching, and live streams.

## Uploading to Google Colab

Upload this folder (`clone_for_colab`) to GitHub or Google Drive (**exclude `.venv/` and `models/`** — Colab installs Linux CUDA wheels and downloads ONNX models automatically), then open **`colab_pose_t4.ipynb`** in Google Colab with **Runtime → Change runtime type → T4 GPU**.

Or run directly from a Colab cell after cloning/entering the repo:

```bash
!pip uninstall -y onnxruntime onnxruntime-directml 2>/dev/null || true
!pip install -q -r requirements.txt
!pip install -q --no-deps -e .

# Verify T4 CUDA provider & benchmark
!pose-colab devices
!pose-colab benchmark --model yolo11s-pose

# Launch Gradio web app (public HTTPS URL for live browser webcam)
!pose-colab web --share

# Batch process a video file to H.264 video + JSON skeleton positions
!pose-colab run --source /content/drive/MyDrive/match.mp4 --model yolo11m-pose \
    --output-video outputs/match_pose.mp4 --output-json outputs/match_poses.json
```

## Available Models on T4 (15 GB VRAM)

| Model | Size | Best Use Case on T4 |
|---|---|---|
| `yolo11n-pose` | ~12 MB | Maximum FPS live streams |
| `yolo11s-pose` *(default)* | ~39 MB | Real-time balance of speed & accuracy |
| `yolo11m-pose` | ~84 MB | Crowded / sports videos (e.g. volleyball) |
| `yolo11l-pose` | ~105 MB | High-accuracy offline video analysis |
| `yolo11x-pose` | ~235 MB | Maximum keypoint precision on offline jobs |
| `yolov8n/s/m-pose` | 13–106 MB | YOLOv8 pose compatibility |

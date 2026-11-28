# Pose-Colab (Google Colab NVIDIA T4 Edition)

Multi-person pose estimation and position tracking ported to **Google Colab with an NVIDIA Tesla T4 GPU** using **ONNX Runtime CUDA** (`onnxruntime-gpu[cuda,cudnn]`), featuring **direct notebook live webcam interfacing with client-side JSON skeleton overlays (no Gradio required)**.

## Live Webcam Architecture (Upload Small JPEGs → Return JSON Points Only)

Instead of streaming heavy annotated video back from Colab through Gradio, live webcams use a **thin-payload client-side overlay architecture**:

1. The client captures your webcam locally at full native HD (`1280×720` or `1920×1080 @ 30–60 FPS`).
2. Only a compact downscaled JPEG copy (e.g., `640px` wide @ Q65–70 ≈ **15–25 KB**) is uploaded to the Colab T4 notebook, with at most 1 request in flight so lag never builds up.
3. The Colab T4 runs CUDA pose estimation + tracking (~3–7 ms) and returns **ONLY lightweight JSON skeleton coordinates** (~1.5–2 KB with normalized `[0, 1]` keypoints, bounding boxes, and foot/torso anchors).
4. The client smoothly draws the skeletons directly over the crisp, full-resolution local webcam feed — cutting downstream bandwidth by **~100×** and eliminating double video compression!

### Two Direct Ways to Run Live Webcam (No Gradio)

#### Option A — Directly Inside the Colab Notebook Cell (Zero Tunnels, Zero External App)
Run Cell 3A in [colab_pose_t4.ipynb](colab_pose_t4.ipynb):
```python
from pose_colab import start_notebook_webcam
session = start_notebook_webcam(model="yolo11s-pose")
```
- Uses `google.colab.kernel.invokeFunction` directly between the browser and the Colab T4 Python kernel.
- Renders a live HTML5 `<video>` + transparent `<canvas>` skeleton overlay right inside the notebook cell, with controls for upload resolution, JPEG quality, overlay toggles, mirror flip, and client-side JSONL recording/download.

#### Option B — Local Python Client App (`client_live.py`) + Direct Notebook JSON Server
In Cell 3B of [colab_pose_t4.ipynb](colab_pose_t4.ipynb), start the HTTP/1.1 keep-alive `/infer` server + free Cloudflare Quick Tunnel (zero account or auth token needed):
```python
from pose_colab import start_colab_pose_server
server = start_colab_pose_server(model="yolo11s-pose", port=8765, tunnel="cloudflared")
```
Then on your local PC (**only needs `opencv-python` and `numpy` — no GPU, no ONNX Runtime, no Gradio**):
```powershell
python client_live.py --url https://xxxx.trycloudflare.com --source 0
```
- Captures your local webcam at **1920×1080 @ 30/60 FPS** (`--fps 60` supported) and draws T4-computed skeletons locally at full camera FPS!
- Supports saving local annotated HD video (`--output-video local.mp4`), local JSONL (`--output-jsonl poses.jsonl`), live stdout JSON piping (`--stdout-json`), and interactive hotkeys (`q` quit, `Space` pause, `b`/`k`/`g`/`l`/`h` overlay toggles, `r` reset track IDs, `s` snapshot).
- You can also open the printed `https://xxxx.trycloudflare.com` URL directly in any browser for a standalone client-side webcam overlay.

### HTTP `/infer` API Reference (For Custom Client Apps)
- `GET /health` — returns GPU info (`Tesla T4`, `using_cuda`, `frames_served`, `avg_inference_ms`) and COCO keypoint/edge metadata.
- `POST /infer` (`Content-Type: image/jpeg`, optional query params `?frame_index=0&conf=0.30&kp_conf=0.30&track=1`) — accepts raw JPEG bytes (or JSON `{"image_base64": "..."}`) and returns **JSON skeleton coordinates only**.
- `POST /reset` — resets persistent tracker IDs.
- `GET /` — built-in standalone HTML5 client-side webcam overlay page.

## Video Files & Batch Processing on Colab T4

```bash
# Install on Google Colab (Runtime -> T4 GPU)
!pip uninstall -y onnxruntime onnxruntime-directml 2>/dev/null || true
!pip install -q -r requirements.txt
!pip install -q --no-deps -e .

# Verify T4 CUDA provider & benchmark
!pose-colab devices
!pose-colab benchmark --model yolo11s-pose

# Batch process a video file -> browser-playable H.264 MP4 + JSON skeletons
!pose-colab run --source /content/drive/MyDrive/match.mp4 --model yolo11m-pose \
    --output-video outputs/match_pose.mp4 --output-json outputs/match_poses.json
```

> **Note:** Exclude `.venv/` and `models/` when uploading this folder to GitHub or Google Drive; Colab installs Linux CUDA wheels and downloads ONNX models automatically. (Optional Gradio UI remains available via `pip install gradio` and `pose-colab web --share`.)

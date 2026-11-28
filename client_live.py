"""Standalone local live webcam client (no GPU, ONNX Runtime, or Gradio needed on client PC).

Only requires `opencv-python` and `numpy` on the local machine. Captures your
webcam at full HD locally, uploads compact JPEGs to your Colab T4 notebook server,
receives ONLY JSON skeleton points, and draws the overlay locally.

Example:
    python client_live.py --url https://xxxx.trycloudflare.com --source 0
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_client_main():
    # Load pose_colab/live_client.py directly so importing this script NEVER triggers
    # onnxruntime imports from pose_colab/__init__.py on lightweight client PCs.
    module_path = Path(__file__).resolve().parent / "pose_colab" / "live_client.py"
    spec = importlib.util.spec_from_file_location("pose_colab_live_client", module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


if __name__ == "__main__":
    raise SystemExit(_load_client_main()())

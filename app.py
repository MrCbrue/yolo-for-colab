"""Launcher for Pose-Colab (launches Gradio web UI with no args, or full CLI)."""

from pose_colab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

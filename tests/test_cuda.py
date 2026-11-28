"""Tests for NVIDIA CUDA / T4 discovery, Colab detection, and session setup."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from pose_colab.colab_utils import check_t4_environment, is_colab
from pose_colab.cuda import CudaDevice, list_cuda_devices, preload_cuda_libraries, select_best_device


def test_select_best_cuda_device_prefers_highest_vram() -> None:
    mock_gpus = [
        CudaDevice(0, "Tesla T4", 15360, "7.5", "550.54.15"),
        CudaDevice(1, "NVIDIA L4", 23034, "8.9", "550.54.15"),
    ]
    best = select_best_device(mock_gpus)
    assert best is not None
    assert best.device_id == 1
    assert best.name == "NVIDIA L4"

    explicit = select_best_device(mock_gpus, preferred_id=0)
    assert explicit is not None
    assert explicit.device_id == 0
    assert explicit.name == "Tesla T4"


def test_list_cuda_devices_parses_nvidia_smi_output() -> None:
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.stdout = "0, Tesla T4, 15360, 7.5, 550.54.15\n"

    with patch("pose_colab.cuda.shutil.which", return_value="/usr/bin/nvidia-smi"), patch(
        "pose_colab.cuda.subprocess.run", return_value=fake_proc
    ):
        gpus = list_cuda_devices()
        assert len(gpus) == 1
        assert gpus[0].device_id == 0
        assert gpus[0].name == "Tesla T4"
        assert gpus[0].vram_mb == 15360
        assert gpus[0].compute_capability == "7.5"
        assert "Tesla T4" in gpus[0].display_label


def test_preload_cuda_libraries_safe() -> None:
    preload_cuda_libraries()


def test_colab_environment_check_structure() -> None:
    assert isinstance(is_colab(), bool)
    env = check_t4_environment()
    assert "onnxruntime_version" in env
    assert "available_providers" in env
    assert "cuda_ready" in env
    assert "recommended_model" in env


def test_colab_notebook_is_valid_t4_ipynb() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "colab_pose_t4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    assert len(nb["cells"]) >= 5

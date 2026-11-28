"""NVIDIA CUDA / TensorRT GPU discovery and ONNX Runtime session builder for Google Colab T4.

Prioritizes TensorRT FP16 (when explicitly enabled & installed) -> CUDAExecutionProvider
(primary backend for Colab Tesla T4 GPUs) -> safe CPU fallback (or local DirectML fallback
if tested on a Windows workstation without CUDA).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort

logger = logging.getLogger(__name__)

_DLLS_PRELOADED = False
DEFAULT_TRT_CACHE_DIR = Path(__file__).resolve().parent.parent / "trt_cache"


@dataclass(frozen=True)
class CudaDevice:
    """Represents an NVIDIA CUDA GPU reported by `nvidia-smi`."""

    device_id: int
    name: str
    vram_mb: int
    compute_capability: str
    driver_version: str

    @property
    def display_label(self) -> str:
        cc = f", SM {self.compute_capability}" if self.compute_capability else ""
        return f"[{self.device_id}] {self.name} ({self.vram_mb} MB VRAM{cc})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SessionInfo:
    """Metadata describing how an ONNX Runtime session is executing."""

    requested_provider: str
    active_providers: list[str]
    using_gpu: bool
    using_cuda: bool
    using_tensorrt: bool
    device_id: int | None
    device_name: str
    ort_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preload_cuda_libraries() -> None:
    """Preload pip-installed CUDA 12 / cuDNN 9 shared libraries for ONNX Runtime 1.20+."""
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return
    _DLLS_PRELOADED = True
    preload_fn = getattr(ort, "preload_dlls", None)
    if callable(preload_fn):
        try:
            preload_fn(cuda=True, cudnn=True)
        except Exception as exc:
            logger.debug("onnxruntime.preload_dlls skipped/failed: %s", exc)


def list_cuda_devices() -> list[CudaDevice]:
    """Query available NVIDIA GPUs via `nvidia-smi` (pre-installed on Google Colab)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []

    cmd = [
        nvidia_smi,
        "--query-gpu=index,name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
    except Exception as exc:
        logger.debug("nvidia-smi query failed: %s", exc)
        return []

    devices: list[CudaDevice] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            vram_mb = int(float(parts[2]))
            cc = parts[3] if len(parts) > 3 else ""
            drv = parts[4] if len(parts) > 4 else ""
            devices.append(
                CudaDevice(
                    device_id=idx,
                    name=name,
                    vram_mb=vram_mb,
                    compute_capability=cc,
                    driver_version=drv,
                )
            )
        except ValueError:
            continue
    return devices


def select_best_device(
    devices: list[CudaDevice] | None = None,
    preferred_id: int | None = None,
) -> CudaDevice | None:
    """Pick the requested CUDA GPU or the adapter with the highest VRAM."""
    gpus = list_cuda_devices() if devices is None else devices
    if preferred_id is not None:
        for dev in gpus:
            if dev.device_id == preferred_id:
                return dev
        return CudaDevice(
            device_id=preferred_id,
            name=f"CUDA GPU {preferred_id}",
            vram_mb=0,
            compute_capability="",
            driver_version="",
        )
    if not gpus:
        return None
    return max(gpus, key=lambda d: (d.vram_mb, -d.device_id))


def is_cuda_available() -> bool:
    """Return True if ONNX Runtime has CUDAExecutionProvider available."""
    preload_cuda_libraries()
    return "CUDAExecutionProvider" in ort.get_available_providers()


def is_tensorrt_available() -> bool:
    """Return True if ONNX Runtime has TensorrtExecutionProvider available."""
    preload_cuda_libraries()
    return "TensorrtExecutionProvider" in ort.get_available_providers()


def create_cuda_session(
    model_path: str | Path,
    device_id: int | None = None,
    force_cpu: bool = False,
    use_tensorrt: bool = False,
    cudnn_algo_search: str = "HEURISTIC",
    trt_cache_dir: Path | None = None,
    intra_op_threads: int = 0,
) -> tuple[ort.InferenceSession, SessionInfo]:
    """Create an ONNX Runtime session optimized for NVIDIA T4 CUDA (with optional TRT FP16).

    On Google Colab T4:
    - Calls `ort.preload_dlls(cuda=True, cudnn=True)` so pip CUDA 12 / cuDNN 9 libs resolve.
    - Enables `enable_mem_pattern = True` and `ORT_ENABLE_ALL` graph optimizations.
    - Uses `CUDAExecutionProvider` (and optionally `TensorrtExecutionProvider` FP16 Tensor Cores).
    - Falls back cleanly to CPU (or local DirectML if running locally on Windows) when CUDA is absent.
    """
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {model_file}")

    preload_cuda_libraries()
    available = list(ort.get_available_providers())

    def _make_options(enable_mem_pattern: bool = True) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = enable_mem_pattern
        opts.enable_cpu_mem_arena = True
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        return opts

    cuda_avail = "CUDAExecutionProvider" in available
    trt_avail = "TensorrtExecutionProvider" in available
    dml_avail = "DmlExecutionProvider" in available

    if not force_cpu and (cuda_avail or (use_tensorrt and trt_avail)):
        selected = select_best_device(preferred_id=device_id)
        resolved_id = selected.device_id if selected is not None else (device_id or 0)
        device_name = selected.name if selected is not None else f"CUDA GPU {resolved_id}"

        providers: list[Any] = []
        if use_tensorrt and trt_avail:
            cache_path = Path(trt_cache_dir) if trt_cache_dir else DEFAULT_TRT_CACHE_DIR
            cache_path.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "device_id": int(resolved_id),
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(cache_path),
                    },
                )
            )

        if cuda_avail:
            algo = cudnn_algo_search.upper()
            if algo not in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
                algo = "HEURISTIC"
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": int(resolved_id),
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": algo,
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        providers.append("CPUExecutionProvider")

        requested = "TensorrtExecutionProvider" if (use_tensorrt and trt_avail) else "CUDAExecutionProvider"
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=_make_options(enable_mem_pattern=True),
                providers=providers,
            )
            active = list(session.get_providers())
            using_trt = "TensorrtExecutionProvider" in active
            using_cuda = "CUDAExecutionProvider" in active
            if using_trt or using_cuda:
                info = SessionInfo(
                    requested_provider=requested,
                    active_providers=active,
                    using_gpu=True,
                    using_cuda=using_cuda,
                    using_tensorrt=using_trt,
                    device_id=resolved_id,
                    device_name=device_name,
                    ort_version=ort.__version__,
                )
                return session, info
            logger.warning("CUDA/TensorRT provider unavailable at session load; falling back to CPU.")
        except Exception as exc:
            logger.warning(
                "CUDA session initialization failed on device %s (%s). Falling back to CPUExecutionProvider.",
                resolved_id,
                exc,
            )

    # Helpful local-workstation fallback if tested on Windows with onnxruntime-directml.
    if not force_cpu and dml_avail:
        resolved_id = int(device_id or 0)
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=_make_options(enable_mem_pattern=False),
                providers=[("DmlExecutionProvider", {"device_id": resolved_id}), "CPUExecutionProvider"],
            )
            active = list(session.get_providers())
            if "DmlExecutionProvider" in active:
                info = SessionInfo(
                    requested_provider="CUDAExecutionProvider",
                    active_providers=active,
                    using_gpu=True,
                    using_cuda=False,
                    using_tensorrt=False,
                    device_id=resolved_id,
                    device_name=f"Local DirectML GPU {resolved_id}",
                    ort_version=ort.__version__,
                )
                return session, info
        except Exception as exc:
            logger.debug("Local DirectML fallback failed: %s", exc)

    # CPU fallback (or explicit --cpu).
    session = ort.InferenceSession(
        str(model_file),
        sess_options=_make_options(enable_mem_pattern=True),
        providers=["CPUExecutionProvider"],
    )
    active = list(session.get_providers())
    info = SessionInfo(
        requested_provider="CPUExecutionProvider" if force_cpu else "CUDAExecutionProvider",
        active_providers=active,
        using_gpu=False,
        using_cuda=False,
        using_tensorrt=False,
        device_id=None,
        device_name="CPU",
        ort_version=ort.__version__,
    )
    return session, info

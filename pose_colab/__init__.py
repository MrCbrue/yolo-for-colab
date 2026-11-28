"""Pose-Colab: Multi-person pose estimation on Google Colab NVIDIA T4 GPUs via CUDA."""

from .colab_utils import check_t4_environment, display_mjpeg_iframe, display_video, is_colab
from .cuda import (
    CudaDevice,
    SessionInfo,
    create_cuda_session,
    is_cuda_available,
    is_tensorrt_available,
    list_cuda_devices,
    select_best_device,
)
from .live_notebook import DirectNotebookWebcamSession, start_notebook_webcam
from .live_server import PoseInferenceServer, start_colab_pose_server
from .models import AVAILABLE_MODELS, list_models, resolve_model_path
from .pipeline import PipelineConfig, PipelineStats, PosePipeline
from .pose import (
    COCO_KEYPOINT_NAMES,
    COCO_SKELETON_EDGES,
    BoundingBox,
    FramePoseResult,
    Keypoint,
    PersonPose,
    PersonPosition,
    PoseEstimator,
)
from .tracker import PersonTracker

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AVAILABLE_MODELS",
    "BoundingBox",
    "COCO_KEYPOINT_NAMES",
    "COCO_SKELETON_EDGES",
    "CudaDevice",
    "DirectNotebookWebcamSession",
    "FramePoseResult",
    "Keypoint",
    "PersonPose",
    "PersonPosition",
    "PersonTracker",
    "PipelineConfig",
    "PipelineStats",
    "PoseEstimator",
    "PoseInferenceServer",
    "PosePipeline",
    "SessionInfo",
    "check_t4_environment",
    "create_cuda_session",
    "display_mjpeg_iframe",
    "display_video",
    "is_colab",
    "is_cuda_available",
    "is_tensorrt_available",
    "list_cuda_devices",
    "list_models",
    "resolve_model_path",
    "select_best_device",
    "start_colab_pose_server",
    "start_notebook_webcam",
]

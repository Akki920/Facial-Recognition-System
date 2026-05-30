"""
Centralised configuration for the Face Registration & Search API.

All face-quality thresholds, model paths, Qdrant settings, and API
constraints live here so they can be tuned from a single location.
"""

import os
import threading

# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------
FACE_DETECTOR_MODEL = os.getenv(
    "FACE_DETECTOR_MODEL", "models/face-det.onnx"
)
FACE_RECOGNIZER_MODEL = os.getenv(
    "FACE_RECOGNIZER_MODEL", "models/face-rec.onnx"
)

# ONNX Runtime Execution Providers
# Use CPU for the detector to avoid the ONNX Runtime CUDA memory leak.
# The detector is lightweight and runs very fast on CPU, freeing up VRAM.
DETECTOR_PROVIDERS = os.getenv(
    "DETECTOR_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"
).split(",")
RECOGNIZER_PROVIDERS = os.getenv(
    "RECOGNIZER_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"
).split(",")

# GPU memory limits (bytes). Default: 1.2 GB each so both models fit in 4 GB VRAM.
# Set to 0 to let ONNX Runtime manage memory automatically (risky on small GPUs).
DETECTOR_GPU_MEM_LIMIT = int(os.getenv("DETECTOR_GPU_MEM_LIMIT", str(int(1.2 * 1024 ** 3))))
RECOGNIZER_GPU_MEM_LIMIT = int(os.getenv("RECOGNIZER_GPU_MEM_LIMIT", str(int(1.2 * 1024 ** 3))))
# kNextPowerOfTwo rounds up memory allocations, allowing blocks to be reused
# efficiently even when batch size (number of faces) fluctuates. 
# Prevents the severe BFCArena fragmentation caused by kSameAsRequested.
CUDA_ARENA_STRATEGY = os.getenv("CUDA_ARENA_STRATEGY", "kNextPowerOfTwo")

# Shared lock that serialises ALL GPU inference calls (detector + recognizer).
# Flask's threaded server can dispatch multiple requests concurrently; without
# this lock each concurrent session.run() allocates its own intermediate tensors
# on the GPU, causing the BFCArena to grow continuously until OOM.
GPU_INFERENCE_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Detection thresholds and settings
# ---------------------------------------------------------------------------
DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.65"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.5"))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", "0.4"))
MAX_DETECTIONS = int(os.getenv("MAX_DETECTIONS", "50"))
DETECTOR_WARMUP_STEPS = int(os.getenv("DETECTOR_WARMUP_STEPS", "5"))

# ---------------------------------------------------------------------------
# Face quality gates
# ---------------------------------------------------------------------------
MIN_FACE_WIDTH = int(os.getenv("MIN_FACE_WIDTH", "80"))        # px
MIN_FACE_HEIGHT = int(os.getenv("MIN_FACE_HEIGHT", "80"))       # px
MIN_FACE_CONFIDENCE = float(os.getenv("MIN_FACE_CONFIDENCE", "0.45"))
MAX_FACE_ROTATION_ANGLE = float(
    os.getenv("MAX_FACE_ROTATION_ANGLE", "30")
)  # degrees

# X / Y rotation thresholds forwarded to FaceDetector.detect().
# Controls the is_add flag returned inside face.rotation.
X_ROTATION_THRESHOLD = float(os.getenv("X_ROTATION_THRESHOLD", "40"))
Y_ROTATION_THRESHOLD = float(os.getenv("Y_ROTATION_THRESHOLD", "35"))

# ---------------------------------------------------------------------------
# Recognition settings
# ---------------------------------------------------------------------------
RECOGNIZER_WARMUP_STEPS = int(os.getenv("RECOGNIZER_WARMUP_STEPS", "10"))
RECOGNIZER_THREAD_POOL_SIZE = int(os.getenv("RECOGNIZER_THREAD_POOL_SIZE", "5"))

# ---------------------------------------------------------------------------
# MongoDB settings
# ---------------------------------------------------------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:admin@localhost:27017/?authSource=admin")
MONGO_DB = os.getenv("MONGO_DB", "facial_recognition")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "faces")

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.45"))
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "512"))
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "glintr100")

# ---------------------------------------------------------------------------
# Debug mode
# ---------------------------------------------------------------------------
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() in ("true", "1", "yes")
DEBUG_OUTPUT_DIR = os.getenv("DEBUG_OUTPUT_DIR", "debug_output")

# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MIN_NAME_LENGTH = int(os.getenv("MIN_NAME_LENGTH", "1"))
MAX_NAME_LENGTH = int(os.getenv("MAX_NAME_LENGTH", "120"))
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))

# ---------------------------------------------------------------------------
# API Server settings
# ---------------------------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
# NOTE: Keep API_DEBUG=false for GPU inference. Flask debug mode spawns a
# reloader subprocess that ALSO loads all models into GPU, doubling VRAM usage.
API_DEBUG = os.getenv("API_DEBUG", "false").lower() in ("true", "1", "yes")

"""
Face Registration & Search API (Flask version).

Endpoints:
  POST   /faces/register  — detect, validate, and store a new face
  POST   /faces/search    — find the best match for a face in the database
  DELETE /faces/{name}     — delete all embeddings for a given person
  GET    /health           — readiness status

Run with:
    python app.py
"""

from __future__ import annotations

import logging
import time
import gc
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import gunicorn.app.base
import threading

import config
from debug_visualizer import DebugVisualizer
from face_detector import FaceDetector
from face_quality_validator import FaceQualityValidator
from face_recognition import Recognizer
from face_vector_store import MongoVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load models and initialize stores synchronously on startup
# logger.info("Loading face detection model …")
# detector = FaceDetector(model_manager=None)
# logger.info("Loading face recognition model …")
# recognizer = Recognizer()
# quality_validator = FaceQualityValidator()
# logger.info("Initialising MongoDB vector store …")
# vector_store = MongoVectorStore()
# logger.info("Vector store ready — %d face(s) loaded.", vector_store.total_faces)
# debug_viz = DebugVisualizer()
# logger.info("Debug mode is %s.", "ON" if config.DEBUG_MODE else "OFF")


# 1. Define global variables as None
detector = None
recognizer = None
quality_validator = None
vector_store = None
debug_viz = None
_init_lock = threading.Lock()

def init_resources():
    """Initialize ML models and DB connections safely inside the worker process."""
    global detector, recognizer, quality_validator, vector_store, debug_viz
    
    # Fast path: already initialized
    if recognizer is not None:
        return
        
    # Slow path: thread-safe initialization
    with _init_lock:
        # Double-check after acquiring lock
        if recognizer is not None:
            return
            
        logger.info("Loading face detection model …")
        detector = FaceDetector(model_manager=None)
        logger.info("Loading face recognition model …")
        recognizer = Recognizer()
        quality_validator = FaceQualityValidator()
        logger.info("Initialising MongoDB vector store …")
        vector_store = MongoVectorStore()
        logger.info("Vector store ready — %d face(s) loaded.", vector_store.total_faces)
        debug_viz = DebugVisualizer()
        logger.info("Debug mode is %s.", "ON" if config.DEBUG_MODE else "OFF")

# 2. Trigger initialization on the first request in each worker
@app.before_request
def _ensure_initialized():
    init_resources()

class FRMicroService(gunicorn.app.base.BaseApplication):
    def __init__(self, app, options=None):
        self.options = options or {}
        self.application = app
        super().__init__()

    def load_config(self):
        for key, value in self.options.items():
            if key in self.cfg.settings and value is not None:
                self.cfg.set(key.lower(), value)

    def load(self):
        return self.application


class APIError(Exception):
    """Custom API Error class to handle API failures with structured JSON."""
    def __init__(self, status_code: int, detail: str | dict):
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


@app.errorhandler(APIError)
def handle_api_error(err: APIError):
    """Global handler for APIError, formatting it exactly like FastAPI response formats."""
    if isinstance(err.detail, dict):
        body = {"success": False, "error": err.detail.get("message", "Error"), **err.detail}
        if "detail" not in body:
            body["detail"] = err.detail
    else:
        body = {"success": False, "error": err.detail, "detail": err.detail}
    return jsonify(body), err.status_code


def _decode_image(contents: bytes) -> np.ndarray:
    buf = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise APIError(status_code=400, detail="Could not decode the uploaded image.")
    return img


def _validate_upload(file) -> None:
    if not file or not file.filename:
        raise APIError(status_code=400, detail="No file selected or uploaded.")
    ext = file.filename.rsplit(".", maxsplit=1)[-1].lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise APIError(status_code=400, detail=f"Unsupported file type '.{ext}'.")


def _build_debug(img, faces, results_info, title, prefix, use_debug, save_debug=True):
    """Build debug info dict if debug is enabled.
    
    Args:
        save_debug: If False, annotates and encodes the image but skips disk write.
                    Useful for streaming contexts like webcam feeds.
    """
    if not use_debug:
        return {}
    if results_info is not None:
        debug_img = debug_viz.annotate_recognition(img, faces, results_info, title=title)
    else:
        debug_img = debug_viz.annotate_detection(img, faces, title=title)
    if save_debug:
        path = debug_viz.save_debug_image(debug_img, prefix=prefix)
        return {"debug_image_path": path, "debug_image_base64": debug_viz.image_to_base64(debug_img)}
    return {"debug_image_base64": debug_viz.image_to_base64(debug_img)}


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "detector_loaded": detector is not None,
        "recognizer_loaded": recognizer is not None,
        "vector_store_faces": vector_store.total_faces if vector_store else 0,
        "debug_mode": config.DEBUG_MODE,
    }), 200


@app.route("/faces/register", methods=["POST"])
def register_face():
    t_start = time.perf_counter()
    # 1. Extract and validate file parameter
    if "image" not in request.files:
        raise APIError(status_code=400, detail="Missing 'image' file parameter.")
    image = request.files["image"]
    _validate_upload(image)

    # 2. Extract and validate form parameters
    name = request.form.get("name")
    if not name:
        raise APIError(status_code=400, detail="Name of the person is required.")
    name = name.strip()
    if len(name) < config.MIN_NAME_LENGTH or len(name) > config.MAX_NAME_LENGTH:
        raise APIError(status_code=400, detail=f"Name length must be between {config.MIN_NAME_LENGTH} and {config.MAX_NAME_LENGTH} characters.")

    debug_mode_val = request.form.get("debug_mode", "false").lower()
    debug_mode = debug_mode_val in ("true", "1", "yes")

    # 3. Read content and validate size limits
    contents = image.read()
    if len(contents) > config.MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise APIError(status_code=400, detail=f"Image exceeds {config.MAX_IMAGE_SIZE_MB} MB limit.")

    img = _decode_image(contents)
    use_debug = debug_mode or config.DEBUG_MODE

    # ---- Detect ----
    faces = detector.detect(img, config.X_ROTATION_THRESHOLD, config.Y_ROTATION_THRESHOLD)

    if len(faces) == 0:
        dbg = _build_debug(img, [], None, "Registration FAILED — No Face", "register_fail", use_debug)
        raise APIError(status_code=400, detail={"message": "No face detected.", **dbg})

    if len(faces) > 1:
        dbg = _build_debug(img, faces, None, f"Registration FAILED — {len(faces)} Faces", "register_fail", use_debug)
        raise APIError(status_code=400, detail={"message": f"Multiple faces detected ({len(faces)}).", **dbg})

    face = faces[0]

    # ---- Quality ----
    det_confidence = float(face.get("det_score", 0.0))
    quality_result = quality_validator.validate(face, det_confidence)

    if not quality_result.is_valid:
        dbg = _build_debug(img, [face], None, "Registration FAILED — Quality Check", "register_quality_fail", use_debug)
        res = jsonify({
            "success": False, "error": "Face quality validation failed",
            "details": {"reasons": quality_result.reasons, "quality": {
                "face_width": quality_result.face_width, "face_height": quality_result.face_height,
                "confidence": quality_result.confidence, "rotation_angle": quality_result.rotation_angle,
            }}, **dbg,
        }), 400
        del img, faces
        gc.collect()
        return res

    # ---- Embedding ----
    faces_with_emb = recognizer.predict(img, [face])
    if not faces_with_emb or faces_with_emb[0].embedding is None:
        raise APIError(status_code=400, detail="Could not extract face embedding (Recognition failed).")
    
    face = faces_with_emb[0]
    if face.embedding is None:
        raise APIError(status_code=400, detail="Could not extract face embedding.")

    # ---- Duplicate check ----
    is_duplicate, closest = vector_store.exists(face.embedding)
    if is_duplicate:
        sr = {"name": closest.name, "similarity": closest.similarity, "distance": closest.distance, "match_found": True}
        dbg = _build_debug(img, [face], [sr], f"BLOCKED — Duplicate of '{closest.name}'", "register_dup", use_debug)
        res = jsonify({
            "success": False, "error": "Duplicate face detected",
            "details": {"existing_name": closest.name, "similarity": round(closest.similarity, 4), "distance": closest.distance},
            **dbg,
        }), 409
        del img, faces, faces_with_emb
        gc.collect()
        return res

    # ---- Store ----
    face_id = vector_store.add(name, face.embedding)
    logger.info("Registered face id=%d name=%s", face_id, name)

    sr = {"name": name, "similarity": 1.0, "distance": 0.0, "match_found": True}
    dbg = _build_debug(img, [face], [sr], f"Registered '{name}' (id={face_id})", "register_ok", use_debug)

    elapsed = time.perf_counter() - t_start
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    logger.info(f"Overall System (Register): {elapsed*1000:.2f} ms ({fps:.2f} FPS)")

    res = jsonify({
        "success": True,
        "data": {
            "face_id": face_id, "name": name, "message": "Face registered successfully",
            "quality": {
                "is_valid": True, "face_width": quality_result.face_width,
                "face_height": quality_result.face_height, "confidence": quality_result.confidence,
                "rotation_angle": quality_result.rotation_angle,
            },
        },
        **dbg,
    }), 201
    del img, faces, faces_with_emb
    gc.collect()
    return res


@app.route("/faces/search", methods=["POST"])
def search_face():
    t_start = time.perf_counter()
    # 1. Extract and validate file parameter
    if "image" not in request.files:
        raise APIError(status_code=400, detail="Missing 'image' file parameter.")
    image = request.files["image"]
    _validate_upload(image)

    # 2. Extract and validate debug_mode and save_debug parameters
    debug_mode_val = request.form.get("debug_mode", "false").lower()
    debug_mode = debug_mode_val in ("true", "1", "yes")
    save_debug_val = request.form.get("save_debug", "true").lower()
    save_debug = save_debug_val in ("true", "1", "yes")

    # 3. Read contents and validate size
    contents = image.read()
    if len(contents) > config.MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise APIError(status_code=400, detail=f"Image exceeds {config.MAX_IMAGE_SIZE_MB} MB limit.")

    img = _decode_image(contents)
    use_debug = debug_mode or config.DEBUG_MODE

    # ---- Detect ----
    faces = detector.detect(img, config.X_ROTATION_THRESHOLD, config.Y_ROTATION_THRESHOLD)
    if len(faces) == 0:
        dbg = _build_debug(img, [], None, "Search FAILED — No Face", "search_fail", use_debug, save_debug)
        raise APIError(status_code=400, detail={"message": "No face detected.", **dbg})

    # ---- Embedding ----
    faces_with_emb = recognizer.predict(img, faces)

    # ---- Search ----
    faces_data = []
    search_results = []



    for face in faces_with_emb:
        bbox_list = [float(x) for x in face.bbox] if face.bbox is not None else []
        if face.embedding is None:
            sr = None
            face_res = {
                "bbox": bbox_list,
                "match_found": False,
                "name": None,
                "confidence": 0.0,
                "distance": 1.0,
                "top_matches": [],
                "error": "Could not extract face embedding (e.g. rotation/quality validation failed)"
            }
        else:
            results = vector_store.search(face.embedding, top_k=config.SEARCH_TOP_K)
            if not results:
                sr = {"name": "Empty DB", "similarity": 0.0, "distance": 1.0, "match_found": False}
                face_res = {
                    "bbox": bbox_list,
                    "match_found": False,
                    "name": None,
                    "confidence": 0.0,
                    "distance": 1.0,
                    "top_matches": [],
                    "message": "No matching face found in database"
                }
            else:
                best = results[0]
                match_found = best.distance < config.SIMILARITY_THRESHOLD
                sr = {
                    "name": best.name if match_found else "Unknown",
                    "similarity": best.similarity,
                    "distance": best.distance,
                    "match_found": match_found
                }
                face_res = {
                    "bbox": bbox_list,
                    "match_found": match_found,
                    "name": best.name if match_found else None,
                    "confidence": round(best.similarity, 4),
                    "distance": best.distance,
                    "top_matches": [{"name": r.name, "similarity": round(r.similarity, 4), "distance": r.distance} for r in results[:config.SEARCH_TOP_K]]
                }
        faces_data.append(face_res)
        search_results.append(sr)

    match_count = sum(1 for r in search_results if r is not None and r.get("match_found", False))
    title_status = f"{match_count} Match(es)" if match_count > 0 else "NO MATCH"
    dbg = _build_debug(img, faces_with_emb, search_results, f"Search — {title_status}", "search", use_debug, save_debug)

    # Choose the "best" face for top-level fallback keys:
    # 1. Prioritize faces where a match was found.
    # 2. Among those (or all if none matched), prioritize the one with the highest similarity/confidence.
    # 3. If still equal, fallback to the largest face.
    best_face_idx = 0
    best_face_score = (-1, -1.0, -1.0)  # (match_found, similarity, area)
    
    for idx, face_res in enumerate(faces_data):
        face_obj = faces_with_emb[idx]
        bbox = face_obj.bbox
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) if bbox is not None else 0.0
        
        match_val = 1 if face_res["match_found"] else 0
        similarity_val = face_res["confidence"]
        
        score = (match_val, similarity_val, area)
        if score > best_face_score:
            best_face_score = score
            best_face_idx = idx
            
    best_face_res = faces_data[best_face_idx]

    elapsed = time.perf_counter() - t_start
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    logger.info(f"Overall System (Search): {elapsed*1000:.2f} ms ({fps:.2f} FPS)")

    res = jsonify({
        "success": True,
        "data": {
            "faces": faces_data,
            # Fallback keys for backward compatibility
            "match_found": best_face_res["match_found"],
            "name": best_face_res["name"],
            "confidence": best_face_res["confidence"],
            "distance": best_face_res["distance"],
            "top_matches": best_face_res["top_matches"],
        },
        **dbg,
    }), 200
    del img, faces, faces_with_emb
    gc.collect()
    return res


@app.route("/faces/<name>", methods=["DELETE"])
def delete_face(name: str):
    if not name or len(name) < 1:
        raise APIError(status_code=400, detail="Name must be at least 1 character long.")
    deleted = vector_store.delete_by_name(name)
    if deleted == 0:
        raise APIError(status_code=404, detail=f"No face found with name '{name}'.")
    return jsonify({"success": True, "data": {"name": name, "deleted_count": deleted, "message": f"Deleted {deleted} face(s) for '{name}'."}}), 200


if __name__ == "__main__":
    options = {
        'bind': f'{config.API_HOST}:{config.API_PORT}',
        'workers': 2,
        'threads': config.RECOGNIZER_THREAD_POOL_SIZE,
        'worker_class': 'gthread',
        'timeout': 600,
        'keepalive': 30,
    }

    
    FRMicroService(app, options).run()

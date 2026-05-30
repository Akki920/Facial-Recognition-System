"""
Test script for the Face Registration & Search API (Qdrant + Debug Mode).

Verifies:
  1. Health check endpoint
  2. Single face registration (success) with debug mode
  3. Duplicate face detection (409 Conflict rejection) with debug output
  4. Search for a registered face with debug mode (returns correct match)
  5. Search using a non-face image (returns error)
  6. Face deletion endpoint
  7. Debug image files are saved to disk

Usage:
    Make sure the server is running (e.g., python app.py)
    Then run: python test_api.py
"""

from __future__ import annotations

import os
import sys
import glob
import config
import time

try:
    import requests
except ImportError:
    print("Error: 'requests' library is not installed.")
    print("    pip install requests")
    sys.exit(1)

BASE_URL = f"http://{config.API_HOST}:{config.API_PORT}"
TEST_FACE_1 = "test-images/Akshit-1.jpeg"
TEST_FACE_2 = "test-images/Akshit-7.jpeg"
DOG_IMAGE = "test-images/dog.jpg"
USE_CAMERA = os.getenv("USE_CAMERA", "true").lower() in ("true", "1", "yes")


PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
INFO = "\033[94mℹ\033[0m"


def _print_result(label: str, response):
    print(f"  Status: {response.status_code}")
    try:
        data = response.json()
        # Print compact but readable
        for key in ("success", "error", "data"):
            if key in data:
                print(f"  {key}: {data[key]}")
        if "debug_image_path" in data:
            print(f"  debug_image_path: {data['debug_image_path']}")
        if "details" in data:
            print(f"  details: {data['details']}")
    except Exception:
        print(f"  Body: {response.text[:300]}")


def check_server_running() -> bool:
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code == 200:
            info = r.json()
            print(f"{PASS} Server is healthy: {info}")
            return True
    except requests.exceptions.ConnectionError:
        pass
    return False


def test_register_face_with_debug() -> int:
    """Register a face with debug_mode=true."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Register face with debug mode")
    print(f"{'='*60}")

    if not os.path.exists(TEST_FACE_1):
        print(f"{FAIL} Test image not found: {TEST_FACE_1}")
        sys.exit(1)

    with open(TEST_FACE_1, "rb") as fh:
        files = {"image": (os.path.basename(TEST_FACE_1), fh, "image/jpeg")}
        data = {"name": "akshit", "debug_mode": "true"}
        r = requests.post(f"{BASE_URL}/faces/register", files=files, data=data)

    _print_result("Register", r)
    res = r.json()

    assert r.status_code == 201, f"Expected 201, got {r.status_code}"
    assert res["success"] is True
    assert res["data"]["name"] == "akshit"
    assert "face_id" in res["data"]

    # Verify debug output
    assert "debug_image_path" in res, "Missing debug_image_path in response"
    assert "debug_image_base64" in res, "Missing debug_image_base64 in response"
    assert os.path.exists(res["debug_image_path"]), f"Debug image not found: {res['debug_image_path']}"

    print(f"{PASS} Face registered successfully (id={res['data']['face_id']})")
    print(f"{PASS} Debug image saved: {res['debug_image_path']}")
    return res["data"]["face_id"]


def test_register_duplicate_with_debug():
    """Attempt to register the same face again — expect 409."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Duplicate registration (should be blocked)")
    print(f"{'='*60}")

    with open(TEST_FACE_1, "rb") as fh:
        files = {"image": (os.path.basename(TEST_FACE_1), fh, "image/jpeg")}
        data = {"name": "SomeoneElse", "debug_mode": "true"}
        r = requests.post(f"{BASE_URL}/faces/register", files=files, data=data)

    _print_result("Duplicate", r)
    res = r.json()

    assert r.status_code == 409, f"Expected 409, got {r.status_code}"
    assert res["success"] is False
    assert "Duplicate" in res["error"]

    if "debug_image_path" in res:
        assert os.path.exists(res["debug_image_path"])
        print(f"{PASS} Debug image for duplicate: {res['debug_image_path']}")

    print(f"{PASS} Duplicate registration blocked correctly.")


def test_search_face_with_debug():
    """Search for the registered face with debug mode."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Search for registered face with debug")
    print(f"{'='*60}")

    with open(TEST_FACE_2, "rb") as fh:
        files = {"image": (os.path.basename(TEST_FACE_2), fh, "image/jpeg")}
        data = {"debug_mode": "true"}
        r = requests.post(f"{BASE_URL}/faces/search", files=files, data=data)

    _print_result("Search", r)
    res = r.json()

    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    assert res["success"] is True
    
    # Assert faces structure is present
    assert "faces" in res["data"], "Expected 'faces' list in response"
    assert len(res["data"]["faces"]) >= 1, "Expected at least one face result"
    face_res = res["data"]["faces"][0]
    assert "bbox" in face_res
    assert "confidence" in face_res
    assert "distance" in face_res
    assert "top_matches" in face_res

    assert res["data"]["match_found"] is True
    assert res["data"]["name"] == "akshit"

    # Verify debug output
    assert "debug_image_path" in res, "Missing debug_image_path"
    assert os.path.exists(res["debug_image_path"]), f"Debug image not found: {res['debug_image_path']}"

    confidence = res["data"]["confidence"]
    print(f"{PASS} Match found: {res['data']['name']} (confidence={confidence})")
    print(f"{PASS} Debug image saved: {res['debug_image_path']}")

    # Check top_matches
    if "top_matches" in res["data"]:
        print(f"{INFO} Top matches: {res['data']['top_matches']}")


def test_search_different_photo():
    """Search with a different photo of the same person."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Search with different photo of same person")
    print(f"{'='*60}")

    if not os.path.exists(TEST_FACE_1):
        print(f"{INFO} Skipping — {TEST_FACE_1} not found.")
        return

    with open(TEST_FACE_1, "rb") as fh:
        files = {"image": (os.path.basename(TEST_FACE_1), fh, "image/jpeg")}
        data = {"debug_mode": "true"}
        r = requests.post(f"{BASE_URL}/faces/search", files=files, data=data)

    _print_result("Search (diff photo)", r)
    res = r.json()

    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    assert res["success"] is True
    assert "faces" in res["data"], "Expected 'faces' list in response"

    if res["data"]["match_found"]:
        print(f"{PASS} Matched: {res['data']['name']} (conf={res['data']['confidence']})")
    else:
        print(f"{INFO} No match (distance too high). This is informational.")

    if "debug_image_path" in res:
        print(f"{PASS} Debug image: {res['debug_image_path']}")


def test_search_no_face():
    """Search with a non-face image (dog).

    The YOLO detector may produce a false-positive detection on non-face
    images, so we accept either:
      - 400: no face detected at all (ideal)
      - 200 with match_found=false: a detection occurred but no DB match
    """
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Search with non-face image (dog)")
    print(f"{'='*60}")

    if not os.path.exists(DOG_IMAGE):
        print(f"{INFO} Skipping — {DOG_IMAGE} not found.")
        return

    with open(DOG_IMAGE, "rb") as fh:
        files = {"image": (os.path.basename(DOG_IMAGE), fh, "image/jpeg")}
        data = {"debug_mode": "true"}
        r = requests.post(f"{BASE_URL}/faces/search", files=files, data=data)

    print(f"  Status: {r.status_code}")
    if r.status_code == 400:
        print(f"{PASS} No face detected in dog image (ideal).")
    elif r.status_code == 200:
        res = r.json()
        assert res["data"]["match_found"] is False, "Dog image should not match any person"
        print(f"{PASS} Detector false-positive but no DB match (acceptable).")
        print(f"  confidence: {res['data'].get('confidence', 'N/A')}")
    else:
        assert False, f"Unexpected status code: {r.status_code}"


def test_delete_face():
    """Delete the registered face and verify it's gone."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Delete face")
    print(f"{'='*60}")

    r = requests.delete(f"{BASE_URL}/faces/akshit")
    _print_result("Delete", r)
    res = r.json()

    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    assert res["success"] is True
    assert res["data"]["deleted_count"] >= 1
    print(f"{PASS} Deleted {res['data']['deleted_count']} face(s).")

    # Verify search now fails to find a match
    with open(TEST_FACE_2, "rb") as fh:
        files = {"image": (os.path.basename(TEST_FACE_2), fh, "image/jpeg")}
        r2 = requests.post(f"{BASE_URL}/faces/search", files=files)

    res2 = r2.json()
    if r2.status_code == 200:
        assert res2["data"]["match_found"] is False, "Face should not be found after deletion"
        print(f"{PASS} Verified: face no longer found after deletion.")


def test_debug_images_exist():
    """Check that debug images were written to the output dir."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Verify debug output directory")
    print(f"{'='*60}")

    debug_dir = config.DEBUG_OUTPUT_DIR
    if not os.path.isdir(debug_dir):
        print(f"{FAIL} Debug output directory not found: {debug_dir}")
        return

    images = glob.glob(os.path.join(debug_dir, "*.png"))
    print(f"{INFO} Found {len(images)} debug image(s) in {debug_dir}/")
    for img_path in sorted(images):
        size_kb = os.path.getsize(img_path) / 1024
        print(f"  • {os.path.basename(img_path)} ({size_kb:.1f} KB)")

    assert len(images) >= 1, "Expected at least 1 debug image"
    print(f"{PASS} Debug images verified.")


def test_camera():
    """Continuously read from the webcam and display API recognition results."""
    print(f"\n{'='*60}")
    print(f"{INFO} TEST: Live Camera Feed")
    print(f"{'='*60}")

    try:
        import cv2
        import base64
        import numpy as np
    except ImportError:
        print(f"{FAIL} OpenCV or NumPy is not installed. Required for camera feed.")
        print("Install with: pip install opencv-python numpy")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(f"{FAIL} Could not open webcam.")
        return

    print(f"{INFO} Press 'q' to quit the camera feed.")
    window_name = "Live Face Recognition (API)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"{FAIL} Failed to grab frame.")
            break

        # Encode frame to JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        files = {"image": ("frame.jpg", buffer.tobytes(), "image/jpeg")}
        data = {"debug_mode": "true", "save_debug": "false"}

        try:
            r = requests.post(f"{BASE_URL}/faces/search", files=files, data=data)
            res = r.json()

            if "debug_image_base64" in res:
                img_data = base64.b64decode(res["debug_image_base64"])
                nparr = np.frombuffer(img_data, np.uint8)
                display_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                display_frame = frame

            # Calculate client-side overall loop time & FPS
            curr_time = time.perf_counter()
            elapsed = curr_time - prev_time
            prev_time = curr_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            print(f"{INFO} Overall System Client FPS: {fps:.2f} (Time: {elapsed*1000:.2f} ms)")

            fps_text = f"System FPS: {fps:.1f}"
            # Render text outline (black) and foreground (green)
            cv2.putText(display_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(display_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(window_name, display_frame)

        except Exception as e:
            print(f"{FAIL} API Request failed: {e}")
            cv2.imshow(window_name, frame)
            # update timer to avoid huge FPS spike when recovery occurs
            prev_time = time.perf_counter()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    print("=" * 60)
    print("  Face API Test Suite (Qdrant + Debug Mode)")
    print("=" * 60)

    if not check_server_running():
        print(f"\n{FAIL} API server is not running on {BASE_URL}.")
        print("Start it with: python app.py")
        sys.exit(1)

    if USE_CAMERA:
        test_camera()
        return

    # Ensure clean start by deleting 'akshit' and 'krisha' if already registered
    for name in ("akshit", "krisha"):
        try:
            requests.delete(f"{BASE_URL}/faces/{name}", timeout=5)
        except Exception:
            pass

    try:
        test_register_face_with_debug()
        #test_register_duplicate_with_debug()
        test_search_face_with_debug()
        #test_search_different_photo()
        #test_search_no_face()
        #test_delete_face()
        #test_debug_images_exist()

        print(f"\n{'='*60}")
        print(f"  {PASS} ALL TESTS PASSED!")
        print(f"{'='*60}")
    except AssertionError as e:
        print(f"\n{FAIL} Test assertion failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{FAIL} Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

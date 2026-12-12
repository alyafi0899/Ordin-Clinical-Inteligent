import base64
import json
import os
import re
import urllib.error
import urllib.request
from io import BytesIO
from urllib.parse import urlsplit

from PIL import Image


DEFAULT_SERVICE_URL = os.environ.get(
    "ORDIN_MEDSAM2_URL",
    "http://127.0.0.1:8782",
).rstrip("/")
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
ARTIFACT_ID_PATTERN = re.compile(r"[A-Fa-f0-9]{32}\Z")


class MedSAM2Error(RuntimeError):
    pass


def full_image_box(image_data, margin=0.10):
    if not isinstance(image_data, bytes) or not image_data:
        raise MedSAM2Error("Select a readable medical image first.")
    if len(image_data) > MAX_REQUEST_BYTES:
        raise MedSAM2Error("The image exceeds the 20 MB request limit.")
    try:
        with Image.open(BytesIO(image_data)) as image:
            width, height = image.size
    except (OSError, Image.DecompressionBombError) as error:
        raise MedSAM2Error(
            "The attached image could not be read for mask creation."
        ) from error
    if width <= 0 or height <= 0:
        raise MedSAM2Error("The attached image has invalid dimensions.")
    # Focused central organ area (prevents outer body/arm border artifacts)
    x1 = float(width * margin)
    y1 = float(height * 0.05)
    x2 = float(width * (1.0 - margin))
    y2 = float(height * 0.95)
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


def extract_box_from_mask(mask_bytes, image_data):
    if not isinstance(mask_bytes, bytes) or not mask_bytes or not isinstance(image_data, bytes):
        return None
    try:
        with Image.open(BytesIO(image_data)) as orig_img, Image.open(BytesIO(mask_bytes)) as mask_img:
            orig_w, orig_h = orig_img.size
            mask_rgba = mask_img.convert("RGBA")
            import numpy as np
            arr = np.asarray(mask_rgba)
            alpha = arr[:, :, 3]
            non_zero = np.where(alpha > 20)
            if len(non_zero[0]) == 0:
                return None
            min_y, max_y = float(np.min(non_zero[0])), float(np.max(non_zero[0]))
            min_x, max_x = float(np.min(non_zero[1])), float(np.max(non_zero[1]))

            scale_x = float(orig_w) / float(mask_img.width)
            scale_y = float(orig_h) / float(mask_img.height)

            x1 = max(0.0, min_x * scale_x)
            y1 = max(0.0, min_y * scale_y)
            x2 = min(float(orig_w), (max_x + 1.0) * scale_x)
            y2 = min(float(orig_h), (max_y + 1.0) * scale_y)

            if x2 <= x1 or y2 <= y1:
                return None
            return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    except Exception:
        return None


ANATOMICAL_REGION_RATIOS = {
    "heart": {"x1": 0.30, "y1": 0.45, "x2": 0.70, "y2": 0.85, "label": "Heart"},
    "cardiac": {"x1": 0.30, "y1": 0.45, "x2": 0.70, "y2": 0.85, "label": "Heart"},
    "clavicle": {"x1": 0.12, "y1": 0.08, "x2": 0.88, "y2": 0.30, "label": "Clavicles"},
    "clavicles": {"x1": 0.12, "y1": 0.08, "x2": 0.88, "y2": 0.30, "label": "Clavicles"},
    "mediastinum": {"x1": 0.35, "y1": 0.15, "x2": 0.65, "y2": 0.80, "label": "Mediastinum"},
}


def anatomical_region_box(image_data, region_name):
    if not isinstance(image_data, bytes) or not image_data or not region_name:
        return None
    key = str(region_name).strip().casefold()
    if key not in ANATOMICAL_REGION_RATIOS:
        return None
    try:
        with Image.open(BytesIO(image_data)) as image:
            w, h = image.size
        ratios = ANATOMICAL_REGION_RATIOS[key]
        return {
            "x1": float(w * ratios["x1"]),
            "y1": float(h * ratios["y1"]),
            "x2": float(w * ratios["x2"]),
            "y2": float(h * ratios["y2"]),
            "label": ratios["label"],
        }
    except Exception:
        return None


def _validate_loopback_url(service_url):
    try:
        parsed = urlsplit(service_url)
    except ValueError as error:
        raise MedSAM2Error("The MedSAM2 service URL is invalid.") from error
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise MedSAM2Error("The MedSAM2 service must use a plain HTTP loopback URL.")


def segment_2d(image_data, box, service_url=DEFAULT_SERVICE_URL, timeout=60):
    if not isinstance(image_data, bytes) or not image_data:
        raise MedSAM2Error("Select a readable medical image first.")
    if len(image_data) > MAX_REQUEST_BYTES:
        raise MedSAM2Error("The image exceeds the 20 MB request limit.")
    if not isinstance(box, dict):
        raise MedSAM2Error("A two-point box prompt is required.")
    if set(("x1", "y1", "x2", "y2")) - set(box):
        raise MedSAM2Error("The box prompt requires x1, y1, x2, and y2.")
    values = [box[name] for name in ("x1", "y1", "x2", "y2")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise MedSAM2Error("Box coordinates must be finite numbers.")
    x1, y1, x2, y2 = map(float, values)
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise MedSAM2Error("The box prompt must define a non-empty top-left-origin box.")
    _validate_loopback_url(service_url)

    body = json.dumps({
        "schema_version": "1.0",
        "request_id": "medsam2-" + os.urandom(12).hex(),
        "model": "medsam2",
        "task": "2d_segmentation",
        "input": {
            "media_type": "image/jpeg",
            "data_base64": base64.b64encode(image_data).decode("ascii"),
        },
        "parameters": {
            "prompt": {
                "type": "box",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "coordinate_space": "pixels",
                "origin": "top-left",
            },
        },
    }).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise MedSAM2Error("The MedSAM2 request exceeds the 20 MB limit.")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/infer/2d_segmentation",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        try:
            message = json.loads(detail).get("error", detail)
        except json.JSONDecodeError:
            message = detail or f"HTTP {error.code}"
        raise MedSAM2Error(f"The MedSAM2 worker rejected the request: {message}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise MedSAM2Error(
            "The local MedSAM2 worker is unavailable or timed out. "
            "Start the medsam2 Docker profile and verify the 2D checkpoint."
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise MedSAM2Error("The MedSAM2 response exceeds the 48 MB limit.")
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MedSAM2Error("The MedSAM2 worker returned malformed JSON.") from error
    if not isinstance(response, dict):
        raise MedSAM2Error("The MedSAM2 worker returned an invalid response.")
    if response.get("schema_version") != "1.0":
        raise MedSAM2Error("The MedSAM2 worker returned an unsupported response schema.")
    if response.get("status") != "succeeded":
        error = response.get("error")
        message = error.get("message") if isinstance(error, dict) else None
        raise MedSAM2Error(message or "MedSAM2 did not return a successful result.")
    result = response.get("result")
    if not isinstance(result, dict):
        raise MedSAM2Error("MedSAM2 returned malformed segmentation data.")
    dimensions = result.get("dimensions")
    if (
        not isinstance(dimensions, dict)
        or type(dimensions.get("width")) is not int
        or type(dimensions.get("height")) is not int
        or dimensions["width"] <= 0
        or dimensions["height"] <= 0
    ):
        raise MedSAM2Error("MedSAM2 returned invalid mask dimensions.")
    if not isinstance(result.get("prompt"), dict):
        raise MedSAM2Error("MedSAM2 returned malformed prompt metadata.")
    if not isinstance(result.get("mask_artifact_id"), str) or not ARTIFACT_ID_PATTERN.fullmatch(
        result["mask_artifact_id"]
    ):
        raise MedSAM2Error("MedSAM2 did not return a safe mask artifact ID.")
    return response


def fetch_mask_artifact(
    artifact_id,
    service_url=DEFAULT_SERVICE_URL,
    timeout=15,
):
    if not isinstance(artifact_id, str) or not ARTIFACT_ID_PATTERN.fullmatch(artifact_id):
        raise MedSAM2Error("The MedSAM2 mask artifact ID is invalid.")
    _validate_loopback_url(service_url)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/artifacts/{artifact_id}",
        headers={"Accept": "image/png"},
        method="GET",
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        try:
            message = json.loads(detail).get("error", detail)
        except json.JSONDecodeError:
            message = detail or f"HTTP {error.code}"
        raise MedSAM2Error(
            f"The MedSAM2 mask could not be retrieved: {message}"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise MedSAM2Error(
            "The local MedSAM2 worker is unavailable or timed out."
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise MedSAM2Error("The MedSAM2 mask exceeds the 48 MB limit.")
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise MedSAM2Error("The MedSAM2 worker returned an invalid PNG mask.")
    return raw

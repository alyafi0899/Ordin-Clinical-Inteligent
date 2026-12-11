import base64
import binascii
import io
import json
import logging
import math
import os
import re
import time
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


HOST = "0.0.0.0"
PORT = int(os.environ.get("ORDIN_PATH_FOUNDATION_PORT", "8785"))
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
PATCH_SIZE = 224
EMBEDDING_DIMENSIONS = 384
ARTIFACT_ID_PATTERN = re.compile(r"[A-Fa-f0-9]{32}\Z")

CHECKPOINT_PATH = Path(os.environ.get(
    "PATH_FOUNDATION_CHECKPOINT_PATH",
    "/data/checkpoints/path-foundation",
)).expanduser()
CHECKPOINT_REVISION = os.environ.get(
    "PATH_FOUNDATION_CHECKPOINT_REVISION",
    "not-provisioned",
)
DEVICE = os.environ.get("PATH_FOUNDATION_DEVICE", "cpu").lower()
ARTIFACT_ROOT = Path(os.environ.get(
    "PATH_FOUNDATION_ARTIFACT_ROOT",
    "/data/artifacts",
)).expanduser()

MODEL = None
INFER_SIGNATURE = None
LOAD_ERROR = None


def _send_json(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _load_model():
    global MODEL, INFER_SIGNATURE, LOAD_ERROR
    if MODEL is not None:
        return
    if CHECKPOINT_REVISION == "not-provisioned":
        LOAD_ERROR = "Set PATH_FOUNDATION_CHECKPOINT_REVISION to an exact reviewed revision."
        return
    if not CHECKPOINT_PATH.is_dir():
        LOAD_ERROR = "Path Foundation checkpoint is missing. Provision it without startup downloads."
        return
    if DEVICE not in {"cpu", "cuda"}:
        LOAD_ERROR = "PATH_FOUNDATION_DEVICE must be 'cpu' or 'cuda'."
        return

    try:
        import tensorflow as tf
        if DEVICE == "cuda":
            if not tf.config.list_physical_devices("GPU"):
                raise RuntimeError(
                    "CUDA was explicitly selected but no TensorFlow GPU is available."
                )
        else:
            tf.config.set_visible_devices([], "GPU")

        if (CHECKPOINT_PATH / "saved_model.pb").is_file():
            MODEL = tf.saved_model.load(str(CHECKPOINT_PATH))
            INFER_SIGNATURE = MODEL.signatures["serving_default"]
        else:
            raise RuntimeError(
                "The provisioned checkpoint does not contain a SavedModel saved_model.pb."
            )
        LOAD_ERROR = None
    except Exception as error:
        LOAD_ERROR = str(error)
        logging.exception("Path Foundation model could not be loaded")


def _open_patch(encoded):
    if not isinstance(encoded, str):
        raise ValueError("An encoded H&E pathology patch is required.")
    try:
        image_data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The pathology patch is not valid base64.") from error
    if not image_data or len(image_data) > 20 * 1024 * 1024:
        raise ValueError("Patch size is outside the 20 MB limit.")

    from PIL import Image, ImageOps

    warnings.simplefilter("error", Image.DecompressionBombWarning)
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Use PNG, JPEG, or WebP.")
            image.load()
            patch = ImageOps.exif_transpose(image).convert("RGB")
            if patch.size != (PATCH_SIZE, PATCH_SIZE):
                raise ValueError(
                    "Path Foundation requires an exact 224 x 224 H&E image patch."
                )
            return patch
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("The pathology patch dimensions exceed the supported limit.") from error
    except OSError as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def _save_embedding(embedding):
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    artifact_id = uuid.uuid4().hex
    path = ARTIFACT_ROOT / f"{artifact_id}.json"
    path.write_text(
        json.dumps({
            "dimensions": EMBEDDING_DIMENSIONS,
            "dtype": "float32",
            "values": embedding,
        }, allow_nan=False),
        encoding="utf-8",
    )
    return artifact_id


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _read_embedding_artifact(artifact_id):
    if not isinstance(artifact_id, str) or not ARTIFACT_ID_PATTERN.fullmatch(artifact_id):
        raise ValueError("Unknown or invalid artifact ID.")

    root = ARTIFACT_ROOT.resolve()
    path = (root / f"{artifact_id}.json").resolve()
    if path.parent != root or not path.is_file():
        raise FileNotFoundError("Unknown or unavailable artifact ID.")
    raw = path.read_bytes()
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("The embedding artifact exceeds the response size limit.")
    artifact = json.loads(raw.decode("utf-8"))
    values = artifact.get("values") if isinstance(artifact, dict) else None
    if (
        not isinstance(artifact, dict)
        or artifact.get("dimensions") != EMBEDDING_DIMENSIONS
        or artifact.get("dtype") != "float32"
        or not isinstance(values, list)
        or len(values) != EMBEDDING_DIMENSIONS
        or any(not _is_finite_number(value) for value in values)
    ):
        raise ValueError("The stored embedding artifact is invalid.")
    return raw


class PathFoundationHandler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        logging.info("Path Foundation request: %s", format_string % args)

    def do_GET(self):
        if self.path == "/health":
            status = "ready" if MODEL is not None else "unavailable"
            _send_json(self, 200 if status == "ready" else 503, {
                "status": status,
                "mock": False,
                "model": "path-foundation",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "checkpoint_loaded": MODEL is not None,
                "device": DEVICE,
                "device_supported": status == "ready",
                "embedding_dimensions": EMBEDDING_DIMENSIONS,
                "downstream_classifier_enabled": False,
                "error": None if LOAD_ERROR is None else "Path Foundation is unavailable.",
            })
            return
        artifact_match = re.fullmatch(r"/v1/artifacts/([A-Fa-f0-9]{32})", self.path)
        if artifact_match:
            artifact_id = artifact_match.group(1)
            try:
                body = _read_embedding_artifact(artifact_id)
            except FileNotFoundError:
                _send_json(self, 404, {"error": "Unknown or unavailable artifact ID."})
                return
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                logging.exception("Path Foundation embedding artifact is unavailable")
                _send_json(self, 500, {"error": "The embedding artifact is invalid or unavailable."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Disposition", f'attachment; filename="path-foundation-{artifact_id}.json"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/capabilities":
            _send_json(self, 200, {
                "mock": False,
                "model": "path-foundation",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "tasks": ["pathology_embedding"] if MODEL is not None else [],
                "media_types": ["image/png", "image/jpeg", "image/webp"],
                "patch_width": PATCH_SIZE,
                "patch_height": PATCH_SIZE,
                "embedding_dimensions": EMBEDDING_DIMENSIONS,
                "downstream_classifier_enabled": False,
                "status": "ready" if MODEL is not None else "unavailable",
                "device": DEVICE,
                "device_supported": MODEL is not None,
            })
            return
        _send_json(self, 404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/v1/infer/pathology_embedding":
            _send_json(self, 404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            _send_json(self, 400, {"error": "A valid Content-Length is required."})
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            _send_json(self, 413, {"error": "Request size is outside the allowed limit."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if payload.get("schema_version") != "1.0":
                raise ValueError("Unsupported schema_version.")
            request_id = payload.get("request_id")
            if not isinstance(request_id, str):
                raise ValueError("A request_id is required.")
            input_data = payload.get("input")
            if not isinstance(input_data, dict):
                raise ValueError("A JSON input object is required.")
            patch = _open_patch(input_data.get("data_base64"))
        except (UnicodeDecodeError, json.JSONDecodeError, binascii.Error, ValueError) as error:
            _send_json(self, 400, {"error": str(error)})
            return

        if MODEL is None:
            _send_json(self, 503, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "unavailable",
                "model": {
                    "id": "path-foundation",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": "tensorflow-keras",
                    "device": DEVICE,
                    "device_supported": False,
                },
                "task": "pathology_embedding",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "unavailable",
                    "message": "Path Foundation is unavailable; provision the local checkpoint first.",
                },
                "timing_ms": 0,
            })
            return

        started = time.monotonic()
        try:
            import numpy as np
            import tensorflow as tf

            tensor = tf.cast(
                tf.expand_dims(np.array(patch, dtype=np.float32), axis=0),
                tf.float32,
            ) / 255.0
            result = INFER_SIGNATURE(tf.constant(tensor))
            output = result.get("output_0")
            if output is None:
                output = next(iter(result.values()))
            embedding = output.numpy().flatten().astype(np.float32)
            if embedding.size != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Unexpected embedding dimensions: expected {EMBEDDING_DIMENSIONS}, got {embedding.size}"
                )
            embedding = [float(value) for value in embedding.tolist()]
            if any(not math.isfinite(value) for value in embedding):
                raise RuntimeError("Path Foundation returned a non-finite embedding.")
            artifact_id = _save_embedding(embedding)
        except Exception:
            logging.exception("Path Foundation inference failed")
            _send_json(self, 500, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "failed",
                "model": {
                    "id": "path-foundation",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": "tensorflow-keras",
                },
                "task": "pathology_embedding",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "failed",
                    "message": "Path Foundation inference failed; no result was produced.",
                },
                "timing_ms": 0,
            })
            return

        response = {
            "schema_version": "1.0",
            "request_id": request_id,
            "status": "succeeded",
            "model": {
                "id": "path-foundation",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "runtime": "tensorflow-keras",
                "device": DEVICE,
                "device_supported": True,
            },
            "task": "pathology_embedding",
            "result": {
                "embedding_artifact_id": artifact_id,
                "dimensions": EMBEDDING_DIMENSIONS,
                "dtype": "float32",
                "preprocessing": {
                    "patch_size": [224, 224],
                    "color": "RGB",
                    "orientation": "exif_transposed",
                    "scale": "0_to_1",
                    "magnification_assumptions": "not inferred",
                    "stain": "H&E",
                },
            },
            "artifacts": [{
                "id": artifact_id,
                "media_type": "application/json",
            }],
            "warnings": [
                "Embedding-only result; no diagnosis or downstream classifier is provided."
            ],
            "timing_ms": int((time.monotonic() - started) * 1000),
        }
        if len(json.dumps(response).encode("utf-8")) > MAX_RESPONSE_BYTES:
            _send_json(self, 413, {"error": "Generated response exceeds the size limit."})
            return
        _send_json(self, 200, response)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _load_model()
    server = HTTPServer((HOST, PORT), PathFoundationHandler)
    logging.info(
        "Path Foundation worker listening on http://%s:%s",
        HOST,
        PORT,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

import base64
import binascii
import contextlib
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
PORT = int(os.environ.get("ORDIN_MEDSAM2_PORT", "8782"))
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 8192

CHECKPOINT_PATH = Path(os.environ.get(
    "MEDSAM2_CHECKPOINT_PATH",
    "/data/checkpoints/medsam2/MedSAM2_latest.pt",
)).expanduser()
CHECKPOINT_REVISION = os.environ.get(
    "MEDSAM2_CHECKPOINT_REVISION",
    "not-provisioned",
)
DEVICE = os.environ.get("MEDSAM2_DEVICE", "cuda").lower()
_2D_ENABLED = os.environ.get("MEDSAM2_2D_ENABLED", "false").lower() == "true"
ARTIFACT_ROOT = Path(os.environ.get(
    "MEDSAM2_ARTIFACT_ROOT",
    "/data/artifacts",
)).expanduser()
ARTIFACT_ID_PATTERN = re.compile(r"[A-Fa-f0-9]{32}\Z")
MODEL_CONFIG = "configs/sam2.1_hiera_t512.yaml"
MODEL = None
LOAD_ERROR = None


def _send_json(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _open_image(encoded):
    if not isinstance(encoded, str):
        raise ValueError("An encoded image is required.")
    try:
        image_data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The image is not valid base64.") from error
    if not image_data or len(image_data) > 20 * 1024 * 1024:
        raise ValueError("Image size is outside the 20 MB limit.")

    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Use PNG, JPEG, or WebP.")
            if image.width > MAX_IMAGE_SIDE or image.height > MAX_IMAGE_SIDE:
                raise ValueError("The image dimensions exceed the 8192 px side limit.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image dimensions exceed the 16 megapixel limit.")
            image.load()
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            return normalized
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("The image dimensions exceed the supported limit.") from error
    except OSError as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def _validate_prompt(payload):
    if not isinstance(payload, dict):
        raise ValueError("A prompt object is required.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        raise ValueError("A prompt object is required.")
    if prompt.get("type") != "box":
        raise ValueError("Only a two-point box prompt is supported.")
    x1 = prompt.get("x1")
    y1 = prompt.get("y1")
    x2 = prompt.get("x2")
    y2 = prompt.get("y2")
    values = (x1, y1, x2, y2)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("Box coordinates must be finite numbers.")
    try:
        numeric_values = [float(value) for value in values]
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("Box coordinates must be finite numbers.") from error
    if not all(math.isfinite(value) for value in numeric_values):
        raise ValueError("Box coordinates must be finite numbers.")
    x1, y1, x2, y2 = numeric_values
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("Box coordinates must define a non-empty box inside the image.")
    return {
        "type": "box",
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "coordinate_space": "pixels",
        "origin": "top-left",
    }


def _load_model():
    global MODEL, LOAD_ERROR
    if MODEL is not None:
        return
    if not _2D_ENABLED:
        LOAD_ERROR = "MedSAM2 2D inference is disabled."
        return
    if CHECKPOINT_REVISION == "not-provisioned":
        LOAD_ERROR = "Set MEDSAM2_CHECKPOINT_REVISION to the exact reviewed revision."
        return
    if not CHECKPOINT_PATH.is_file():
        LOAD_ERROR = "MedSAM2 checkpoint is missing; provision it without startup downloads."
        return
    if DEVICE not in {"cpu", "cuda"}:
        LOAD_ERROR = "MEDSAM2_DEVICE must be 'cpu' or 'cuda'."
        return

    try:
        import torch

        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly selected but no PyTorch GPU is available."
            )
        from sam2.build_sam import build_sam2_video_predictor_npz

        torch.set_float32_matmul_precision("high")
        MODEL = build_sam2_video_predictor_npz(
            MODEL_CONFIG,
            str(CHECKPOINT_PATH),
            device=DEVICE,
        )
        MODEL.eval()
        LOAD_ERROR = None
    except Exception as error:
        LOAD_ERROR = str(error)
        logging.exception("MedSAM2 model could not be loaded")


def _infer_mask(image, prompt):
    if MODEL is None:
        raise RuntimeError("MedSAM2 is unavailable; the model is not loaded.")

    import numpy as np
    import torch
    from PIL import Image

    resized = image.resize((512, 512), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32).copy() / 255.0
    images = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1)
    images = ((images - mean) / std).to(DEVICE)
    box = np.asarray(
        [prompt["x1"], prompt["y1"], prompt["x2"], prompt["y2"]],
        dtype=np.float32,
    )
    inference_state = None
    try:
        autocast = (
            torch.autocast(
                "cuda",
                dtype=(
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                ),
            )
            if DEVICE == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast:
            inference_state = MODEL.init_state(
                images,
                image.height,
                image.width,
                offload_video_to_cpu=False,
                offload_state_to_cpu=False,
            )
            _, _, mask_logits = MODEL.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=1,
                box=box,
            )
            mask = (mask_logits[0, 0] > 0.0).to(torch.uint8).cpu().numpy()
    finally:
        if inference_state is not None:
            del inference_state
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    if mask.shape != (image.height, image.width):
        raise RuntimeError("MedSAM2 returned a mask with unexpected dimensions.")
    if not mask.any():
        raise RuntimeError("MedSAM2 returned an empty mask; no result was saved.")
    return mask


def _save_mask(mask):
    from PIL import Image

    if not isinstance(mask, Image.Image) or mask.mode != "L":
        raise ValueError("A grayscale segmentation mask is required.")
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    artifact_id = uuid.uuid4().hex
    path = ARTIFACT_ROOT / f"{artifact_id}.png"
    mask.save(path, format="PNG")
    return artifact_id


def _read_mask_artifact(artifact_id):
    if not isinstance(artifact_id, str) or not ARTIFACT_ID_PATTERN.fullmatch(artifact_id):
        raise ValueError("Unknown or invalid artifact ID.")

    root = ARTIFACT_ROOT.resolve()
    path = (root / f"{artifact_id}.png").resolve()
    if path.parent != root or not path.is_file():
        raise FileNotFoundError("Unknown or unavailable artifact ID.")
    raw = path.read_bytes()
    if not raw or len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("The mask artifact exceeds the response size limit.")
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as mask:
        if mask.format != "PNG" or mask.mode != "L":
            raise ValueError("The stored mask artifact is invalid.")
        if (
            mask.width > MAX_IMAGE_SIDE
            or mask.height > MAX_IMAGE_SIDE
            or mask.width * mask.height > MAX_IMAGE_PIXELS
        ):
            raise ValueError("The stored mask dimensions exceed the supported limit.")
        mask.verify()
    return raw


class MedSAM2Handler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        logging.info("MedSAM2 request: %s", format_string % args)

    def do_GET(self):
        if self.path == "/health":
            status = "ready" if _2D_ENABLED and MODEL is not None else "unavailable"
            _send_json(self, 200 if status == "ready" else 503, {
                "status": status,
                "mock": False,
                "model": "medsam2",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "checkpoint_loaded": MODEL is not None,
                "device": DEVICE,
                "device_supported": status == "ready",
                "3d_enabled": False,
                "2d_enabled": _2D_ENABLED,
                "error": None if LOAD_ERROR is None else "MedSAM2 is unavailable.",
            })
            return
        artifact_match = re.fullmatch(r"/v1/artifacts/([A-Fa-f0-9]{32})", self.path)
        if artifact_match:
            artifact_id = artifact_match.group(1)
            try:
                body = _read_mask_artifact(artifact_id)
            except FileNotFoundError:
                _send_json(self, 404, {"error": "Unknown or unavailable artifact ID."})
                return
            except (OSError, ValueError):
                logging.exception("MedSAM2 mask artifact is unavailable")
                _send_json(self, 500, {"error": "The mask artifact is invalid or unavailable."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="medsam2-mask-{artifact_id}.png"',
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/capabilities":
            ready = _2D_ENABLED and MODEL is not None
            _send_json(self, 200, {
                "mock": False,
                "model": "medsam2",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "tasks": ["2d_segmentation"] if ready else [],
                "media_types": ["image/png", "image/jpeg", "image/webp"],
                "3d_enabled": False,
                "2d_enabled": _2D_ENABLED,
                "status": "ready" if ready else "unavailable",
                "prompt_types": ["box"],
                "device": DEVICE,
                "device_supported": ready,
            })
            return
        _send_json(self, 404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/v1/infer/2d_segmentation":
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
            if not isinstance(payload, dict):
                raise ValueError("The request body must be a JSON object.")
            if payload.get("schema_version") != "1.0":
                raise ValueError("Unsupported schema_version.")
            request_id = payload.get("request_id")
            if not isinstance(request_id, str):
                raise ValueError("A request_id is required.")
            if payload.get("model") != "medsam2" or payload.get("task") != "2d_segmentation":
                raise ValueError("Only MedSAM2 2D segmentation requests are supported.")
            input_data = payload.get("input")
            if not isinstance(input_data, dict):
                raise ValueError("A JSON input object is required.")
            image = _open_image(input_data.get("data_base64"))
            prompt = _validate_prompt(payload.get("parameters", {}))
            if prompt["x2"] > image.width or prompt["y2"] > image.height:
                raise ValueError("Box coordinates exceed the image dimensions.")
        except (UnicodeDecodeError, json.JSONDecodeError, binascii.Error, ValueError) as error:
            _send_json(self, 400, {"error": str(error)})
            return

        started = time.monotonic()
        if not _2D_ENABLED or MODEL is None:
            _send_json(self, 503, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "unavailable",
                "model": {
                    "id": "medsam2",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": "pytorch-sam2-video-predictor",
                    "device": DEVICE,
                    "device_supported": False,
                },
                "task": "2d_segmentation",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "unavailable",
                    "message": "MedSAM2 is unavailable; verify the checkpoint, 2D enable flag, and selected device.",
                },
                "timing_ms": int((time.monotonic() - started) * 1000),
            })
            return

        try:
            mask = _infer_mask(image, prompt)
            from PIL import Image

            mask_image = Image.fromarray(mask.astype("uint8") * 255, mode="L")
            artifact_id = _save_mask(mask_image)
        except Exception:
            logging.exception("MedSAM2 2D inference failed")
            _send_json(self, 500, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "failed",
                "model": {
                    "id": "medsam2",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": "pytorch-sam2-video-predictor",
                    "device": DEVICE,
                },
                "task": "2d_segmentation",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "failed",
                    "message": "MedSAM2 inference failed; no mask was produced.",
                },
                "timing_ms": int((time.monotonic() - started) * 1000),
            })
            return

        response = {
            "schema_version": "1.0",
            "request_id": request_id,
            "status": "succeeded",
            "model": {
                "id": "medsam2",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "runtime": "pytorch-sam2-video-predictor",
                "device": DEVICE,
                "device_supported": True,
            },
            "task": "2d_segmentation",
            "result": {
                "dimensions": {
                    "width": image.width,
                    "height": image.height,
                },
                "prompt": prompt,
                "source_geometry": "original_image_pixels_top_left",
                "mask_artifact_id": artifact_id,
            },
            "artifacts": [{"id": artifact_id, "media_type": "image/png"}],
            "warnings": [
                "Research and education testing only; the candidate mask is not clinically validated."
            ],
            "timing_ms": int((time.monotonic() - started) * 1000),
        }
        if len(json.dumps(response).encode("utf-8")) > MAX_RESPONSE_BYTES:
            _send_json(self, 413, {"error": "The generated MedSAM2 response exceeds the size limit."})
            return
        _send_json(self, 200, response)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _load_model()
    server = HTTPServer((HOST, PORT), MedSAM2Handler)
    logging.info("MedSAM2 worker listening on http://%s:%s", HOST, PORT)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

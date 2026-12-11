import base64
import binascii
import io
import json
import logging
import os
import time
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


HOST = "0.0.0.0"
PORT = int(os.environ.get("ORDIN_MEDSIGLIP_PORT", "8781"))
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 8192
MAX_CANDIDATES = 32
MAX_CANDIDATE_LENGTH = 160

MODEL = None
PROCESSOR = None
LOAD_ERROR = None
DEVICE = os.environ.get("MEDSIGLIP_DEVICE", "cuda").lower()
CHECKPOINT_PATH = Path(os.environ.get(
    "MEDSIGLIP_CHECKPOINT_PATH",
    "/data/checkpoints/medsiglip/google-medsiglip-448",
)).expanduser()
CHECKPOINT_REVISION = os.environ.get(
    "MEDSIGLIP_CHECKPOINT_REVISION",
    "not-provisioned",
)
RUNTIME = "transformers-pytorch"


def _send_json(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _load_model():
    global MODEL, PROCESSOR, LOAD_ERROR
    if MODEL is not None:
        return
    try:
        if DEVICE not in {"cuda", "cpu"}:
            raise RuntimeError("MEDSIGLIP_DEVICE must be 'cuda' or 'cpu'.")
        if CHECKPOINT_REVISION == "not-provisioned":
            raise RuntimeError(
                "Set MEDSIGLIP_CHECKPOINT_REVISION to the exact reviewed "
                "Hugging Face revision."
            )
        if not CHECKPOINT_PATH.is_dir():
            raise RuntimeError(
                "MedSigLIP checkpoint is missing. Provision it into "
                "MEDSIGLIP_CHECKPOINT_PATH; worker startup does not download checkpoints."
            )

        import torch
        from transformers import AutoModel, AutoProcessor

        if DEVICE == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was explicitly selected but is unavailable. "
                    "Do not silently fall back to CPU."
                )
            selected_device = torch.device("cuda")
        else:
            selected_device = torch.device("cpu")

        PROCESSOR = AutoProcessor.from_pretrained(
            str(CHECKPOINT_PATH),
            local_files_only=True,
        )
        MODEL = AutoModel.from_pretrained(
            str(CHECKPOINT_PATH),
            local_files_only=True,
        ).to(selected_device).eval()
        LOAD_ERROR = None
    except Exception as error:
        LOAD_ERROR = str(error)
        logging.exception("MedSigLIP model could not be loaded")


def _open_image(encoded):
    from PIL import Image, ImageOps

    if not isinstance(encoded, str):
        raise ValueError("An encoded image is required.")
    try:
        image_data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The image is not valid base64.") from error
    if not image_data or len(image_data) > 20 * 1024 * 1024:
        raise ValueError("Image size is outside the 20 MB limit.")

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
            return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("The image dimensions exceed the supported limit.") from error
    except OSError as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def _validate_candidates(parameters):
    candidates = parameters.get("texts") if isinstance(parameters, dict) else None
    candidate_ids = parameters.get("candidate_ids") if isinstance(parameters, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Provide at least one text candidate.")
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"Use no more than {MAX_CANDIDATES} text candidates.")
    if not isinstance(candidate_ids, list) or len(candidate_ids) != len(candidates):
        raise ValueError("candidate_ids must match the text candidates.")
    seen_text = set()
    seen_ids = set()
    validated = []
    for candidate_id, text in zip(candidate_ids, candidates):
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("Every candidate_id must be non-empty text.")
        if not isinstance(text, str):
            raise ValueError("Every text candidate must be text.")
        text = text.strip()
        if not text or len(text) > MAX_CANDIDATE_LENGTH:
            raise ValueError(
                f"Each candidate must contain 1 to {MAX_CANDIDATE_LENGTH} characters."
            )
        if text.casefold() in seen_text or candidate_id in seen_ids:
            raise ValueError("Remove duplicate candidate IDs or text.")
        seen_text.add(text.casefold())
        seen_ids.add(candidate_id)
        validated.append((candidate_id, text))
    return validated


class MedSigLIPHandler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        logging.info("MedSigLIP request: %s", format_string % args)

    def do_GET(self):
        if self.path == "/health":
            status = "ready" if MODEL is not None else "unavailable"
            _send_json(self, 200 if status == "ready" else 503, {
                "status": status,
                "mock": False,
                "model": "medsiglip-448",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "checkpoint_loaded": MODEL is not None,
                "device": DEVICE,
                "device_supported": MODEL is not None,
                "error": None if LOAD_ERROR is None else "MedSigLIP is unavailable.",
            })
            return
        if self.path == "/v1/capabilities":
            _send_json(self, 200, {
                "mock": False,
                "model": "medsiglip",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "tasks": ["image_text_similarity"] if MODEL is not None else [],
                "media_types": ["image/png", "image/jpeg", "image/webp"],
                "device": DEVICE,
                "device_supported": MODEL is not None,
                "status": "ready" if MODEL is not None else "unavailable",
                "limits": {
                    "max_request_bytes": MAX_REQUEST_BYTES,
                    "max_image_pixels": MAX_IMAGE_PIXELS,
                    "max_image_side": MAX_IMAGE_SIDE,
                    "max_candidates": MAX_CANDIDATES,
                    "max_candidate_length": MAX_CANDIDATE_LENGTH,
                },
            })
            return
        _send_json(self, 404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/v1/infer/image_text_similarity":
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
            image = _open_image(input_data.get("data_base64"))
            candidates = _validate_candidates(payload.get("parameters"))
        except (UnicodeDecodeError, json.JSONDecodeError, binascii.Error, ValueError) as error:
            _send_json(self, 400, {"error": str(error)})
            return

        if MODEL is None:
            _send_json(self, 503, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "unavailable",
                "model": {
                    "id": "medsiglip",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": RUNTIME,
                },
                "task": "image_text_similarity",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "unavailable",
                    "message": "MedSigLIP is unavailable; the checkpoint may not be provisioned.",
                },
                "timing_ms": 0,
            })
            return

        started = time.monotonic()
        try:
            import torch

            texts = [text for _, text in candidates]
            inputs = PROCESSOR(
                text=texts,
                images=image,
                padding="max_length",
                return_tensors="pt",
            )
            selected_device = torch.device(DEVICE)
            inputs = inputs.to(selected_device)
            with torch.inference_mode():
                outputs = MODEL(**inputs)
                logits = outputs.logits_per_image[0]
            scores = [float(score) for score in logits.detach().cpu().tolist()]
            order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
            ranked = [
                {
                    "candidate_id": candidates[index][0],
                    "text": candidates[index][1],
                    "score": scores[index],
                    "rank": rank,
                }
                for rank, index in enumerate(order, start=1)
            ]
        except Exception:
            logging.exception("MedSigLIP inference failed")
            _send_json(self, 500, {
                "schema_version": "1.0",
                "request_id": request_id,
                "status": "failed",
                "model": {
                    "id": "medsiglip",
                    "checkpoint_revision": CHECKPOINT_REVISION,
                    "runtime": RUNTIME,
                },
                "task": "image_text_similarity",
                "result": {},
                "artifacts": [],
                "warnings": [],
                "error": {
                    "code": "failed",
                    "message": "MedSigLIP inference failed; no result was produced.",
                },
                "timing_ms": 0,
            })
            return

        response = {
            "schema_version": "1.0",
            "request_id": request_id,
            "status": "succeeded",
            "model": {
                "id": "medsiglip",
                "checkpoint_revision": CHECKPOINT_REVISION,
                "runtime": RUNTIME,
                "device": DEVICE,
                "device_supported": True,
            },
            "task": "image_text_similarity",
            "result": {
                "candidates": ranked,
                "score_semantics": "raw_similarity_not_probability",
                "preprocessing": {
                    "image_resolution": [448, 448],
                    "text_padding": "max_length",
                    "orientation": "exif_transposed",
                    "color": "RGB",
                    "normalization": "official AutoProcessor",
                },
            },
            "artifacts": [],
            "warnings": [
                "Experimental raw similarity output; this is not a probability or diagnosis."
            ],
            "timing_ms": int((time.monotonic() - started) * 1000),
        }
        if len(json.dumps(response).encode("utf-8")) > MAX_RESPONSE_BYTES:
            _send_json(self, 413, {
                "error": "The generated MedSigLIP response exceeds the size limit."
            })
            return
        _send_json(self, 200, response)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _load_model()
    server = HTTPServer((HOST, PORT), MedSigLIPHandler)
    logging.info(
        "MedSigLIP mock-independent worker listening on http://%s:%s",
        HOST,
        PORT,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

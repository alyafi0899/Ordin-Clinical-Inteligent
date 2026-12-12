import io
import math
import json
import os
import re
import urllib.error
import urllib.request
import warnings
from urllib.parse import urlsplit


DEFAULT_SERVICE_URL = os.environ.get(
    "ORDIN_PATH_FOUNDATION_URL",
    "http://127.0.0.1:8785",
).rstrip("/")
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
PATCH_SIZE = 224
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 16_000_000
EMBEDDING_DIMENSIONS = 384
ARTIFACT_ID_PATTERN = re.compile(r"[A-Fa-f0-9]{32}\Z")


class PathFoundationError(RuntimeError):
    pass


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_loopback_url(service_url):
    try:
        parsed = urlsplit(service_url)
    except ValueError as error:
        raise PathFoundationError("The Path Foundation service URL is invalid.") from error
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise PathFoundationError(
            "The Path Foundation service must use a plain HTTP loopback URL."
        )


def prepare_patch(image_data):
    if not isinstance(image_data, bytes) or not image_data:
        raise PathFoundationError("Select a readable H&E pathology image first.")
    if len(image_data) > MAX_REQUEST_BYTES:
        raise PathFoundationError("The pathology image exceeds the 20 MB limit.")

    from PIL import Image, ImageOps

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise PathFoundationError("Use PNG, JPEG, or WebP images.")
                if (
                    image.width > MAX_IMAGE_SIDE
                    or image.height > MAX_IMAGE_SIDE
                    or image.width * image.height > MAX_IMAGE_PIXELS
                ):
                    raise PathFoundationError(
                        "The pathology image exceeds the 8192 px side or 16 megapixel limit."
                    )
                image.load()
                oriented = ImageOps.exif_transpose(image).convert("RGB")
                patch = ImageOps.fit(
                    oriented,
                    (PATCH_SIZE, PATCH_SIZE),
                    method=Image.Resampling.LANCZOS,
                )
                output = io.BytesIO()
                patch.save(output, format="PNG")
                return output.getvalue()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise PathFoundationError(
            "The pathology image exceeds the supported pixel limit."
        ) from error
    except OSError as error:
        raise PathFoundationError("The uploaded file is not a readable image.") from error


def embed_patch(image_data, service_url=DEFAULT_SERVICE_URL, timeout=60):
    _validate_loopback_url(service_url)
    image_data = prepare_patch(image_data)

    import base64

    body = json.dumps({
        "schema_version": "1.0",
        "request_id": "path-foundation-" + os.urandom(12).hex(),
        "model": "path-foundation",
        "task": "pathology_embedding",
        "input": {
            "media_type": "image/png",
            "data_base64": base64.b64encode(image_data).decode("ascii"),
        },
        "parameters": {
            "patch_width": PATCH_SIZE,
            "patch_height": PATCH_SIZE,
        },
    }).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise PathFoundationError("The Path Foundation request exceeds the limit.")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/infer/pathology_embedding",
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
        raise PathFoundationError(
            f"The Path Foundation worker rejected the request: {message}"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise PathFoundationError(
            "The local Path Foundation worker is unavailable or timed out."
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise PathFoundationError("The Path Foundation response exceeds 48 MB.")
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PathFoundationError("The Path Foundation worker returned malformed JSON.") from error
    if not isinstance(response, dict):
        raise PathFoundationError("The Path Foundation worker returned an invalid response.")
    if response.get("schema_version") != "1.0":
        raise PathFoundationError("The Path Foundation worker returned an unsupported schema.")
    if response.get("status") != "succeeded":
        error = response.get("error")
        message = error.get("message") if isinstance(error, dict) else None
        raise PathFoundationError(message or "Path Foundation did not produce a result.")

    result = response.get("result")
    if not isinstance(result, dict):
        raise PathFoundationError("Path Foundation returned malformed embedding metadata.")
    if result.get("dimensions") != EMBEDDING_DIMENSIONS:
        raise PathFoundationError("Path Foundation returned an unexpected embedding dimension.")
    if not isinstance(result.get("embedding_artifact_id"), str):
        raise PathFoundationError("Path Foundation did not return a safe embedding artifact ID.")
    if not isinstance(result.get("preprocessing"), dict):
        raise PathFoundationError("Path Foundation returned malformed preprocessing metadata.")
    return response


def fetch_embedding_artifact(
    artifact_id,
    service_url=DEFAULT_SERVICE_URL,
    timeout=15,
):
    if not isinstance(artifact_id, str) or not ARTIFACT_ID_PATTERN.fullmatch(artifact_id):
        raise PathFoundationError("The Path Foundation artifact ID is invalid.")
    _validate_loopback_url(service_url)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/artifacts/{artifact_id}",
        headers={"Accept": "application/json"},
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
        raise PathFoundationError(
            f"The Path Foundation artifact could not be retrieved: {message}"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise PathFoundationError(
            "The local Path Foundation worker is unavailable or timed out."
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise PathFoundationError("The Path Foundation artifact exceeds 48 MB.")
    try:
        artifact = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PathFoundationError(
            "The Path Foundation worker returned a malformed embedding artifact."
        ) from error
    values = artifact.get("values") if isinstance(artifact, dict) else None
    if (
        not isinstance(artifact, dict)
        or artifact.get("dimensions") != EMBEDDING_DIMENSIONS
        or artifact.get("dtype") != "float32"
        or not isinstance(values, list)
        or len(values) != EMBEDDING_DIMENSIONS
        or any(not _is_finite_number(value) for value in values)
    ):
        raise PathFoundationError(
            "The Path Foundation worker returned an invalid embedding artifact."
        )
    return raw

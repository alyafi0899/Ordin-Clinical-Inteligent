import base64
import binascii
import re
from typing import Any, Dict


SCHEMA_VERSION = "1.0"
TERMINAL_STATUSES = {
    "succeeded",
    "rejected",
    "failed",
    "timed_out",
    "unavailable",
}

MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
MAX_REQUEST_PARAMETERS_BYTES = 64 * 1024
MAX_TEXT_CANDIDATES = 32
MAX_TEXT_LENGTH = 160
MAX_AUDIO_SECONDS = 300
MAX_ECG_SAMPLES = 120_000
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 8192
DEFAULT_TIMEOUT_SECONDS = 60

TASK_MODALITIES = {
    ("medsiglip", "image_text_similarity"): "image",
    ("medsam2", "2d_segmentation"): "image",
    ("path-foundation", "pathology_embedding"): "image",
}


class ContractError(ValueError):
    pass


def _is_plain_object(value: Any) -> bool:
    return isinstance(value, dict)


def validate_request(payload: Any) -> Dict[str, Any]:
    if not _is_plain_object(payload):
        raise ContractError("The request body must be a JSON object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("Unsupported or missing request schema_version.")

    request_id = payload.get("request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", request_id):
        raise ContractError("request_id must contain 8 to 128 URL-safe characters.")

    model = payload.get("model")
    task = payload.get("task")
    if not isinstance(model, str) or not isinstance(task, str):
        raise ContractError("model and task are required strings.")
    if (model, task) not in TASK_MODALITIES:
        raise ContractError("The model/task combination is unsupported.")

    request_input = payload.get("input")
    if not _is_plain_object(request_input):
        raise ContractError("input must be a JSON object.")
    media_type = request_input.get("media_type")
    if not isinstance(media_type, str) or not media_type:
        raise ContractError("input.media_type is required.")
    expected_modality = TASK_MODALITIES[(model, task)]
    modality_prefixes = {
        "image": ("image/",),
        "audio": ("audio/",),
        "ecg": ("application/json",),
    }
    if not media_type.startswith(modality_prefixes[expected_modality]):
        raise ContractError("The media type is unsupported for the selected task.")
    if request_input.get("artifact_id") is not None:
        if not isinstance(request_input["artifact_id"], str):
            raise ContractError("input.artifact_id must be a string.")
        if "data_base64" in request_input:
            raise ContractError("Provide either data_base64 or artifact_id, not both.")
    else:
        encoded = request_input.get("data_base64")
        if not isinstance(encoded, str):
            raise ContractError("input.data_base64 or input.artifact_id is required.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ContractError("input.data_base64 is malformed.") from error
        if len(data) > MAX_REQUEST_BYTES:
            raise ContractError("The decoded request payload exceeds the 20 MB limit.")

    parameters = payload.get("parameters")
    if parameters is not None and not _is_plain_object(parameters):
        raise ContractError("parameters must be a JSON object.")

    return payload


def validate_response(payload: Any) -> Dict[str, Any]:
    if not _is_plain_object(payload):
        raise ContractError("The worker returned a non-object response.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("The worker returned an unsupported response schema.")
    status = payload.get("status")
    if status not in TERMINAL_STATUSES:
        raise ContractError("The worker returned an invalid terminal status.")
    if not isinstance(payload.get("request_id"), str):
        raise ContractError("The worker response is missing request_id.")
    if not isinstance(payload.get("task"), str):
        raise ContractError("The worker response is missing task.")
    model = payload.get("model")
    if not _is_plain_object(model):
        raise ContractError("The worker response is missing model metadata.")
    if not isinstance(payload.get("result"), dict):
        raise ContractError("The worker response is missing a result object.")
    if not isinstance(payload.get("artifacts"), list):
        raise ContractError("The worker response has invalid artifact metadata.")
    if not isinstance(payload.get("warnings"), list):
        raise ContractError("The worker response has invalid warnings.")
    if status != "succeeded" and payload["result"] != {}:
        raise ContractError("A rejected or failed response must not contain result data.")
    return payload

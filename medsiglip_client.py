import base64
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit


DEFAULT_SERVICE_URL = os.environ.get(
    "ORDIN_MEDSIGLIP_URL",
    "http://127.0.0.1:8781",
).rstrip("/")
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
MAX_CANDIDATES = 32
MAX_CANDIDATE_LENGTH = 160


class MedSigLIPError(RuntimeError):
    pass


def _validate_loopback_url(service_url):
    try:
        parsed = urlsplit(service_url)
    except ValueError as error:
        raise MedSigLIPError("The MedSigLIP service URL is invalid.") from error
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise MedSigLIPError(
            "The MedSigLIP service must use a plain HTTP loopback URL."
        )


def _validate_candidates(candidates):
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise MedSigLIPError("Enter at least one text candidate.")
    if len(candidates) > MAX_CANDIDATES:
        raise MedSigLIPError(
            f"Use no more than {MAX_CANDIDATES} text candidates."
        )
    validated = []
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            raise MedSigLIPError("Every text candidate must be text.")
        candidate = candidate.strip()
        if not candidate or len(candidate) > MAX_CANDIDATE_LENGTH:
            raise MedSigLIPError(
                "Each text candidate must contain 1 to "
                f"{MAX_CANDIDATE_LENGTH} characters."
            )
        normalized = candidate.casefold()
        if normalized in seen:
            raise MedSigLIPError("Remove duplicate text candidates.")
        seen.add(normalized)
        validated.append(candidate)
    return validated


def compare_image_text(image_data, candidates, service_url=DEFAULT_SERVICE_URL, timeout=60):
    if not isinstance(image_data, bytes) or not image_data:
        raise MedSigLIPError("Select a readable medical image first.")
    if len(image_data) > MAX_REQUEST_BYTES:
        raise MedSigLIPError("The image exceeds the 20 MB request limit.")
    candidates = _validate_candidates(candidates)
    _validate_loopback_url(service_url)

    body = json.dumps({
        "schema_version": "1.0",
        "request_id": "medsiglip-" + os.urandom(12).hex(),
        "model": "medsiglip",
        "task": "image_text_similarity",
        "input": {
            "media_type": "image/jpeg",
            "data_base64": base64.b64encode(image_data).decode("ascii"),
        },
        "parameters": {
            "candidate_ids": [str(index) for index in range(len(candidates))],
            "texts": candidates,
        },
    }).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise MedSigLIPError("The MedSigLIP request exceeds the 20 MB limit.")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/infer/image_text_similarity",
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
        except (json.JSONDecodeError, AttributeError):
            message = detail or f"HTTP {error.code}"
        raise MedSigLIPError(
            f"The MedSigLIP worker rejected the request: {message}"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise MedSigLIPError(
            "The local MedSigLIP worker is unavailable or timed out. "
            "Start the medsiglip Docker profile and verify the checkpoint."
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise MedSigLIPError("The MedSigLIP response exceeds the 48 MB limit.")
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MedSigLIPError("The MedSigLIP worker returned malformed JSON.") from error
    if not isinstance(response, dict):
        raise MedSigLIPError("The MedSigLIP worker returned an invalid response.")
    if response.get("schema_version") != "1.0":
        raise MedSigLIPError("The MedSigLIP worker returned an unsupported schema.")
    if response.get("status") != "succeeded":
        message = response.get("error", {}).get("message") if isinstance(response.get("error"), dict) else None
        raise MedSigLIPError(message or "MedSigLIP did not return a successful result.")

    result = response.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("candidates"), list):
        raise MedSigLIPError("MedSigLIP returned malformed similarity data.")
    if len(result["candidates"]) != len(candidates):
        raise MedSigLIPError("MedSigLIP returned an unexpected candidate count.")
    if result.get("score_semantics") != "raw_similarity_not_probability":
        raise MedSigLIPError("MedSigLIP returned unsupported score semantics.")

    validated = []
    for rank, candidate in enumerate(result["candidates"], start=1):
        if not isinstance(candidate, dict):
            raise MedSigLIPError("MedSigLIP returned a malformed candidate.")
        if candidate.get("text") not in candidates:
            raise MedSigLIPError("MedSigLIP returned an unexpected candidate.")
        score = candidate.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise MedSigLIPError("MedSigLIP returned an invalid raw score.")
        if candidate.get("rank") != rank:
            raise MedSigLIPError("MedSigLIP returned inconsistent rankings.")
        validated.append({
            "candidate_id": candidate["candidate_id"],
            "text": candidate["text"],
            "score": float(score),
            "rank": rank,
        })
    return {
        "model": "MedSigLIP 448",
        "checkpoint_revision": response.get("model", {}).get(
            "checkpoint_revision",
            "unknown",
        ),
        "device": response.get("model", {}).get("device", "unknown"),
        "runtime": response.get("model", {}).get("runtime", "unknown"),
        "score_semantics": "raw_similarity_not_probability",
        "candidates": validated,
        "warnings": response.get("warnings", []),
    }

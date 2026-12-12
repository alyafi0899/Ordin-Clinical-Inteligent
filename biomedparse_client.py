import base64
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit


DEFAULT_SERVICE_URL = os.environ.get(
    "ORDIN_BIOMEDPARSE_URL",
    "http://127.0.0.1:8765",
).rstrip("/")
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024
MAX_TARGETS = 32
MAX_TARGET_LENGTH = 160
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_CAPABILITIES_BYTES = 256 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


_LOCAL_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


class BiomedParseError(RuntimeError):
    pass


def get_capabilities(service_url=DEFAULT_SERVICE_URL, timeout=5):
    _validate_service_url(service_url)
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/capabilities",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with _LOCAL_OPENER.open(request, timeout=timeout) as response:
            response_data = response.read(MAX_CAPABILITIES_BYTES + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        try:
            response_error = json.loads(detail).get("error")
        except (json.JSONDecodeError, AttributeError):
            response_error = None
        if error.code == 503 and isinstance(response_error, str):
            raise BiomedParseError(response_error) from error
        raise BiomedParseError(
            "The BiomedParse worker does not expose modality capabilities. "
            "Restart it with the updated worker."
        ) from error
    except OSError as error:
        raise BiomedParseError(
            "The local BiomedParse service did not return a response. Check its "
            "Docker logs and try again."
        ) from error

    if len(response_data) > MAX_CAPABILITIES_BYTES:
        raise BiomedParseError("BiomedParse capabilities exceed the size limit.")
    try:
        result = json.loads(response_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BiomedParseError(
            "BiomedParse returned invalid modality capabilities."
        ) from error

    datasets = result.get("datasets") if isinstance(result, dict) else None
    if not isinstance(datasets, dict) or not datasets:
        raise BiomedParseError(
            "BiomedParse did not report any supported 2D datasets."
        )
    validated_datasets = {}
    for dataset, targets in datasets.items():
        if (
            not isinstance(dataset, str)
            or not dataset.strip()
            or not isinstance(targets, list)
            or not targets
            or any(not isinstance(target, str) or not target.strip() for target in targets)
            or len(set(targets)) != len(targets)
        ):
            raise BiomedParseError(
                "BiomedParse returned invalid modality capabilities."
            )
        validated_datasets[dataset] = targets
    return validated_datasets


def _validate_service_url(service_url):
    try:
        parsed = urlsplit(service_url)
    except ValueError as error:
        raise BiomedParseError("The BiomedParse service URL is invalid.") from error

    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise BiomedParseError(
            "The BiomedParse service must use a plain HTTP loopback URL."
        )


def _decode_png(value, field_name):
    if not isinstance(value, str):
        raise BiomedParseError(f"BiomedParse response is missing {field_name}.")

    try:
        image_data = base64.b64decode(value, validate=True)
    except (ValueError, base64.binascii.Error) as error:
        raise BiomedParseError(
            f"BiomedParse returned invalid {field_name} data."
        ) from error

    if not image_data.startswith(PNG_SIGNATURE):
        raise BiomedParseError(f"BiomedParse returned a non-PNG {field_name}.")
    return image_data


def _validate_targets(targets):
    if not isinstance(targets, (list, tuple)) or not targets:
        raise BiomedParseError("Enter at least one region prompt.")
    if len(targets) > MAX_TARGETS:
        raise BiomedParseError(
            f"Use no more than {MAX_TARGETS} region prompts per image."
        )

    validated_targets = []
    seen = set()
    for target in targets:
        if not isinstance(target, str):
            raise BiomedParseError("Every region prompt must be text.")
        target = target.strip()
        if not target or len(target) > MAX_TARGET_LENGTH:
            raise BiomedParseError(
                f"Each region prompt must contain 1 to {MAX_TARGET_LENGTH} characters."
            )
        normalized = target.casefold()
        if normalized in seen:
            raise BiomedParseError("Remove duplicate region prompts.")
        seen.add(normalized)
        validated_targets.append(target)
    return validated_targets


def segment_image_regions(
    image_data,
    dataset,
    targets,
    service_url=DEFAULT_SERVICE_URL,
    timeout=600,
):
    if not isinstance(image_data, bytes) or not image_data:
        raise BiomedParseError("Select a readable medical image first.")
    if len(image_data) > MAX_IMAGE_BYTES:
        raise BiomedParseError("Medical image exceeds the 20 MB limit.")
    if not isinstance(dataset, str) or not dataset.strip():
        raise BiomedParseError("Choose a supported BiomedParse dataset.")
    targets = _validate_targets(targets)
    _validate_service_url(service_url)

    request_body = json.dumps(
        {
            "image_base64": base64.b64encode(image_data).decode("ascii"),
            "dataset": dataset,
            "targets": targets,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{service_url.rstrip('/')}/v1/segment-regions",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with _LOCAL_OPENER.open(request, timeout=timeout) as response:
            response_data = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        try:
            message = json.loads(detail).get("error", detail)
        except (json.JSONDecodeError, AttributeError):
            message = detail or f"HTTP {error.code}"
        raise BiomedParseError(f"BiomedParse rejected the image: {message}") from error
    except OSError as error:
        raise BiomedParseError(
            "The local BiomedParse service did not return a response. Check its "
            "Docker logs and try again."
        ) from error

    if len(response_data) > MAX_RESPONSE_BYTES:
        raise BiomedParseError("BiomedParse response exceeds the size limit.")

    try:
        result = json.loads(response_data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BiomedParseError("BiomedParse returned an invalid response.") from error

    if not isinstance(result, dict):
        raise BiomedParseError("BiomedParse returned an invalid response.")

    if result.get("dataset") != dataset:
        raise BiomedParseError("BiomedParse returned an unexpected dataset.")
    returned_targets = result.get("targets")
    if returned_targets != targets:
        raise BiomedParseError("BiomedParse returned unexpected segmentation targets.")

    area_fractions = result.get("mask_area_fraction")
    if not isinstance(area_fractions, dict) or set(area_fractions) != set(targets):
        raise BiomedParseError("BiomedParse response is missing mask area data.")

    validated_area_fractions = {}
    for target in targets:
        value = area_fractions.get(target)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise BiomedParseError("BiomedParse returned invalid mask area data.")
        validated_area_fractions[target] = float(value)

    overlay_png = _decode_png(result.get("overlay_png"), "overlay")
    response_regions = result.get("region_overlays")
    if not isinstance(response_regions, list) or len(response_regions) != len(targets):
        raise BiomedParseError(
            "BiomedParse response is missing individual region overlays."
        )

    validated_regions = []
    for target, region in zip(targets, response_regions):
        if not isinstance(region, dict) or region.get("target") != target:
            raise BiomedParseError(
                "BiomedParse returned unexpected individual region overlays."
            )
        area_fraction = region.get("mask_area_fraction")
        if (
            isinstance(area_fraction, bool)
            or not isinstance(area_fraction, (int, float))
            or not 0 <= area_fraction <= 1
            or float(area_fraction) != validated_area_fractions[target]
        ):
            raise BiomedParseError(
                "BiomedParse returned invalid individual mask area data."
            )
        status = region.get("status")
        if not isinstance(status, str) or status not in {
            "candidate",
            "duplicate",
            "empty",
            "unsupported",
            "rejected",
        }:
            raise BiomedParseError(
                "BiomedParse returned an invalid region status."
            )
        duplicate_of = region.get("duplicate_of")
        if duplicate_of is not None and duplicate_of not in targets[:len(validated_regions)]:
            raise BiomedParseError(
                "BiomedParse returned invalid duplicate-mask metadata."
            )
        if (status == "duplicate") != (duplicate_of is not None):
            raise BiomedParseError(
                "BiomedParse returned inconsistent duplicate-mask metadata."
            )
        if status in {"empty", "unsupported"} and float(area_fraction) != 0:
            raise BiomedParseError(
                "BiomedParse returned an invalid empty region status."
            )
        if status in {"candidate", "duplicate", "rejected"} and float(area_fraction) == 0:
            raise BiomedParseError(
                "BiomedParse returned an invalid nonempty region status."
            )
        detection_p_value = region.get("detection_p_value")
        if detection_p_value is not None and (
            isinstance(detection_p_value, bool)
            or not isinstance(detection_p_value, (int, float))
            or not 0 <= detection_p_value <= 1
        ):
            raise BiomedParseError(
                "BiomedParse returned invalid mask-detection statistics."
            )
        if status in {"empty", "unsupported"} and detection_p_value is not None:
            raise BiomedParseError(
                "BiomedParse returned unexpected mask-detection statistics."
            )
        if status in {"candidate", "duplicate"} and (
            detection_p_value is None
            or detection_p_value < 0.05
        ):
            raise BiomedParseError(
                "BiomedParse returned inconsistent mask-detection statistics."
            )
        if status == "rejected" and (
            detection_p_value is None
            or detection_p_value >= 0.05
        ):
            raise BiomedParseError(
                "BiomedParse returned inconsistent mask-detection statistics."
            )
        validated_regions.append(
            {
                "target": target,
                "mask_area_fraction": float(area_fraction),
                "overlay_png": _decode_png(
                    region.get("overlay_png"),
                    "individual region overlay",
                ),
                "duplicate_of": duplicate_of,
                "status": status,
                "detection_p_value": (
                    float(detection_p_value)
                    if detection_p_value is not None
                    else None
                ),
            }
        )

    return {
        "model": "BiomedParse v1",
        "dataset": dataset,
        "targets": targets,
        "mask_area_fraction": validated_area_fractions,
        "overlay_png": overlay_png,
        "region_overlays": validated_regions,
    }

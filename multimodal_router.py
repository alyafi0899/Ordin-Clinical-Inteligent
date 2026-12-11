import base64
import io
import json
import os
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from multimodal_contract import (
    ContractError,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    SCHEMA_VERSION,
    TASK_MODALITIES,
    validate_request,
    validate_response,
)


class RouterError(RuntimeError):
    pass


class CapabilityRecord:
    def __init__(
        self,
        model,
        checkpoint_revision,
        runtime,
        tasks,
        media_types,
        input_limits,
        license_reference,
        status="mock",
        device="none",
        device_supported=True,
    ):
        self.model = model
        self.checkpoint_revision = checkpoint_revision
        self.runtime = runtime
        self.tasks = tasks
        self.media_types = media_types
        self.input_limits = input_limits
        self.license_reference = license_reference
        self.status = status
        self.device = device
        self.device_supported = device_supported

    def as_dict(self):
        return {
            "model": self.model,
            "checkpoint_revision": self.checkpoint_revision,
            "runtime": self.runtime,
            "tasks": self.tasks,
            "media_types": self.media_types,
            "input_limits": self.input_limits,
            "license_reference": self.license_reference,
            "status": self.status,
            "device": self.device,
            "device_supported": self.device_supported,
        }


MOCK_CAPABILITIES = {
    "medsiglip": CapabilityRecord(
        "medsiglip",
        "not-provisioned",
        "mock-http",
        ["image_text_similarity"],
        ["image/png", "image/jpeg", "image/webp"],
        {"max_request_bytes": MAX_REQUEST_BYTES},
        "not-provisioned",
    ),
    "medsam2": CapabilityRecord(
        "medsam2",
        "not-provisioned",
        "mock-http",
        ["2d_segmentation"],
        ["image/png", "image/jpeg", "image/webp"],
        {"max_request_bytes": MAX_REQUEST_BYTES, "3d_enabled": False},
        "not-provisioned",
    ),
    "path-foundation": CapabilityRecord(
        "path-foundation",
        "not-provisioned",
        "tensorflow-keras",
        ["pathology_embedding"],
        ["image/png", "image/jpeg", "image/webp"],
        {
            "max_request_bytes": MAX_REQUEST_BYTES,
            "patch_width": 224,
            "patch_height": 224,
            "embedding_dimensions": 384,
        },
        "HAI-DEF terms",
    ),
}


class BaseAdapter:
    def infer(self, request):
        raise NotImplementedError


class MockAdapter(BaseAdapter):
    def __init__(self, model, service_url=None):
        self.model = model
        self.service_url = service_url

    def infer(self, request):
        scenario = request.get("parameters", {}).get("scenario", "success")
        if self.service_url:
            return self._http_infer(request, scenario)
        if scenario == "invalid_input":
            raise RouterError("Invalid input: the mock worker rejected the request.")
        if scenario == "unavailable":
            raise RouterError("The mock worker is unavailable. Start its Docker profile.")
        if scenario == "timeout":
            raise RouterError("The mock worker timed out before returning a response.")
        if scenario == "oversized_response":
            raise RouterError("The mock response exceeds 48 MB.")
        if scenario == "oversized_request":
            raise RouterError("The mock request exceeds 20 MB.")
        if scenario == "malformed":
            raise RouterError("The mock worker returned malformed JSON.")
        if scenario == "inference_failure":
            raise RouterError("The mock inference failed; no result was produced.")

        return {
            "schema_version": SCHEMA_VERSION,
            "request_id": request["request_id"],
            "status": "succeeded",
            "model": {
                "id": self.model,
                "checkpoint_revision": "not-provisioned",
                "runtime": "mock-http",
            },
            "task": request["task"],
            "result": {"mock": True, "model": self.model},
            "artifacts": [],
            "warnings": ["MOCK SCAFFOLD ONLY: no model inference is performed."],
            "timing_ms": 1,
        }

    def _http_infer(self, request, scenario):
        _validate_loopback_url(self.service_url)
        body = json.dumps(request).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise RouterError("Request exceeds the 20 MB size limit.")
        http_request = urllib.request.Request(
            f"{self.service_url.rstrip('/')}/v1/infer/{request['task']}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
        )
        try:
            with opener.open(http_request, timeout=DEFAULT_TIMEOUT_SECONDS) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            try:
                message = json.loads(detail).get("error", f"HTTP {error.code}")
            except json.JSONDecodeError:
                message = f"HTTP {error.code}"
            raise RouterError(message) from error
        except TimeoutError as error:
            raise RouterError("The mock worker timed out.") from error
        except urllib.error.URLError as error:
            raise RouterError("The mock worker is unavailable.") from error

        if len(raw) > MAX_RESPONSE_BYTES:
            raise RouterError("The mock response exceeds the 48 MB size limit.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RouterError("The mock worker returned malformed JSON.") from error
        try:
            validate_response(payload)
        except ContractError as error:
            raise RouterError(str(error)) from error
        return payload


class MedSigLIPAdapter(BaseAdapter):
    def __init__(self, service_url):
        self.service_url = service_url

    def infer(self, request):
        _validate_loopback_url(self.service_url)
        body = json.dumps(request).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise RouterError("Request exceeds the 20 MB size limit.")
        http_request = urllib.request.Request(
            f"{self.service_url.rstrip('/')}/v1/infer/image_text_similarity",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(http_request, timeout=DEFAULT_TIMEOUT_SECONDS) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            try:
                message = json.loads(detail).get("error", detail)
            except json.JSONDecodeError:
                message = detail or f"HTTP {error.code}"
            raise RouterError(message) from error
        except TimeoutError as error:
            raise RouterError("The MedSigLIP worker timed out.") from error
        except urllib.error.URLError as error:
            raise RouterError("The MedSigLIP worker is unavailable.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RouterError("The MedSigLIP response exceeds the 48 MB size limit.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RouterError("The MedSigLIP worker returned malformed JSON.") from error
        try:
            validate_response(payload)
        except ContractError as error:
            raise RouterError(str(error)) from error
        return payload


class MedSAM2Adapter(BaseAdapter):
    def __init__(self, service_url):
        self.service_url = service_url

    def infer(self, request):
        _validate_loopback_url(self.service_url)
        body = json.dumps(request).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise RouterError("Request exceeds the 20 MB size limit.")
        http_request = urllib.request.Request(
            f"{self.service_url.rstrip('/')}/v1/infer/2d_segmentation",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(http_request, timeout=DEFAULT_TIMEOUT_SECONDS) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            try:
                message = json.loads(detail).get("error", detail)
            except json.JSONDecodeError:
                message = detail or f"HTTP {error.code}"
            raise RouterError(message) from error
        except TimeoutError as error:
            raise RouterError("The MedSAM2 worker timed out.") from error
        except urllib.error.URLError as error:
            raise RouterError("The MedSAM2 worker is unavailable.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RouterError("The MedSAM2 response exceeds the 48 MB size limit.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RouterError("The MedSAM2 worker returned malformed JSON.") from error
        try:
            validate_response(payload)
        except ContractError as error:
            raise RouterError(str(error)) from error
        return payload


def _validate_loopback_url(service_url):
    try:
        parsed = urlsplit(service_url)
    except ValueError as error:
        raise RouterError("Worker URL is invalid.") from error
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise RouterError("Worker URLs must be plain HTTP loopback URLs.")


class PathFoundationAdapter(BaseAdapter):
    def __init__(self, service_url):
        self.service_url = service_url

    def infer(self, request):
        _validate_loopback_url(self.service_url)
        body = json.dumps(request).encode("utf-8")
        if len(body) > MAX_REQUEST_BYTES:
            raise RouterError("Request exceeds the 20 MB size limit.")
        http_request = urllib.request.Request(
            f"{self.service_url.rstrip('/')}/v1/infer/pathology_embedding",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(http_request, timeout=DEFAULT_TIMEOUT_SECONDS) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            try:
                message = json.loads(detail).get("error", detail)
            except json.JSONDecodeError:
                message = detail or f"HTTP {error.code}"
            raise RouterError(message) from error
        except TimeoutError as error:
            raise RouterError("The Path Foundation worker timed out.") from error
        except urllib.error.URLError as error:
            raise RouterError("The Path Foundation worker is unavailable.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RouterError("The Path Foundation response exceeds the 48 MB size limit.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RouterError("The Path Foundation worker returned malformed JSON.") from error
        try:
            validate_response(payload)
        except ContractError as error:
            raise RouterError(str(error)) from error
        return payload


class ModelRouter:
    def __init__(self, adapters=None):
        if adapters is not None:
            self.adapters = adapters
        else:
            medsiglip_url = os.environ.get("ORDIN_MEDSIGLIP_URL")
            medsam2_url = os.environ.get("ORDIN_MEDSAM2_URL")
            path_foundation_url = os.environ.get("ORDIN_PATH_FOUNDATION_URL")
            self.adapters = {
                model: (
                    MedSigLIPAdapter(medsiglip_url)
                    if model == "medsiglip" and medsiglip_url
                    else MedSAM2Adapter(medsam2_url)
                    if model == "medsam2" and medsam2_url
                    else PathFoundationAdapter(path_foundation_url)
                    if model == "path-foundation" and path_foundation_url
                    else MockAdapter(model)
                )
                for model in MOCK_CAPABILITIES
            }
        self._gpu_lock = threading.Lock()

    def list_capabilities(self):
        return {
            model: record.as_dict()
            for model, record in MOCK_CAPABILITIES.items()
        }

    def route(self, payload):
        try:
            request = validate_request(payload)
        except ContractError as error:
            return self._terminal("rejected", payload, str(error))

        model = request["model"]
        task = request["task"]
        if TASK_MODALITIES.get((model, task)) is None:
            return self._terminal("rejected", payload, "Unsupported modality/task combination.")
        if model not in self.adapters:
            return self._terminal("unavailable", payload, "No worker adapter is registered.")

        try:
            with self._gpu_lock:
                result = self.adapters[model].infer(request)
            validate_response(result)
            if result["status"] != "succeeded":
                return result
            return result
        except RouterError as error:
            return self._terminal("failed", payload, str(error))
        except ContractError as error:
            return self._terminal("failed", payload, str(error))

    def _terminal(self, status, payload, message):
        return {
            "schema_version": SCHEMA_VERSION,
            "request_id": payload.get("request_id") if isinstance(payload, dict) else "invalid",
            "status": status,
            "model": {"id": payload.get("model", "unknown") if isinstance(payload, dict) else "unknown",
                      "checkpoint_revision": "not-provisioned",
                      "runtime": "router"},
            "task": payload.get("task", "unknown") if isinstance(payload, dict) else "unknown",
            "result": {},
            "artifacts": [],
            "warnings": [],
            "error": {"code": status, "message": message},
            "timing_ms": 0,
        }

import base64
import binascii
import colorsys
import io
import json
import logging
import os
import sys
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


HOST = "0.0.0.0"
PORT = int(os.environ.get("ORDIN_BIOMEDPARSE_PORT", "8765"))
MAX_REQUEST_BYTES = 28 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_TARGETS = 32
MAX_TARGET_LENGTH = 160
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_OVERLAY_BYTES = 32 * 1024 * 1024
MAX_REGION_PREVIEW_SIDE = 512
MASK_P_VALUE_THRESHOLD = 0.05


def _send_json(handler, status, payload):
    response = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(response)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(response)


def _configure_cpu_torch(torch):
    if torch.cuda.is_available():
        raise RuntimeError("Hide CUDA devices before starting the BiomedParse worker.")

    def move_to_cpu(tensor, *args, **kwargs):
        return tensor.to(device="cpu")

    # BiomedParse v1 uses CUDA-only tensor helpers in its CPU inference path.
    torch.Tensor.cuda = move_to_cpu
    torch.cuda.current_device = lambda: torch.device("cpu")


def _configure_huggingface_downloads(file_download):
    original_http_get = file_download.http_get

    def http_get_with_resilient_timeout(*args, **kwargs):
        kwargs["timeout"] = max(kwargs.get("timeout") or 0, 300.0)
        kwargs["max_retries"] = max(kwargs.get("max_retries") or 0, 5)
        return original_http_get(*args, **kwargs)

    file_download.http_get = http_get_with_resilient_timeout


def _open_medical_image(image_data):
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)

    try:
        with Image.open(io.BytesIO(image_data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Use a PNG, JPEG, or WebP medical image.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image dimensions exceed the supported limit.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("The image dimensions exceed the supported limit.") from error
    except OSError as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def _validate_targets(value):
    if not isinstance(value, list) or not value:
        raise ValueError("Provide at least one region prompt.")
    if len(value) > MAX_TARGETS:
        raise ValueError(f"Provide no more than {MAX_TARGETS} region prompts per image.")

    targets = []
    seen = set()
    for target in value:
        if not isinstance(target, str):
            raise ValueError("Every region prompt must be text.")
        target = target.strip()
        if not target or len(target) > MAX_TARGET_LENGTH:
            raise ValueError(
                f"Each region prompt must contain 1 to {MAX_TARGET_LENGTH} characters."
            )
        normalized = target.casefold()
        if normalized in seen:
            raise ValueError("Remove duplicate region prompts.")
        seen.add(normalized)
        targets.append(target)
    return targets


def _load_model():
    repo_path = os.environ.get("BIOMEDPARSE_HOME")
    if not repo_path:
        raise RuntimeError("Set BIOMEDPARSE_HOME to the BiomedParse v1 checkout.")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo = Path(repo_path).expanduser().resolve()
    if not (repo / "configs" / "biomedparse_inference.yaml").is_file():
        raise FileNotFoundError(
            f"BiomedParse inference config was not found under {repo}."
        )

    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import torch
    from huggingface_hub import file_download

    _configure_cpu_torch(torch)
    _configure_huggingface_downloads(file_download)

    from modeling import build_model
    from modeling.BaseModel import BaseModel
    from utilities.arguments import load_opt_from_config_files
    from utilities.constants import BIOMED_CLASSES, BIOMED_OBJECTS
    from utilities.distributed import init_distributed
    from inference_utils.output_processing import get_target_dist

    torch.set_num_threads(max(1, int(os.environ.get("BIOMEDPARSE_CPU_THREADS", "4"))))
    opt = load_opt_from_config_files(
        ["configs/biomedparse_inference.yaml"]
    )
    opt["CUDA"] = False
    opt = init_distributed(opt)
    checkpoint = os.environ.get(
        "BIOMEDPARSE_CHECKPOINT",
        "hf_hub:microsoft/BiomedParse",
    )
    model = BaseModel(opt, build_model(opt)).from_pretrained(checkpoint).eval()
    model.to(opt["device"])

    with torch.no_grad():
        model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
            BIOMED_CLASSES + ["background"],
            is_eval=True,
        )
    target_distributions = get_target_dist()
    supported_datasets = {
        dataset: [
            target
            for target in targets
            if target in target_distributions.get(dataset, {})
        ]
        for dataset, targets in BIOMED_OBJECTS.items()
        if isinstance(dataset, str) and isinstance(targets, list)
    }
    supported_datasets = {
        dataset: targets
        for dataset, targets in supported_datasets.items()
        if targets
    }
    if not supported_datasets:
        raise RuntimeError(
            "BiomedParse did not provide any supported 2D datasets and "
            "detection statistics."
        )
    return model, torch, opt["device"], supported_datasets, target_distributions


def _startup_error_message(error):
    detail = str(error).casefold()
    if any(
        marker in detail
        for marker in ("401", "403", "unauthorized", "gatedrepoerror")
    ):
        return (
            "Hugging Face access to microsoft/BiomedParse is required. Confirm "
            "the account has approved gated-model access, log in with the "
            "Hugging Face CLI in the local Docker cache, and recreate the worker."
        )
    return "BiomedParse could not load. Check the worker logs for details."


def _predict_masks(model, torch, device, image, targets):
    import numpy as np
    import torch.nn.functional as functional
    from PIL import Image
    from torchvision import transforms

    from modeling.language.loss import vl_similarity

    width, height = image.size
    resized = transforms.Resize(
        (1024, 1024),
        interpolation=Image.Resampling.BICUBIC,
    )(image)
    resized_array = np.asarray(resized)
    image_tensor = (
        torch.from_numpy(resized_array.copy())
        .permute(2, 0, 1)
        .to(device)
    )
    data = {
        "image": image_tensor,
        "text": list(targets),
        "height": height,
        "width": width,
    }

    model.model.task_switch["spatial"] = False
    model.model.task_switch["visual"] = False
    model.model.task_switch["grounding"] = True
    model.model.task_switch["audio"] = False

    with torch.inference_mode():
        results, _, extra = model.model.evaluate_demo([data])
        predicted_masks = results["pred_masks"][0]
        visual_embeddings = results["pred_captions"][0]
        text_embeddings = extra["grounding_class"]
        text_embeddings = text_embeddings / (
            text_embeddings.norm(dim=-1, keepdim=True) + 1e-7
        )
        visual_embeddings = visual_embeddings / (
            visual_embeddings.norm(dim=-1, keepdim=True) + 1e-7
        )
        temperature = model.model.sem_seg_head.predictor.lang_encoder.logit_scale
        similarities = vl_similarity(
            visual_embeddings,
            text_embeddings,
            temperature=temperature,
        )
        matched_ids = similarities.max(0)[1]
        selected_masks = predicted_masks[matched_ids, :, :]
        probabilities = functional.interpolate(
            selected_masks[None,],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0, :, :height, :width].sigmoid()

    return probabilities.cpu().numpy()


def _normalize_target(target):
    return " ".join(
        target.casefold().replace("_", " ").replace("-", " ").split()
    )


def _get_detection_p_value(mask, image, dataset, target, target_distributions):
    import numpy as np
    from scipy import stats

    from inference_utils.output_processing import mask_stats

    mask_statistics = mask_stats(mask * 255, image)
    p_values = [
        stats.ks_1samp(
            [mask_statistics[index]],
            stats.beta(parameters[0], parameters[1]).cdf,
        ).pvalue
        for index, parameters in enumerate(
            target_distributions[dataset][target]
        )
    ]
    detection_p_value = float(np.prod(p_values) ** 0.25)
    if not np.isfinite(detection_p_value):
        raise RuntimeError(
            "BiomedParse returned invalid mask-detection statistics."
        )
    return detection_p_value


def _make_overlay(
    image,
    masks,
    targets,
    unsupported_targets=(),
    rejected_targets=(),
    detection_p_values=None,
):
    import numpy as np
    from PIL import Image, ImageDraw

    overlay = image.convert("RGBA")
    colors = [
        tuple(
            round(channel * 255)
            for channel in colorsys.hsv_to_rgb(index / max(len(targets), 1), 0.72, 1)
        )
        for index in range(len(targets))
    ]
    area_fractions = {}
    region_overlays = []
    seen_masks = []
    unsupported_targets = set(unsupported_targets)
    rejected_targets = set(rejected_targets)
    detection_p_values = detection_p_values or {}

    for target, probabilities, color in zip(targets, masks, colors):
        binary_mask = probabilities >= 0.5
        area_fraction = float(binary_mask.mean())
        area_fractions[target] = area_fraction
        duplicate_of = None
        if target in unsupported_targets:
            status = "unsupported"
        elif target in rejected_targets:
            status = "rejected"
        else:
            duplicate_of = next(
                (
                    previous_target
                    for previous_target, previous_mask in seen_masks
                    if np.array_equal(binary_mask, previous_mask)
                ),
                None,
            )
            if duplicate_of is not None:
                status = "duplicate"
            elif area_fraction == 0:
                status = "empty"
            else:
                status = "candidate"
                seen_masks.append((target, binary_mask.copy()))

        if status == "candidate":
            alpha = Image.fromarray(
                np.asarray(binary_mask, dtype=np.uint8) * 100,
            )
            color_layer = Image.new("RGBA", image.size, color + (0,))
            color_layer.putalpha(alpha)
            overlay = Image.alpha_composite(overlay, color_layer)

        preview = image.copy()
        preview.thumbnail(
            (MAX_REGION_PREVIEW_SIDE, MAX_REGION_PREVIEW_SIDE),
            Image.Resampling.LANCZOS,
        )
        if status == "candidate":
            preview_mask = Image.fromarray(
                np.asarray(binary_mask, dtype=np.uint8) * 255,
            ).resize(preview.size, Image.Resampling.NEAREST)
            preview_layer = Image.new("RGBA", preview.size, color + (0,))
            preview_layer.putalpha(
                preview_mask.point(lambda value: round(value * 0.4))
            )
            preview = Image.alpha_composite(preview.convert("RGBA"), preview_layer)
        preview_buffer = io.BytesIO()
        preview.convert("RGB").save(preview_buffer, format="PNG")
        region_overlays.append(
            {
                "target": target,
                "mask_area_fraction": area_fraction,
                "overlay_png": preview_buffer.getvalue(),
                "duplicate_of": duplicate_of,
                "status": status,
                "detection_p_value": detection_p_values.get(target),
            }
        )

    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, 0, 300, 28), fill=(0, 0, 0, 180))
    draw.text((8, 7), "Unverified candidate masks", fill=(255, 255, 255, 255))

    buffer = io.BytesIO()
    overlay.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue(), area_fractions, region_overlays


def _segment_image_regions(
    model,
    torch,
    device,
    image_data,
    targets,
    dataset,
    supported_datasets,
    target_distributions,
):
    import numpy as np

    image = _open_medical_image(image_data)
    supported_targets = supported_datasets.get(dataset)
    if not supported_targets:
        raise ValueError("Choose a supported BiomedParse v1 dataset.")
    supported_by_normalized = {
        _normalize_target(target): target for target in supported_targets
    }
    matched_targets = [
        (target, supported_by_normalized.get(_normalize_target(target)))
        for target in targets
    ]
    model_targets = [
        model_target
        for _, model_target in matched_targets
        if model_target is not None
    ]
    unsupported_targets = {
        target
        for target, model_target in matched_targets
        if model_target is None
    }

    if model_targets:
        predicted_masks = _predict_masks(
            model,
            torch,
            device,
            image,
            model_targets,
        )
        if predicted_masks.shape[0] != len(model_targets):
            raise RuntimeError("BiomedParse returned an unexpected number of masks.")
        masks_by_target = dict(zip(model_targets, predicted_masks))
    else:
        masks_by_target = {}

    masks = np.stack(
        [
            masks_by_target.get(
                model_target,
                np.zeros((image.height, image.width), dtype=np.float32),
            )
            for _, model_target in matched_targets
        ]
    )
    image_array = np.asarray(image)
    rejected_targets = set()
    detection_p_values = {}
    for (target, model_target), mask in zip(matched_targets, masks):
        if model_target is None or not np.any(mask >= 0.5):
            continue
        detection_p_value = _get_detection_p_value(
            mask,
            image_array,
            dataset,
            model_target,
            target_distributions,
        )
        detection_p_values[target] = detection_p_value
        if detection_p_value < MASK_P_VALUE_THRESHOLD:
            rejected_targets.add(target)

    overlay_png, area_fractions, region_overlays = _make_overlay(
        image,
        masks,
        targets,
        unsupported_targets=unsupported_targets,
        rejected_targets=rejected_targets,
        detection_p_values=detection_p_values,
    )
    total_overlay_bytes = len(overlay_png) + sum(
        len(region["overlay_png"]) for region in region_overlays
    )
    if total_overlay_bytes > MAX_OVERLAY_BYTES:
        raise ValueError(
            "The generated segmentation details exceed the response size limit."
        )

    return {
        "targets": list(targets),
        "dataset": dataset,
        "mask_area_fraction": area_fractions,
        "overlay_png": base64.b64encode(overlay_png).decode("ascii"),
        "region_overlays": [
            {
                "target": region["target"],
                "mask_area_fraction": region["mask_area_fraction"],
                "overlay_png": base64.b64encode(
                    region["overlay_png"]
                ).decode("ascii"),
                "duplicate_of": region["duplicate_of"],
                "status": region["status"],
                "detection_p_value": region["detection_p_value"],
            }
            for region in region_overlays
        ],
    }


class BiomedParseHandler(BaseHTTPRequestHandler):
    model = None
    torch = None
    device = None
    supported_datasets = {}
    target_distributions = {}
    startup_error = None

    def log_message(self, format_string, *args):
        logging.info("BiomedParse request: %s", format_string % args)

    def do_GET(self):
        if self.path == "/v1/capabilities":
            if self.model is None:
                _send_json(
                    self,
                    503,
                    {
                        "version": "BiomedParse v1",
                        "status": "unavailable",
                        "datasets": {},
                        "error": self.startup_error
                        or "BiomedParse is unavailable; check worker logs.",
                    },
                )
                return
            _send_json(
                self,
                200,
                {
                    "version": "BiomedParse v1",
                    "datasets": self.supported_datasets,
                },
            )
            return
        if self.path != "/health":
            _send_json(self, 404, {"error": "Not found."})
            return
        ready = self.model is not None
        _send_json(
            self,
            200 if ready else 503,
            {
                "status": "ready" if ready else "unavailable",
                "device": "cpu",
                "version": "BiomedParse v1",
                "dataset_count": len(self.supported_datasets),
                "error": None
                if ready
                else self.startup_error
                or "BiomedParse is unavailable; check worker logs.",
            },
        )

    def do_POST(self):
        if self.path != "/v1/segment-regions":
            _send_json(self, 404, {"error": "Not found."})
            return
        if self.model is None:
            _send_json(
                self,
                503,
                {
                    "error": self.startup_error
                    or "BiomedParse is unavailable; check worker logs.",
                },
            )
            return

        content_length = self.headers.get("Content-Length")
        try:
            request_length = int(content_length or "")
        except ValueError:
            _send_json(self, 400, {"error": "A valid Content-Length is required."})
            return

        if request_length <= 0 or request_length > MAX_REQUEST_BYTES:
            _send_json(self, 413, {"error": "Request size is outside the allowed limit."})
            return

        try:
            payload = json.loads(self.rfile.read(request_length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("The request body must be a JSON object.")
            targets = _validate_targets(payload.get("targets"))
            dataset = payload.get("dataset")
            if not isinstance(dataset, str) or dataset not in self.supported_datasets:
                raise ValueError("Choose a supported BiomedParse v1 dataset.")
            image_value = payload.get("image_base64")
            if not isinstance(image_value, str):
                raise ValueError("An encoded image is required.")
            image_data = base64.b64decode(image_value, validate=True)
            if not image_data or len(image_data) > 20 * 1024 * 1024:
                raise ValueError("Image size is outside the allowed limit.")
        except (UnicodeDecodeError, json.JSONDecodeError, binascii.Error, ValueError) as error:
            _send_json(self, 400, {"error": str(error)})
            return

        try:
            result = _segment_image_regions(
                self.model,
                self.torch,
                self.device,
                image_data,
                targets,
                dataset,
                self.supported_datasets,
                self.target_distributions,
            )
        except ValueError as error:
            _send_json(self, 422, {"error": str(error)})
            return
        except Exception:
            logging.exception("BiomedParse inference failed")
            _send_json(
                self,
                500,
                {"error": "BiomedParse inference failed; check the worker log."},
            )
            return

        _send_json(self, 200, result)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        model, torch, device, supported_datasets, target_distributions = _load_model()
        BiomedParseHandler.startup_error = None
    except Exception as error:
        logging.exception("BiomedParse model startup failed")
        model, torch, device, supported_datasets, target_distributions = (
            None,
            None,
            None,
            {},
            {},
        )
        BiomedParseHandler.startup_error = _startup_error_message(error)

    BiomedParseHandler.model = model
    BiomedParseHandler.torch = torch
    BiomedParseHandler.device = device
    BiomedParseHandler.supported_datasets = supported_datasets
    BiomedParseHandler.target_distributions = target_distributions

    server = HTTPServer((HOST, PORT), BiomedParseHandler)
    logging.info("BiomedParse CPU worker listening on http://%s:%s", HOST, PORT)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()



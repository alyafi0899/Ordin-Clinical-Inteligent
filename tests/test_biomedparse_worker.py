import io
import json
import threading
import unittest
from http.server import HTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

import biomedparse_client
import biomedparse_worker


def png_image_bytes():
    image = Image.new("RGB", (20, 20), color=(0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class BiomedParseWorkerTests(unittest.TestCase):
    def test_classifies_gated_model_access_error_without_leaking_details(self):
        message = biomedparse_worker._startup_error_message(
            "401 Unauthorized for https://huggingface.co/microsoft/BiomedParse"
        )

        self.assertIn("approved gated-model access", message)
        self.assertIn("Hugging Face CLI", message)
        self.assertNotIn("https://huggingface.co", message)

    def test_unavailable_worker_serves_clear_auth_error(self):
        handler = biomedparse_worker.BiomedParseHandler
        previous_state = (
            handler.model,
            handler.torch,
            handler.device,
            handler.supported_datasets,
            handler.target_distributions,
            handler.startup_error,
        )
        handler.model = None
        handler.torch = None
        handler.device = None
        handler.supported_datasets = {}
        handler.target_distributions = {}
        handler.startup_error = biomedparse_worker._startup_error_message(
            RuntimeError("401 Unauthorized")
        )
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        service_url = f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaisesRegex(
                biomedparse_client.BiomedParseError,
                "Hugging Face CLI",
            ):
                biomedparse_client.get_capabilities(service_url, timeout=1)

            with self.assertRaises(HTTPError) as error:
                urlopen(f"{service_url}/health", timeout=1)
            self.assertEqual(error.exception.code, 503)
            response = json.loads(error.exception.read().decode("utf-8"))
            self.assertEqual(response["status"], "unavailable")
            self.assertIn("Hugging Face CLI", response["error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            (
                handler.model,
                handler.torch,
                handler.device,
                handler.supported_datasets,
                handler.target_distributions,
                handler.startup_error,
            ) = previous_state

    def test_cpu_torch_shim_routes_cuda_helpers_to_cpu(self):
        class FakeTensor:
            def to(self, device):
                self.device = device
                return self

        fake_torch = SimpleNamespace(
            Tensor=FakeTensor,
            cuda=SimpleNamespace(
                is_available=lambda: False,
                current_device=lambda: 0,
            ),
            device=lambda name: name,
        )

        biomedparse_worker._configure_cpu_torch(fake_torch)
        tensor = FakeTensor()

        self.assertIs(tensor.cuda(), tensor)
        self.assertEqual(tensor.device, "cpu")
        self.assertEqual(fake_torch.cuda.current_device(), "cpu")

    def test_cpu_torch_shim_refuses_visible_cuda_devices(self):
        fake_torch = SimpleNamespace(
            Tensor=object,
            cuda=SimpleNamespace(is_available=lambda: True),
        )

        with self.assertRaisesRegex(RuntimeError, "Hide CUDA devices"):
            biomedparse_worker._configure_cpu_torch(fake_torch)

    def test_huggingface_downloads_use_resilient_timeout_and_retries(self):
        download = Mock(return_value="downloaded")
        file_download = SimpleNamespace(http_get=download)

        biomedparse_worker._configure_huggingface_downloads(file_download)

        self.assertEqual(
            file_download.http_get("url", object(), timeout=10, max_retries=0),
            "downloaded",
        )
        self.assertEqual(download.call_args.kwargs["timeout"], 300)
        self.assertEqual(download.call_args.kwargs["max_retries"], 5)

    def test_accepts_supported_image_and_rejects_unreadable_data(self):
        image = biomedparse_worker._open_medical_image(png_image_bytes())
        self.assertEqual(image.size, (20, 20))

        with self.assertRaisesRegex(ValueError, "readable image"):
            biomedparse_worker._open_medical_image(b"not an image")

    def test_applies_jpeg_exif_orientation(self):
        image = Image.new("RGB", (20, 10), color=(0, 0, 0))
        exif = Image.Exif()
        exif[274] = 6
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", exif=exif)

        normalized = biomedparse_worker._open_medical_image(buffer.getvalue())

        self.assertEqual(normalized.size, (10, 20))

    def test_builds_overlay_and_reports_area_not_confidence(self):
        image = Image.new("RGB", (20, 20), color=(0, 0, 0))
        left_mask = np.zeros((20, 20), dtype=np.float32)
        right_mask = np.zeros((20, 20), dtype=np.float32)
        left_mask[2:12, 1:11] = 1
        right_mask[2:12, 11:19] = 1

        overlay, area_fractions, regions = biomedparse_worker._make_overlay(
            image,
            [left_mask, right_mask],
            ["left lung", "right lung"],
        )

        self.assertTrue(overlay.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(area_fractions, {"left lung": 0.25, "right lung": 0.2})
        self.assertEqual(
            [region["target"] for region in regions],
            ["left lung", "right lung"],
        )
        self.assertEqual(
            [region["status"] for region in regions],
            ["candidate", "candidate"],
        )
        self.assertTrue(
            all(
                region["overlay_png"].startswith(b"\x89PNG\r\n\x1a\n")
                for region in regions
            )
        )

    def test_marks_identical_masks_as_duplicates(self):
        image = Image.new("RGB", (20, 20), color=(0, 0, 0))
        mask = np.zeros((20, 20), dtype=np.float32)
        mask[2:12, 1:11] = 1

        overlay_with_duplicate, _, regions = biomedparse_worker._make_overlay(
            image,
            [mask, mask.copy()],
            ["right first rib", "left first rib"],
        )
        overlay_without_duplicate, _, _ = biomedparse_worker._make_overlay(
            image,
            [mask],
            ["right first rib"],
        )

        self.assertIsNone(regions[0]["duplicate_of"])
        self.assertEqual(regions[1]["duplicate_of"], "right first rib")
        self.assertEqual(
            [region["status"] for region in regions],
            ["candidate", "duplicate"],
        )
        self.assertEqual(overlay_with_duplicate, overlay_without_duplicate)

    def test_empty_masks_are_not_drawn_on_combined_overlay(self):
        image = Image.new("RGB", (20, 20), color=(0, 0, 0))
        empty_mask = np.zeros((20, 20), dtype=np.float32)

        overlay_with_empty, area_fractions, regions = (
            biomedparse_worker._make_overlay(
                image,
                [empty_mask],
                ["left lung"],
            )
        )
        overlay_without_masks, _, _ = biomedparse_worker._make_overlay(
            image,
            [],
            [],
        )

        self.assertEqual(area_fractions, {"left lung": 0.0})
        self.assertEqual(regions[0]["mask_area_fraction"], 0.0)
        self.assertEqual(regions[0]["status"], "empty")
        self.assertEqual(overlay_with_empty, overlay_without_masks)

    def test_accepts_user_defined_region_prompts(self):
        targets = [
            f"{side} {rib} rib"
            for side in ("right", "left")
            for rib in range(1, 13)
        ]
        normalized = biomedparse_worker._validate_targets(targets)
        self.assertEqual(normalized, targets)

    def test_rejects_empty_or_duplicate_region_prompts(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            biomedparse_worker._validate_targets([])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            biomedparse_worker._validate_targets(["left lung", " Left Lung "])

    @patch("biomedparse_worker._predict_masks")
    def test_does_not_run_unsupported_rib_prompts(self, predict):
        targets = ["right first rib", "left twelfth rib"]
        result = biomedparse_worker._segment_image_regions(
            model=None,
            torch=None,
            device=None,
            image_data=png_image_bytes(),
            targets=targets,
            dataset="X-Ray-Chest",
            supported_datasets={
                "X-Ray-Chest": ["left lung", "right lung"],
            },
            target_distributions={"X-Ray-Chest": {}},
        )

        self.assertEqual(result["targets"], targets)
        self.assertEqual(
            result["mask_area_fraction"],
            {"right first rib": 0.0, "left twelfth rib": 0.0},
        )
        self.assertEqual(len(result["region_overlays"]), 2)
        self.assertEqual(
            [region["status"] for region in result["region_overlays"]],
            ["unsupported", "unsupported"],
        )
        self.assertTrue(
            all(
                region["duplicate_of"] is None
                for region in result["region_overlays"]
            )
        )
        predict.assert_not_called()

    @patch(
        "biomedparse_worker._get_detection_p_value",
        return_value=0.8,
    )
    @patch(
        "biomedparse_worker._predict_masks",
        return_value=np.stack(
            [
                np.pad(np.ones((10, 10)), ((2, 8), (1, 9))),
            ],
        ),
    )
    def test_runs_only_supported_targets_and_keeps_prompt_order(
        self,
        predict,
        _p_value,
    ):
        targets = ["right first rib", "left lung"]
        result = biomedparse_worker._segment_image_regions(
            model=None,
            torch=None,
            device=None,
            image_data=png_image_bytes(),
            targets=targets,
            dataset="X-Ray-Chest",
            supported_datasets={
                "X-Ray-Chest": ["left lung", "right lung"],
            },
            target_distributions={"X-Ray-Chest": {"left lung": []}},
        )

        self.assertEqual(predict.call_args.args[-1], ["left lung"])
        self.assertEqual(result["targets"], targets)
        self.assertEqual(
            set(result["mask_area_fraction"]),
            set(targets),
        )
        self.assertEqual(
            [region["status"] for region in result["region_overlays"]],
            ["unsupported", "candidate"],
        )
        self.assertEqual(result["dataset"], "X-Ray-Chest")
        self.assertTrue(result["overlay_png"])

    @patch(
        "biomedparse_worker._get_detection_p_value",
        return_value=0.01,
    )
    @patch(
        "biomedparse_worker._predict_masks",
        return_value=np.ones((1, 20, 20), dtype=np.float32),
    )
    def test_hides_masks_rejected_by_official_detection_statistic(
        self,
        _predict,
        _p_value,
    ):
        result = biomedparse_worker._segment_image_regions(
            model=None,
            torch=None,
            device=None,
            image_data=png_image_bytes(),
            targets=["left lung"],
            dataset="X-Ray-Chest",
            supported_datasets={
                "X-Ray-Chest": ["left lung", "right lung"],
            },
            target_distributions={"X-Ray-Chest": {"left lung": []}},
        )

        region = result["region_overlays"][0]
        self.assertEqual(region["status"], "rejected")
        self.assertEqual(region["detection_p_value"], 0.01)

    @patch(
        "biomedparse_worker._predict_masks",
        return_value=np.zeros((1, 20, 20), dtype=np.float32),
    )
    def test_marks_supported_prompts_with_no_pixels_as_empty(self, _predict):
        result = biomedparse_worker._segment_image_regions(
            model=None,
            torch=None,
            device=None,
            image_data=png_image_bytes(),
            targets=["left lung"],
            dataset="X-Ray-Chest",
            supported_datasets={
                "X-Ray-Chest": ["left lung", "right lung"],
            },
            target_distributions={"X-Ray-Chest": {"left lung": []}},
        )

        self.assertEqual(result["region_overlays"][0]["status"], "empty")


if __name__ == "__main__":
    unittest.main()

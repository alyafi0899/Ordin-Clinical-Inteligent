import base64
import io
import json
import unittest
from unittest.mock import patch

import biomedparse_client


PNG_DATA = b"\x89PNG\r\n\x1a\nexample"


class BiomedParseClientTests(unittest.TestCase):
    def make_response(self):
        targets = ["left lung", "right lung"]
        area_fractions = {
            "left lung": 0.24,
            "right lung": 0.23,
        }
        return {
            "dataset": "X-Ray-Chest",
            "targets": targets,
            "mask_area_fraction": area_fractions,
            "overlay_png": base64.b64encode(PNG_DATA).decode("ascii"),
            "region_overlays": [
                {
                    "target": target,
                    "mask_area_fraction": area_fractions[target],
                    "overlay_png": base64.b64encode(PNG_DATA).decode("ascii"),
                    "duplicate_of": None,
                    "status": "candidate",
                    "detection_p_value": 0.8,
                }
                for target in targets
            ],
        }

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_reads_supported_v1_datasets(self, open_request):
        response = {
            "version": "BiomedParse v1",
            "datasets": {
                "CT-Abdomen": ["liver", "right kidney"],
                "X-Ray-Chest": ["left lung", "right lung"],
            },
        }
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        datasets = biomedparse_client.get_capabilities()

        self.assertEqual(datasets, response["datasets"])
        self.assertEqual(
            open_request.call_args.args[0].full_url,
            "http://127.0.0.1:8765/v1/capabilities",
        )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_surfaces_worker_gated_access_error(self, open_request):
        import urllib.error

        payload = {
            "error": (
                "Hugging Face access to microsoft/BiomedParse is required. "
                "Run Hugging Face CLI login in the local Docker cache."
            )
        }
        open_request.side_effect = urllib.error.HTTPError(
            "http://127.0.0.1:8765/v1/capabilities",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(json.dumps(payload).encode("utf-8")),
        )

        with self.assertRaisesRegex(
            biomedparse_client.BiomedParseError,
            "Hugging Face CLI login",
        ):
            biomedparse_client.get_capabilities()

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_posts_image_and_returns_validated_overlay(self, open_request):
        open_request.return_value = io.BytesIO(
            json.dumps(self.make_response()).encode("utf-8")
        )

        result = biomedparse_client.segment_image_regions(
            b"test image",
            "X-Ray-Chest",
            ["left lung", "right lung"],
            service_url="http://127.0.0.1:8765/",
        )

        request = open_request.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8765/v1/segment-regions")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["dataset"], "X-Ray-Chest")
        self.assertEqual(
            base64.b64decode(payload["image_base64"]),
            b"test image",
        )
        self.assertEqual(payload["targets"], ["left lung", "right lung"])
        self.assertEqual(result["overlay_png"], PNG_DATA)
        self.assertEqual(result["mask_area_fraction"]["left lung"], 0.24)
        self.assertEqual(
            [region["target"] for region in result["region_overlays"]],
            ["left lung", "right lung"],
        )
        self.assertEqual(
            result["region_overlays"][0]["detection_p_value"],
            0.8,
        )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_accepts_user_defined_region_prompts(self, open_request):
        targets = [
            f"{side} {rib} rib"
            for side in ("right", "left")
            for rib in range(1, 13)
        ]
        response = {
            "dataset": "X-Ray-Chest",
            "targets": targets,
            "mask_area_fraction": {target: 0.0 for target in targets},
            "overlay_png": base64.b64encode(PNG_DATA).decode("ascii"),
            "region_overlays": [
                {
                    "target": target,
                    "mask_area_fraction": 0.0,
                    "overlay_png": base64.b64encode(PNG_DATA).decode("ascii"),
                    "duplicate_of": None,
                    "status": "unsupported",
                    "detection_p_value": None,
                }
                for target in targets
            ],
        }
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        result = biomedparse_client.segment_image_regions(
            b"test image",
            "X-Ray-Chest",
            targets,
        )

        self.assertEqual(result["targets"], response["targets"])
        self.assertEqual(
            result["mask_area_fraction"],
            response["mask_area_fraction"],
        )
        self.assertTrue(
            all(
                region["status"] == "unsupported"
                for region in result["region_overlays"]
            )
        )

    def test_rejects_empty_and_oversized_images(self):
        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "readable"):
            biomedparse_client.segment_image_regions(
                b"", "X-Ray-Chest", ["left lung"]
            )

        with patch("biomedparse_client.MAX_IMAGE_BYTES", 1):
            with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "20 MB"):
                biomedparse_client.segment_image_regions(
                    b"too large", "X-Ray-Chest", ["left lung"]
                )

    def test_rejects_invalid_region_prompts(self):
        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "at least one"):
            biomedparse_client.segment_image_regions(
                b"image", "X-Ray-Chest", []
            )

        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "duplicate"):
            biomedparse_client.segment_image_regions(
                b"image",
                "X-Ray-Chest",
                ["left lung", " Left Lung "],
            )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_rejects_unexpected_targets_and_invalid_png(self, open_request):
        response = self.make_response()
        response["targets"] = ["pneumothorax"]
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "unexpected"):
            biomedparse_client.segment_image_regions(
                b"test image", "X-Ray-Chest", ["left lung", "right lung"]
            )

        response = self.make_response()
        response["overlay_png"] = base64.b64encode(b"not a png").decode("ascii")
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "non-PNG"):
            biomedparse_client.segment_image_regions(
                b"test image", "X-Ray-Chest", ["left lung", "right lung"]
            )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_rejects_inconsistent_region_status(self, open_request):
        response = self.make_response()
        response["region_overlays"][0]["status"] = "unsupported"
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "empty region"):
            biomedparse_client.segment_image_regions(
                b"test image",
                "X-Ray-Chest",
                ["left lung", "right lung"],
            )

        response = self.make_response()
        response["region_overlays"][0]["status"] = []
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "region status"):
            biomedparse_client.segment_image_regions(
                b"test image",
                "X-Ray-Chest",
                ["left lung", "right lung"],
            )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_accepts_mask_rejected_by_detection_statistics(self, open_request):
        response = self.make_response()
        response["region_overlays"][0]["status"] = "rejected"
        response["region_overlays"][0]["detection_p_value"] = 0.01
        open_request.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))

        result = biomedparse_client.segment_image_regions(
            b"test image",
            "X-Ray-Chest",
            ["left lung", "right lung"],
        )

        self.assertEqual(result["region_overlays"][0]["status"], "rejected")

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_reports_local_service_unavailable(self, open_request):
        import urllib.error

        open_request.side_effect = urllib.error.URLError("connection refused")

        with self.assertRaisesRegex(
            biomedparse_client.BiomedParseError,
            "did not return a response",
        ):
            biomedparse_client.segment_image_regions(
                b"test image", "X-Ray-Chest", ["left lung"]
            )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_reports_capability_connection_reset_as_unavailable(self, open_request):
        open_request.side_effect = ConnectionResetError("connection reset")

        with self.assertRaisesRegex(
            biomedparse_client.BiomedParseError,
            "did not return a response",
        ):
            biomedparse_client.get_capabilities(timeout=1)

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_reports_inference_connection_reset_as_unavailable(self, open_request):
        open_request.side_effect = ConnectionResetError("connection reset")

        with self.assertRaisesRegex(
            biomedparse_client.BiomedParseError,
            "did not return a response",
        ):
            biomedparse_client.segment_image_regions(
                b"test image", "X-Ray-Chest", ["left lung"]
            )

    @patch("biomedparse_client._LOCAL_OPENER.open")
    def test_refuses_remote_service_urls_before_sending_image(self, open_request):
        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "loopback"):
            biomedparse_client.segment_image_regions(
                b"test image",
                "X-Ray-Chest",
                ["left lung", "right lung"],
                service_url="http://example.com:8765",
            )
        with self.assertRaisesRegex(biomedparse_client.BiomedParseError, "loopback"):
            biomedparse_client.segment_image_regions(
                b"test image",
                "X-Ray-Chest",
                ["left lung", "right lung"],
                service_url="http://localhost:8765",
            )
        open_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()

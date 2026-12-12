import json
import tempfile
import unittest
import io
import base64
import importlib.util
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import medsam2_client
import path_foundation_client

from multimodal_artifacts import ArtifactError, ArtifactStore
from multimodal_contract import (
    SCHEMA_VERSION,
    TERMINAL_STATUSES,
    validate_request,
    validate_response,
)
from multimodal_router import MockAdapter, ModelRouter, RouterError
import medsiglip_client


def valid_request(model="medsiglip", task="image_text_similarity", scenario="success"):
    media_types = {
        "medsiglip": "image/png",
        "medsam2": "image/png",
        "path-foundation": "image/png",
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": "request-0001",
        "model": model,
        "task": task,
        "input": {
            "media_type": media_types[model],
            "data_base64": "aW1hZ2U=",
        },
        "parameters": {"scenario": scenario},
    }


class ContractTests(unittest.TestCase):
    def test_request_and_response_schemas_load(self):
        root = Path(__file__).resolve().parents[1]
        request_schema = json.loads(
            (root / "schemas" / "multimodal-request-v1.schema.json").read_text()
        )
        response_schema = json.loads(
            (root / "schemas" / "multimodal-response-v1.schema.json").read_text()
        )
        task_schema = json.loads(
            (root / "schemas" / "multimodal-task-results-v1.schema.json").read_text()
        )
        self.assertEqual(request_schema["properties"]["schema_version"]["const"], "1.0")
        self.assertEqual(
            set(response_schema["properties"]["status"]["enum"]),
            TERMINAL_STATUSES,
        )
        self.assertEqual(len(task_schema["oneOf"]), 3)

    def test_valid_request_and_response(self):
        request = valid_request()
        self.assertEqual(validate_request(request), request)
        response = ModelRouter().route(request)
        self.assertEqual(response["status"], "succeeded")
        self.assertEqual(validate_response(response), response)

    def test_rejects_wrong_schema_and_task_modality(self):
        request = valid_request()
        request["schema_version"] = "2.0"
        with self.assertRaisesRegex(ValueError, "schema_version"):
            validate_request(request)

        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_request(valid_request(model="path-foundation", task="image_text_similarity"))

        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_request(valid_request(model="medsiglip", task="pathology_embedding"))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.router = ModelRouter()

    def test_explicit_routes_for_each_supported_task(self):
        cases = [
            valid_request("medsiglip", "image_text_similarity"),
            valid_request("medsam2", "2d_segmentation"),
            valid_request("path-foundation", "pathology_embedding"),
        ]
        for request in cases:
            with self.subTest(model=request["model"]):
                response = self.router.route(request)
                self.assertEqual(response["status"], "succeeded")
                self.assertEqual(response["model"]["id"], request["model"])

    def test_malformed_failed_unavailable_timeout_and_invalid_scenarios(self):
        for scenario in (
            "malformed",
            "inference_failure",
            "unavailable",
            "timeout",
            "invalid_input",
        ):
            with self.subTest(scenario=scenario):
                response = self.router.route(valid_request(scenario=scenario))
                self.assertEqual(response["status"], "failed")
                self.assertEqual(response["result"], {})
                self.assertIn("error", response)

    def test_oversized_request_and_response_are_not_successes(self):
        oversized = valid_request()
        oversized["input"]["data_base64"] = "A" * (27_962_028)
        response = self.router.route(oversized)
        self.assertIn(response["status"], {"rejected", "failed"})
        self.assertEqual(response["result"], {})

        response = self.router.route(valid_request(scenario="oversized_response"))
        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["result"], {})

    def test_unsupported_request_is_rejected_before_dispatch(self):
        adapter = MockAdapter("medsiglip")
        adapter.infer = lambda request: (_ for _ in ()).throw(
            AssertionError("adapter must not be called")
        )
        router = ModelRouter({"medsiglip": adapter})
        response = router.route(valid_request(model="path-foundation", task="image_text_similarity"))
        self.assertEqual(response["status"], "rejected")
        self.assertEqual(response["result"], {})


class ArtifactStoreTests(unittest.TestCase):
    def test_artifact_round_trip_and_unknown_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            artifact_id = store.create(b"mock artifact", "application/octet-stream")
            self.assertEqual(store.resolve(artifact_id).read_bytes(), b"mock artifact")
            store.delete(artifact_id)
            with self.assertRaises(ArtifactError):
                store.resolve(artifact_id)

    def test_traversal_and_arbitrary_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            for artifact_id in ("../outside", "/absolute/path", "plainname"):
                with self.subTest(artifact_id=artifact_id):
                    with self.assertRaises(ArtifactError):
                        store.resolve(artifact_id)


class DockerConfigTests(unittest.TestCase):
    def test_compose_profiles_are_loopback_bound_and_isolated(self):
        root = Path(__file__).resolve().parents[1]
        compose = (root / "compose.yaml").read_text()
        for model in ("medsiglip", "medsam2", "path-foundation"):
            self.assertIn(f'profiles: ["{model}"]', compose)
            self.assertIn("127.0.0.1:", compose)
        self.assertIn('profiles: ["medsiglip-gpu"]', compose)
        self.assertIn('profiles: ["medsam2-gpu"]', compose)
        self.assertIn("MEDSIGLIP_DEVICE: ${MEDSIGLIP_DEVICE:-cpu}", compose)
        self.assertIn("MEDSAM2_DEVICE: ${MEDSAM2_DEVICE:-cpu}", compose)
        self.assertIn("MEDSAM2_2D_ENABLED: ${MEDSAM2_2D_ENABLED:-true}", compose)
        biomedparse_service = compose.split("  medsiglip-mock:", 1)[0]
        self.assertNotIn("HF_TOKEN:", biomedparse_service)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN:", biomedparse_service)
        self.assertNotIn("network_mode: host", compose)
        self.assertNotIn("privileged:", compose)
        self.assertNotIn("/var/run/docker.sock", compose)

    def test_mock_dockerfiles_have_no_model_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        for model in ("medsiglip", "medsam2"):
            requirements = (
                root / "docker" / "mock-workers" / model / "requirements.txt"
            ).read_text()
            dockerfile = (
                root / "docker" / "mock-workers" / model / "Dockerfile"
            ).read_text()
            self.assertIn("No third-party packages", requirements)
            self.assertIn("FROM python:3.12-slim", dockerfile)
            self.assertIn("USER ordin", dockerfile)

    def test_real_medsiglip_profile_is_separate_from_mock_profile(self):
        root = Path(__file__).resolve().parents[1]
        compose = (root / "compose.yaml").read_text()
        self.assertIn('profiles: ["medsiglip"]', compose)
        self.assertIn('profiles: ["medsiglip-mock"]', compose)
        self.assertIn("127.0.0.1:8781:8781", compose)
        self.assertIn("127.0.0.1:8781:8791", compose)
        self.assertIn(
            "MEDSIGLIP_CHECKPOINT_REVISION: "
            "${MEDSIGLIP_CHECKPOINT_REVISION:-9cea28a1a1195f665105faa6e8544c112fd960a4}",
            compose,
        )
        mock_worker = (
            root / "docker" / "mock-workers" / "medsiglip" / "worker.py"
        ).read_text()
        self.assertIn('HOST = "0.0.0.0"', mock_worker)
        self.assertIn('"score_semantics": "raw_similarity_not_probability"', mock_worker)
        dockerfile = (
            root / "docker" / "medsiglip" / "Dockerfile"
        ).read_text()
        lock = (
            root / "docker" / "medsiglip" / "model_requirements.txt"
        ).read_text()
        self.assertIn("MEDSIGLIP_SOURCE_REVISION=56b1447e925bb2307a680c1f82d3e34655627208", dockerfile)
        self.assertIn("--require-hashes", dockerfile)
        self.assertIn("transformers==", lock)
        self.assertIn("sentencepiece==0.2.0", lock)
        self.assertIn("protobuf==6.31.1", lock)
        self.assertIn("torch==", lock)

    def test_real_medsam2_profile_is_separate_and_3d_disabled(self):
        root = Path(__file__).resolve().parents[1]
        compose = (root / "compose.yaml").read_text()
        self.assertIn('profiles: ["medsam2"]', compose)
        self.assertIn('profiles: ["medsam2-mock"]', compose)
        self.assertIn("127.0.0.1:8782:8782", compose)
        self.assertIn("127.0.0.1:8782:8792", compose)
        self.assertIn(
            "MEDSAM2_CHECKPOINT_REVISION: "
            "${MEDSAM2_CHECKPOINT_REVISION:-e4a6f35edd7e091619cbc0750f462f1574e23955}",
            compose,
        )
        mock_worker = (
            root / "docker" / "mock-workers" / "medsam2" / "worker.py"
        ).read_text()
        self.assertIn('HOST = "0.0.0.0"', mock_worker)
        dockerfile = (
            root / "docker" / "medsam2" / "Dockerfile"
        ).read_text()
        worker = (
            root / "docker" / "medsam2" / "medsam2_worker.py"
        ).read_text()
        self.assertIn("MEDSAM2_SOURCE_REVISION=332f30d420f1d1b08e2a79b3ae6a602458808383", dockerfile)
        self.assertIn('"3d_enabled": False', worker)
        self.assertIn('MEDSAM2_2D_ENABLED=false', dockerfile)

    def test_real_path_foundation_profile_is_embedding_only(self):
        root = Path(__file__).resolve().parents[1]
        compose = (root / "compose.yaml").read_text()
        self.assertIn('profiles: ["path-foundation"]', compose)
        self.assertIn("127.0.0.1:8785:8785", compose)
        dockerfile = (
            root / "docker" / "path-foundation" / "Dockerfile"
        ).read_text()
        worker = (
            root / "docker" / "path-foundation" / "path_foundation_worker.py"
        ).read_text()
        self.assertIn("PATH_FOUNDATION_SOURCE_REVISION=8d414244d17b9fd524b834a5abd4db5f28b59ed3", dockerfile)
        self.assertIn("EMBEDDING_DIMENSIONS = 384", worker)
        self.assertIn("downstream_classifier_enabled", worker)


class MedSigLIPClientTests(unittest.TestCase):
    def make_image(self):
        image = Image.new("RGB", (20, 10), color=(255, 255, 255))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def make_response(self):
        return {
            "schema_version": "1.0",
            "request_id": "medsiglip-0001",
            "status": "succeeded",
            "model": {
                "id": "medsiglip",
                "checkpoint_revision": "reviewed-revision",
                "runtime": "transformers-pytorch",
                "device": "cuda",
                "device_supported": True,
            },
            "task": "image_text_similarity",
            "result": {
                "candidates": [
                    {"candidate_id": "0", "text": "normal", "score": 0.75, "rank": 1},
                    {"candidate_id": "1", "text": "abnormal", "score": 0.25, "rank": 2},
                ],
                "score_semantics": "raw_similarity_not_probability",
                "preprocessing": {},
            },
            "artifacts": [],
            "warnings": [],
            "timing_ms": 10,
        }

    @patch("medsiglip_client.urllib.request.build_opener")
    def test_accepts_successful_raw_scores(self, build_opener):
        build_opener.return_value.open.return_value = io.BytesIO(
            json.dumps(self.make_response()).encode("utf-8")
        )
        result = medsiglip_client.compare_image_text(
            self.make_image(),
            ["normal", "abnormal"],
        )
        self.assertEqual(result["candidates"][0]["text"], "normal")
        self.assertEqual(result["score_semantics"], "raw_similarity_not_probability")

    @patch("medsiglip_client.urllib.request.build_opener")
    def test_rejects_duplicate_and_oversized_inputs(self, build_opener):
        with self.assertRaisesRegex(medsiglip_client.MedSigLIPError, "duplicate"):
            medsiglip_client.compare_image_text(
                self.make_image(),
                ["normal", " Normal "],
            )
        with self.assertRaisesRegex(medsiglip_client.MedSigLIPError, "20 MB"):
            medsiglip_client.compare_image_text(
                b"x" * (20 * 1024 * 1024 + 1),
                ["normal"],
            )
        build_opener.assert_not_called()

    def test_refuses_remote_worker_url(self):
        with self.assertRaisesRegex(medsiglip_client.MedSigLIPError, "loopback"):
            medsiglip_client.compare_image_text(
                self.make_image(),
                ["normal"],
                service_url="https://example.com",
            )


class MedSigLIPWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        path = root / "docker" / "medsiglip" / "medsiglip_worker.py"
        spec = importlib.util.spec_from_file_location("medsiglip_worker", path)
        cls.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.worker)

    def make_image(self):
        image = Image.new("RGB", (20, 10), color=(255, 255, 255))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def test_worker_opens_png_and_transposes_orientation(self):
        image = self.worker._open_image(
            base64.b64encode(self.make_image()).decode("ascii")
        )
        self.assertEqual(image.size, (20, 10))

    def test_worker_rejects_missing_and_duplicate_candidates(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.worker._validate_candidates({})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.worker._validate_candidates({
                "texts": ["normal", " Normal "],
                "candidate_ids": ["0", "1"],
            })


class MedSAM2ClientTests(unittest.TestCase):
    def make_image(self):
        image = Image.new("RGB", (20, 10), color=(255, 255, 255))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def make_response(self):
        return {
            "schema_version": "1.0",
            "request_id": "medsam2-0001",
            "status": "succeeded",
            "model": {
                "id": "medsam2",
                "checkpoint_revision": "reviewed-revision",
                "runtime": "pytorch-sam2-video-predictor",
                "device": "cuda",
                "device_supported": True,
            },
            "task": "2d_segmentation",
            "result": {
                "dimensions": {"width": 20, "height": 10},
                "prompt": {"type": "box", "coordinate_space": "pixels"},
                "source_geometry": "original_image_pixels_top_left",
                "mask_artifact_id": "a" * 32,
            },
            "artifacts": [{"id": "a" * 32, "media_type": "image/png"}],
            "warnings": [],
            "timing_ms": 10,
        }

    def test_full_image_box_uses_image_pixel_dimensions(self):
        self.assertEqual(
            medsam2_client.full_image_box(self.make_image()),
            {"x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": 10.0},
        )

    def test_full_image_box_rejects_unreadable_data(self):
        with self.assertRaisesRegex(medsam2_client.MedSAM2Error, "could not be read"):
            medsam2_client.full_image_box(b"not an image")

    def test_rejects_invalid_box_before_dispatch(self):
        with self.assertRaisesRegex(medsam2_client.MedSAM2Error, "box"):
            medsam2_client.segment_2d(
                self.make_image(),
                {"x1": 5, "y1": 5, "x2": 5, "y2": 8},
            )

    def test_rejects_remote_worker_url(self):
        with self.assertRaisesRegex(medsam2_client.MedSAM2Error, "loopback"):
            medsam2_client.segment_2d(
                self.make_image(),
                {"x1": 1, "y1": 1, "x2": 10, "y2": 8},
                service_url="https://example.com",
            )

    @patch("medsam2_client.urllib.request.build_opener")
    def test_accepts_real_worker_mask_metadata(self, build_opener):
        build_opener.return_value.open.return_value = io.BytesIO(
            json.dumps(self.make_response()).encode("utf-8")
        )
        response = medsam2_client.segment_2d(
            self.make_image(),
            {"x1": 1, "y1": 1, "x2": 10, "y2": 8},
        )
        self.assertEqual(response["result"]["mask_artifact_id"], "a" * 32)

    @patch("medsam2_client.urllib.request.build_opener")
    def test_fetches_only_png_mask_for_opaque_id(self, build_opener):
        build_opener.return_value.open.return_value = io.BytesIO(self.make_image())
        raw = medsam2_client.fetch_mask_artifact("a" * 32)
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        request = build_opener.return_value.open.call_args.args[0]
        self.assertEqual(
            request.full_url,
            f"http://127.0.0.1:8782/v1/artifacts/{'a' * 32}",
        )

    def test_rejects_path_like_mask_artifact_id(self):
        with self.assertRaisesRegex(medsam2_client.MedSAM2Error, "invalid"):
            medsam2_client.fetch_mask_artifact("../secret")

    @patch("medsam2_client.urllib.request.build_opener")
    def test_unavailable_worker_is_visible_as_error(self, build_opener):
        import urllib.error
        build_opener.return_value.open.side_effect = urllib.error.URLError(
            "connection refused"
        )
        with self.assertRaisesRegex(medsam2_client.MedSAM2Error, "unavailable"):
            medsam2_client.segment_2d(
                self.make_image(),
                {"x1": 1, "y1": 1, "x2": 10, "y2": 8},
            )


class MedSAM2WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        path = root / "docker" / "medsam2" / "medsam2_worker.py"
        spec = importlib.util.spec_from_file_location("medsam2_worker", path)
        cls.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.worker)

    def make_image(self):
        image = Image.new("RGB", (20, 10), color=(255, 255, 255))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def test_validates_prompt_in_top_left_pixel_space(self):
        prompt = self.worker._validate_prompt({
            "prompt": {
                "type": "box",
                "x1": 1,
                "y1": 2,
                "x2": 10,
                "y2": 8,
            }
        })
        self.assertEqual(prompt["coordinate_space"], "pixels")
        self.assertEqual(prompt["origin"], "top-left")

    def test_rejects_invalid_prompt_and_image(self):
        with self.assertRaisesRegex(ValueError, "prompt object"):
            self.worker._validate_prompt(None)
        with self.assertRaisesRegex(ValueError, "box"):
            self.worker._validate_prompt({"prompt": {"type": "point"}})
        with self.assertRaisesRegex(ValueError, "encoded image"):
            self.worker._open_image(None)

    def test_reads_only_known_mask_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            original_root = self.worker.ARTIFACT_ROOT
            self.worker.ARTIFACT_ROOT = Path(temporary_directory)
            try:
                mask = Image.new("L", (20, 10), color=255)
                artifact_id = self.worker._save_mask(mask)
                self.assertTrue(
                    self.worker._read_mask_artifact(artifact_id).startswith(
                        b"\x89PNG\r\n\x1a\n"
                    )
                )
                with self.assertRaisesRegex(ValueError, "invalid"):
                    self.worker._read_mask_artifact("../secrets")
                with self.assertRaises(FileNotFoundError):
                    self.worker._read_mask_artifact("b" * 32)
            finally:
                self.worker.ARTIFACT_ROOT = original_root


class PathFoundationClientTests(unittest.TestCase):
    def make_patch(self, size=(224, 224)):
        image = Image.new("RGB", size, color=(180, 180, 180))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def make_response(self):
        artifact_id = "a" * 32
        return {
            "schema_version": "1.0",
            "request_id": "path-foundation-0001",
            "status": "succeeded",
            "model": {
                "id": "path-foundation",
                "checkpoint_revision": "reviewed-revision",
                "runtime": "tensorflow-keras",
                "device": "cpu",
                "device_supported": True,
            },
            "task": "pathology_embedding",
            "result": {
                "embedding_artifact_id": artifact_id,
                "dimensions": 384,
                "dtype": "float32",
                "preprocessing": {"patch_size": [224, 224]},
            },
            "artifacts": [{"id": artifact_id, "media_type": "application/json"}],
            "warnings": [],
            "timing_ms": 10,
        }

    def test_refuses_remote_worker_url(self):
        with self.assertRaisesRegex(path_foundation_client.PathFoundationError, "loopback"):
            path_foundation_client.embed_patch(
                self.make_patch(),
                service_url="https://example.com",
            )

    @patch("path_foundation_client.urllib.request.build_opener")
    def test_accepts_embedding_artifact_response(self, build_opener):
        build_opener.return_value.open.return_value = io.BytesIO(
            json.dumps(self.make_response()).encode("utf-8")
        )
        response = path_foundation_client.embed_patch(
            self.make_patch(size=(320, 160))
        )
        result = response["result"]
        self.assertEqual(result["dimensions"], 384)
        self.assertEqual(result["dtype"], "float32")
        self.assertEqual(len(result["embedding_artifact_id"]), 32)
        request = build_opener.return_value.open.call_args.args[0]
        request_body = json.loads(request.data)
        with Image.open(
            io.BytesIO(base64.b64decode(request_body["input"]["data_base64"]))
        ) as prepared_image:
            self.assertEqual(prepared_image.size, (224, 224))

    def test_prepares_non_square_image_as_224_patch(self):
        image = Image.new("RGB", (320, 160), (0, 255, 0))
        image.paste((255, 0, 0), (0, 0, 80, 160))
        image.paste((0, 0, 255), (240, 0, 320, 160))
        source = io.BytesIO()
        image.save(source, format="PNG")

        prepared = path_foundation_client.prepare_patch(source.getvalue())
        with Image.open(io.BytesIO(prepared)) as image:
            self.assertEqual(image.size, (224, 224))
            left_edge = image.getpixel((10, 112))
            right_edge = image.getpixel((213, 112))
            self.assertLess(left_edge[0], 10)
            self.assertGreater(left_edge[1], 245)
            self.assertLess(right_edge[2], 10)
            self.assertGreater(right_edge[1], 245)

    def test_rejects_unreadable_input_image(self):
        with self.assertRaisesRegex(
            path_foundation_client.PathFoundationError,
            "readable image",
        ):
            path_foundation_client.prepare_patch(b"not an image")

    @patch("path_foundation_client.urllib.request.build_opener")
    def test_unavailable_worker_is_visible_as_error(self, build_opener):
        import urllib.error
        build_opener.return_value.open.side_effect = urllib.error.URLError(
            "connection refused"
        )
        with self.assertRaisesRegex(path_foundation_client.PathFoundationError, "unavailable"):
            path_foundation_client.embed_patch(self.make_patch())

    @patch("path_foundation_client.urllib.request.build_opener")
    def test_fetches_valid_embedding_artifact_by_opaque_id(self, build_opener):
        artifact = {
            "dimensions": 384,
            "dtype": "float32",
            "values": [0.25] * 384,
        }
        build_opener.return_value.open.return_value = io.BytesIO(
            json.dumps(artifact).encode("utf-8")
        )
        raw = path_foundation_client.fetch_embedding_artifact("a" * 32)
        self.assertEqual(json.loads(raw)["dimensions"], 384)
        request = build_opener.return_value.open.call_args.args[0]
        self.assertEqual(
            request.full_url,
            f"http://127.0.0.1:8785/v1/artifacts/{'a' * 32}",
        )

    def test_rejects_path_like_embedding_artifact_ids(self):
        with self.assertRaisesRegex(path_foundation_client.PathFoundationError, "invalid"):
            path_foundation_client.fetch_embedding_artifact("../secret")

    @patch("path_foundation_client.urllib.request.build_opener")
    def test_rejects_malformed_embedding_artifact(self, build_opener):
        artifact = {
            "dimensions": 384,
            "dtype": "float32",
            "values": [float("nan")] * 384,
        }
        build_opener.return_value.open.return_value = io.BytesIO(
            json.dumps(artifact).encode("utf-8")
        )
        with self.assertRaisesRegex(path_foundation_client.PathFoundationError, "invalid"):
            path_foundation_client.fetch_embedding_artifact("a" * 32)


class PathFoundationWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        path = root / "docker" / "path-foundation" / "path_foundation_worker.py"
        spec = importlib.util.spec_from_file_location("path_foundation_worker", path)
        cls.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.worker)

    def make_patch(self, size=(224, 224)):
        image = Image.new("RGB", size, color=(180, 180, 180))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def test_accepts_exact_224_patch(self):
        patch = self.worker._open_patch(
            base64.b64encode(self.make_patch()).decode("ascii")
        )
        self.assertEqual(patch.size, (224, 224))

    def test_reads_only_valid_opaque_embedding_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            original_root = self.worker.ARTIFACT_ROOT
            self.worker.ARTIFACT_ROOT = Path(temporary_directory)
            try:
                artifact_id = self.worker._save_embedding([0.25] * 384)
                artifact = json.loads(
                    self.worker._read_embedding_artifact(artifact_id)
                )
                self.assertEqual(artifact["dimensions"], 384)
                with self.assertRaisesRegex(ValueError, "invalid"):
                    self.worker._read_embedding_artifact("../secrets")
                with self.assertRaises(FileNotFoundError):
                    self.worker._read_embedding_artifact("b" * 32)
            finally:
                self.worker.ARTIFACT_ROOT = original_root

    def test_rejects_wrong_patch_size(self):
        with self.assertRaisesRegex(ValueError, "224 x 224"):
            self.worker._open_patch(
                base64.b64encode(self.make_patch((223, 224))).decode("ascii")
            )


if __name__ == "__main__":
    unittest.main()

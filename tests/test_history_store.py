import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import history_store


class HistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "history.sqlite3"
        self.turns = [
            {
                "prompt": "Review this image",
                "response": "Example response",
                "attachments": [
                    {
                        "name": "scan.png",
                        "media_type": "image/png",
                        "data": b"\x89PNG\x00example",
                    },
                    {
                        "name": "report.pdf",
                        "media_type": "application/pdf",
                        "data": b"local document bytes",
                        "extracted_text": "Document text preview",
                    },
                ],
            },
            {
                "prompt": "Follow-up",
                "response": "Another response",
                "attachments": [],
                "medsiglip_result": {
                    "score_semantics": "raw_similarity_not_probability",
                    "candidates": [
                        {"rank": 1, "text": "a blue square", "score": 0.7},
                    ],
                },
                "medsam2_result": {
                    "result": {
                        "mask_artifact_id": "a" * 32,
                        "dimensions": {"width": 224, "height": 224},
                    },
                },
                "medsam2_mask_png": b"\x89PNG\r\n\x1a\nmask",
                "path_foundation_result": {
                    "result": {
                        "dimensions": 384,
                        "dtype": "float32",
                        "embedding_artifact_id": "b" * 32,
                    },
                },
                "path_foundation_embedding_json": b'{"embedding":[0.1]}',
                "response_status": "complete",
                "selected_image_region": {
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 30.0,
                    "y2": 40.0,
                },
                "selected_image_region_overlay_png": b"\x89PNG\r\n\x1a\nselected area",
                "localization": {
                    "model": "BiomedParse v1",
                    "dataset": "X-Ray-Chest",
                    "targets": ["left lung", "right lung"],
                    "mask_area_fraction": {
                        "left lung": 0.24,
                        "right lung": 0.23,
                    },
                    "overlay_png": b"\x89PNG\r\n\x1a\nlung overlay",
                    "region_overlays": [
                        {
                            "target": "left lung",
                            "mask_area_fraction": 0.24,
                            "overlay_png": b"\x89PNG\r\n\x1a\nleft overlay",
                            "duplicate_of": None,
                            "status": "candidate",
                            "detection_p_value": 0.8,
                        },
                        {
                            "target": "right lung",
                            "mask_area_fraction": 0.23,
                            "overlay_png": b"\x89PNG\r\n\x1a\nright overlay",
                            "duplicate_of": None,
                            "status": "candidate",
                            "detection_p_value": 0.8,
                        },
                    ],
                },
            },
        ]

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch.object(history_store, "_unprotect_data", side_effect=lambda value: value)
    @patch.object(history_store, "_protect_data", side_effect=lambda value: value)
    def test_round_trips_turns_and_multiple_attachments(self, _protect, _unprotect):
        history_store.save_conversation(
            "conversation-1",
            self.turns,
            self.database_path,
        )

        conversations = history_store.list_conversations(
            database_path=self.database_path,
        )
        loaded = history_store.load_conversation(
            "conversation-1",
            self.database_path,
        )

        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["id"], "conversation-1")
        self.assertEqual(conversations[0]["title"], "Review this image")
        self.assertEqual(loaded["turns"], self.turns)

    def test_reads_legacy_single_image_turns(self):
        payload = json.dumps(
            {
                "turns": [
                    {
                        "prompt": "Review this image",
                        "response": "Example response",
                        "image_name": "scan.png",
                        "image_bytes": base64.b64encode(b"image bytes").decode("ascii"),
                    }
                ]
            }
        ).encode("utf-8")

        self.assertEqual(
            history_store._deserialize_turns(payload),
            [
                {
                    "prompt": "Review this image",
                    "response": "Example response",
                    "attachments": [
                        {
                            "name": "scan.png",
                            "media_type": "image/png",
                            "data": b"image bytes",
                        }
                    ],
                }
            ],
        )

    @patch.object(history_store, "_unprotect_data", side_effect=lambda value: value)
    @patch.object(history_store, "_protect_data", side_effect=lambda value: value)
    def test_delete_removes_selected_conversation(self, _protect, _unprotect):
        history_store.save_conversation(
            "conversation-1",
            self.turns,
            self.database_path,
        )
        history_store.save_conversation(
            "conversation-2",
            self.turns,
            self.database_path,
        )

        history_store.delete_conversation(
            "conversation-1",
            self.database_path,
        )

        conversations = history_store.list_conversations(
            database_path=self.database_path,
        )
        self.assertEqual([item["id"] for item in conversations], ["conversation-2"])

    @patch.object(history_store, "_unprotect_data", side_effect=lambda value: value)
    @patch.object(history_store, "_protect_data", side_effect=lambda value: value)
    def test_delete_all_removes_every_conversation(self, _protect, _unprotect):
        for conversation_id in ("conversation-1", "conversation-2"):
            history_store.save_conversation(
                conversation_id,
                self.turns,
                self.database_path,
            )

        history_store.delete_all_conversations(self.database_path)

        self.assertEqual(
            history_store.list_conversations(database_path=self.database_path),
            [],
        )

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI is required")
    def test_dpapi_protects_and_unprotects_data(self):
        original = b"private conversation text"
        protected = history_store._protect_data(original)

        self.assertNotEqual(protected, original)
        self.assertEqual(history_store._unprotect_data(protected), original)

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI is required")
    def test_database_does_not_store_chat_text_in_plaintext(self):
        history_store.save_conversation(
            "conversation-1",
            self.turns,
            self.database_path,
        )

        database_bytes = self.database_path.read_bytes()

        self.assertNotIn(b"Review this image", database_bytes)
        self.assertNotIn(b"Example response", database_bytes)
        self.assertNotIn(b"report.pdf", database_bytes)
        self.assertNotIn(b"local document bytes", database_bytes)
        self.assertNotIn(b"Document text preview", database_bytes)
        self.assertNotIn(b"lung overlay", database_bytes)
        self.assertEqual(
            history_store.load_conversation(
                "conversation-1",
                self.database_path,
            )["turns"],
            self.turns,
        )


if __name__ == "__main__":
    unittest.main()

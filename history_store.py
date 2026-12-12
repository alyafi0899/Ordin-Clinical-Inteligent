import base64
import ctypes
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from ctypes import wintypes


DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "conversations"
    / "ordin_history.sqlite3"
)


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _input_blob(data: bytes):
    buffer = ctypes.create_string_buffer(data, len(data))
    blob = _DataBlob(
        len(data),
        ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)),
    )
    return blob, buffer


def _protect_data(data: bytes) -> bytes:
    if os.name != "nt":
        raise OSError("Encrypted chat history is supported on Windows only.")

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    source, source_buffer = _input_blob(data)
    protected = _DataBlob()
    if not crypt32.CryptProtectData(
        ctypes.byref(source),
        "Ordin chat history",
        None,
        None,
        None,
        0x1,
        ctypes.byref(protected),
    ):
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        return ctypes.string_at(protected.pbData, protected.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(protected.pbData, ctypes.c_void_p))
        del source_buffer


def _unprotect_data(data: bytes) -> bytes:
    if os.name != "nt":
        raise OSError("Encrypted chat history is supported on Windows only.")

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    source, source_buffer = _input_blob(data)
    unprotected = _DataBlob()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(source),
        None,
        None,
        None,
        None,
        0x1,
        ctypes.byref(unprotected),
    ):
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        return ctypes.string_at(unprotected.pbData, unprotected.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(unprotected.pbData, ctypes.c_void_p))
        del source_buffer


@contextmanager
def _connect(database_path: Path):
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(database_path))
    try:
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                encrypted_title BLOB NOT NULL,
                encrypted_payload BLOB NOT NULL
            )
            """
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _serialize_turns(turns: List[Dict]) -> bytes:
    stored_turns = []
    for turn in turns:
        attachments = turn.get("attachments")
        if attachments is None:
            attachments = []
            if turn.get("image_bytes"):
                attachments.append(
                    {
                        "name": turn.get("image_name") or "image",
                        "media_type": "image/png",
                        "data": turn["image_bytes"],
                    }
                )

        stored_attachments = []
        for attachment in attachments:
            stored_attachment = {
                "name": attachment["name"],
                "media_type": attachment["media_type"],
                "data": base64.b64encode(attachment["data"]).decode("ascii"),
            }
            if "extracted_text" in attachment:
                stored_attachment["extracted_text"] = attachment["extracted_text"]
            stored_attachments.append(stored_attachment)

        stored_turn = {
            "prompt": turn["prompt"],
            "response": turn["response"],
            "attachments": stored_attachments,
        }
        for field in (
            "medsiglip_result",
            "medsam2_result",
            "path_foundation_result",
            "selected_image_region",
            "response_status",
        ):
            if field in turn:
                stored_turn[field] = turn[field]
        for field in (
            "medsam2_mask_png",
            "path_foundation_embedding_json",
            "selected_image_region_overlay_png",
        ):
            if field in turn:
                stored_turn[field] = base64.b64encode(turn[field]).decode("ascii")

        localization = turn.get("localization")
        if localization is not None:
            stored_localization = {
                "model": localization["model"],
                "targets": localization["targets"],
                "mask_area_fraction": localization["mask_area_fraction"],
                "overlay_png": base64.b64encode(
                    localization["overlay_png"]
                ).decode("ascii"),
                **(
                    {"dataset": localization["dataset"]}
                    if "dataset" in localization
                    else {}
                ),
            }
            if "region_overlays" in localization:
                stored_localization["region_overlays"] = [
                    {
                        "target": region["target"],
                        "mask_area_fraction": region["mask_area_fraction"],
                        "overlay_png": base64.b64encode(
                            region["overlay_png"]
                        ).decode("ascii"),
                        "duplicate_of": region["duplicate_of"],
                        **(
                            {"status": region["status"]}
                            if "status" in region
                            else {}
                        ),
                        **(
                            {
                                "detection_p_value": region[
                                    "detection_p_value"
                                ]
                            }
                            if "detection_p_value" in region
                            else {}
                        ),
                    }
                    for region in localization["region_overlays"]
                ]
            stored_turn["localization"] = stored_localization
        stored_turns.append(stored_turn)
    return json.dumps(
        {"turns": stored_turns},
        ensure_ascii=False,
    ).encode("utf-8")


def _deserialize_turns(payload: bytes) -> List[Dict]:
    stored_turns = json.loads(payload.decode("utf-8"))["turns"]
    turns = []
    for turn in stored_turns:
        if "attachments" in turn:
            attachments = []
            for attachment in turn["attachments"]:
                decoded_attachment = {
                    "name": attachment["name"],
                    "media_type": attachment["media_type"],
                    "data": base64.b64decode(attachment["data"], validate=True),
                }
                if "extracted_text" in attachment:
                    decoded_attachment["extracted_text"] = attachment["extracted_text"]
                attachments.append(decoded_attachment)
        elif turn.get("image_bytes"):
            attachments = [
                {
                    "name": turn.get("image_name") or "image",
                    "media_type": "image/png",
                    "data": base64.b64decode(turn["image_bytes"], validate=True),
                }
            ]
        else:
            attachments = []

        decoded_turn = {
            "prompt": turn["prompt"],
            "response": turn["response"],
            "attachments": attachments,
        }
        for field in (
            "medsiglip_result",
            "medsam2_result",
            "path_foundation_result",
            "selected_image_region",
            "response_status",
        ):
            if field in turn:
                decoded_turn[field] = turn[field]
        for field in (
            "medsam2_mask_png",
            "path_foundation_embedding_json",
            "selected_image_region_overlay_png",
        ):
            if field in turn:
                decoded_turn[field] = base64.b64decode(turn[field], validate=True)

        localization = turn.get("localization")
        if localization is not None:
            decoded_localization = {
                "model": localization["model"],
                "targets": localization["targets"],
                "mask_area_fraction": localization["mask_area_fraction"],
                "overlay_png": base64.b64decode(
                    localization["overlay_png"],
                    validate=True,
                ),
                **(
                    {"dataset": localization["dataset"]}
                    if "dataset" in localization
                    else {}
                ),
            }
            if "region_overlays" in localization:
                decoded_localization["region_overlays"] = [
                    {
                        "target": region["target"],
                        "mask_area_fraction": region["mask_area_fraction"],
                        "overlay_png": base64.b64decode(
                            region["overlay_png"],
                            validate=True,
                        ),
                        "duplicate_of": region["duplicate_of"],
                        **(
                            {"status": region["status"]}
                            if "status" in region
                            else {}
                        ),
                        **(
                            {
                                "detection_p_value": region[
                                    "detection_p_value"
                                ]
                            }
                            if "detection_p_value" in region
                            else {}
                        ),
                    }
                    for region in localization["region_overlays"]
                ]
            decoded_turn["localization"] = decoded_localization
        turns.append(decoded_turn)
    return turns


def save_conversation(
    conversation_id: str,
    turns: List[Dict],
    database_path: Path = DATABASE_PATH,
) -> None:
    title = next(
        (turn["prompt"].replace("\n", " ").strip() for turn in turns if turn["prompt"].strip()),
        "Percakapan tanpa judul",
    )
    encrypted_title = _protect_data(title.encode("utf-8"))
    encrypted_payload = _protect_data(_serialize_turns(turns))
    updated_at = datetime.now(timezone.utc).isoformat()
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO conversations (
                id,
                updated_at,
                encrypted_title,
                encrypted_payload
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at = excluded.updated_at,
                encrypted_title = excluded.encrypted_title,
                encrypted_payload = excluded.encrypted_payload
            """,
            (
                conversation_id,
                updated_at,
                encrypted_title,
                encrypted_payload,
            ),
        )


def list_conversations(
    limit: int = 50,
    database_path: Path = DATABASE_PATH,
) -> List[Dict]:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, updated_at, encrypted_title
            FROM conversations
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": conversation_id,
            "updated_at": updated_at,
            "title": _unprotect_data(title).decode("utf-8"),
        }
        for conversation_id, updated_at, title in rows
    ]


def load_conversation(
    conversation_id: str,
    database_path: Path = DATABASE_PATH,
) -> Dict:
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT encrypted_payload
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()

    if row is None:
        raise KeyError("Conversation history was not found.")

    return {
        "id": conversation_id,
        "turns": _deserialize_turns(_unprotect_data(row[0])),
    }


def delete_conversation(
    conversation_id: str,
    database_path: Path = DATABASE_PATH,
) -> None:
    with _connect(database_path) as connection:
        connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )


def delete_all_conversations(database_path: Path = DATABASE_PATH) -> None:
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM conversations")

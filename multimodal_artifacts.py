import os
import re
import shutil
import uuid
from pathlib import Path


ARTIFACT_ID_PATTERN = re.compile(r"[A-Fa-f0-9]{32}")


class ArtifactError(ValueError):
    pass


class ArtifactStore:
    def __init__(self, root=None):
        configured = root or os.environ.get("ORDIN_ARTIFACT_ROOT", "data/artifacts")
        self.root = Path(configured).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, content: bytes, media_type: str) -> str:
        if not isinstance(content, bytes) or not content:
            raise ArtifactError("Artifact content must be non-empty bytes.")
        if not isinstance(media_type, str) or "/" not in media_type:
            raise ArtifactError("Artifact media_type is invalid.")
        artifact_id = uuid.uuid4().hex
        destination = self.root / f"{artifact_id}.bin"
        destination.write_bytes(content)
        return artifact_id

    def resolve(self, artifact_id: str) -> Path:
        if not isinstance(artifact_id, str) or not ARTIFACT_ID_PATTERN.fullmatch(artifact_id):
            raise ArtifactError("Unknown or invalid artifact ID.")
        path = (self.root / f"{artifact_id}.bin").resolve()
        if path.parent != self.root or not path.is_file():
            raise ArtifactError("Unknown or unavailable artifact ID.")
        return path

    def delete(self, artifact_id: str) -> None:
        path = self.resolve(artifact_id)
        path.unlink()

    def cleanup(self, max_files: int = 100) -> int:
        files = sorted(self.root.glob("*.bin"), key=lambda item: item.stat().st_mtime)
        remove_count = max(0, len(files) - max_files)
        for path in files[:remove_count]:
            path.unlink()
        return remove_count

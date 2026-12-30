from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

from ..models import Evidence, SourceLocation


class AssetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("Asset path must stay inside the data root")
        return path

    @contextmanager
    def snapshot(self, *, writer: bool = False):
        """Hold a namespace snapshot while its manifest and artifacts are in use."""
        import fcntl

        with self.path(".writer.lock").open("a+b") as lock:
            mode = fcntl.LOCK_EX | fcntl.LOCK_NB if writer else fcntl.LOCK_SH
            try:
                fcntl.flock(lock, mode)
            except BlockingIOError:
                raise RuntimeError("Index is in use by another reader or writer") from None
            yield

    def write(self, relative: str, data: bytes) -> str:
        path = self.path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return relative

    def read(self, relative: str) -> bytes:
        return self.path(relative).read_bytes()

    def save_evidence(self, evidence: Evidence, *, directory: str = "evidence") -> str:
        return self.write(f"{directory}/{evidence.id}.json", json.dumps(asdict(evidence), allow_nan=False).encode())

    def read_evidence(self, relative: str) -> Evidence:
        data = json.loads(self.read(relative))
        data["locations"] = [SourceLocation(
            page=location["page"],
            bounds=tuple(location["bounds"]) if location["bounds"] is not None else None,
            lines=tuple(location["lines"]) if location["lines"] is not None else None,
        ) for location in data["locations"]]
        return Evidence(**data)

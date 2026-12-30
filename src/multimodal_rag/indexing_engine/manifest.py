"""Filesystem manifest for committed sources and interrupted index operations."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
from typing import Literal
from uuid import UUID

from ..core.models import EmbeddingProfile, Source, stable_id
from ..core.storage.assets import AssetStore


@dataclass(frozen=True)
class ManifestEntry:
    source: Source
    pipeline: str
    status: Literal["pending", "indexed", "removing"]
    evidence: dict[str, str] = field(default_factory=dict)
    profiles: dict[str, EmbeddingProfile] = field(default_factory=dict)
    point_counts: dict[str, int] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    pages: dict[str, list[str]] = field(default_factory=dict)


def _read_entry(source_id: str, data: dict) -> ManifestEntry:
    source = Source(**data["source"])
    if source.id != source_id or str(UUID(source_id)) != source_id:
        raise ValueError("source ID must match its UUID key")
    if (not isinstance(source.path, str) or not Path(source.path).is_absolute() or ".." in Path(source.path).parts
            or stable_id("source", source.path) != source_id or not isinstance(source.kind, str)
            or not isinstance(source.content_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source.content_hash)):
        raise ValueError("invalid source path, kind or SHA-256 hash")
    pipeline = data["pipeline"]
    if not isinstance(pipeline, str) or not pipeline:
        raise ValueError("pipeline must be a nonempty string")
    status = data["status"]
    if status not in ("pending", "indexed", "removing"):
        raise ValueError("invalid indexing status")

    if data.get("generation") is not None:
        raise ValueError("Generation-based index requires rebuilding from originals in a fresh namespace")

    evidence = data["evidence"]
    if not isinstance(evidence, dict):
        raise ValueError("evidence must map UUIDs to relative JSON paths")
    for evidence_id, relative in evidence.items():
        path = PurePosixPath(relative)
        if (str(UUID(evidence_id)) != evidence_id or path.is_absolute() or ".." in path.parts
                or path != PurePosixPath("sources", source_id, f"{evidence_id}.json")):
            raise ValueError("invalid evidence UUID or relative JSON path")

    if not isinstance(data["profiles"], dict):
        raise ValueError("profiles must be keyed by embedding space")
    profiles = {}
    for space, record in data["profiles"].items():
        profile = EmbeddingProfile(**record)
        if (space not in {"text", "code", "visual", "sparse"} or profile.space != space
                or not isinstance(profile.model, str) or not profile.model
                or not isinstance(profile.revision, str) or not profile.revision
                or type(profile.dimensions) is not int or not isinstance(profile.config, dict)
                or (profile.dimensions != 0 if space == "sparse" else profile.dimensions < 1)):
            raise ValueError(f"invalid embedding profile for {space!r}")
        profiles[space] = profile
    counts = data.get("point_counts", {})
    artifacts = data.get("artifacts", [])
    pages = data.get("pages", {})
    if not isinstance(counts, dict) or any(
        space not in {"text", "code", "visual"} or type(n) is not int or n < 1 for space, n in counts.items()
    ):
        raise ValueError("Invalid point counts")
    if not isinstance(artifacts, list) or any(
        PurePosixPath(path).parent != PurePosixPath("sources", source_id) for path in artifacts
    ):
        raise ValueError("Invalid artifact paths")
    if not isinstance(pages, dict) or any(
        key not in evidence or not isinstance(ids, list) or any(item not in evidence for item in ids)
        for key, ids in pages.items()
    ):
        raise ValueError("Invalid page regions")
    return ManifestEntry(source, pipeline, status, evidence, profiles, counts, artifacts, pages)


class Manifest:
    filename = "manifest.json"
    version = 1

    def __init__(self, assets: AssetStore):
        self.assets = assets
        self.entries: dict[str, ManifestEntry] = {}
        try:
            raw = assets.read(self.filename)
        except FileNotFoundError:
            return
        path = assets.path(self.filename)
        try:
            data = json.loads(raw)
        except ValueError as error:
            raise ValueError(f"Invalid index manifest at {path}: {error}") from error
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] != self.version or not isinstance(data.get("entries"), dict)):
            raise ValueError(f"Invalid index manifest at {path}: expected version {self.version} and entries")
        for source_id, entry in data["entries"].items():
            try:
                self.entries[source_id] = _read_entry(source_id, entry)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid index manifest at {path}, source {source_id!r}: {error}") from error

    def put(self, entry: ManifestEntry) -> None:
        self._save({**self.entries, entry.source.id: entry})

    def discard(self, source_id: str) -> None:
        if source_id in self.entries:
            entries = self.entries.copy()
            del entries[source_id]
            self._save(entries)

    def _save(self, entries: dict[str, ManifestEntry]) -> None:
        data = {"version": self.version, "entries": {key: asdict(entry) for key, entry in entries.items()}}
        self.assets.write(self.filename, json.dumps(data, allow_nan=False, indent=2).encode("utf-8"))
        self.entries = entries

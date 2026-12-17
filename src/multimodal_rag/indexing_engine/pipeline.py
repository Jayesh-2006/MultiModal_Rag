"""Single-writer, file-level indexing and source lifecycle operations."""
from dataclasses import dataclass, field, replace
from io import BytesIO
from os.path import abspath
from pathlib import Path
import re
from stat import S_ISDIR

from ..core.config import Settings
from ..core.embeddings.code import CodeEncoder
from ..core.embeddings.sparse import SparseEncoder
from ..core.embeddings.text import TextEncoder
from ..core.embeddings.visual import VisualEncoder
from ..core.models import Embedding, EmbeddingProfile, Evidence, ParsedOutput, Source, stable_id
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore
from .ingestion.code import parse_code
from .ingestion.discovery import discover, is_ignored, source_type
from .ingestion.image import parse_image
from .ingestion.pdf import parse_pdf
from .ingestion.text import parse_text
from .manifest import Manifest, ManifestEntry

PIPELINE_VERSION = "part2-v1"
SPACES = ("text", "code", "visual")
ARTIFACT_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
PRIMARY_ASSETS = {"page", "crop", "normalized"}


@dataclass
class IndexResult:
    indexed: list[Source] = field(default_factory=list)
    skipped: list[Source] = field(default_factory=list)
    removed: list[Source] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceInspection:
    entry: ManifestEntry
    evidence: list[Evidence]


class IndexingPipeline:
    def __init__(self, settings: Settings | None = None, *, share_encoders: "IndexingPipeline | None" = None):
        settings = settings if settings is not None else Settings.load()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", settings.namespace):
            raise ValueError("Index namespace must use letters, digits, hyphens or underscores")
        self._managed_root = (Path(settings.data_root) / "indexes").resolve()
        index_root = self._managed_root / settings.namespace
        if index_root.is_symlink():
            raise ValueError("Index storage directory cannot be a symbolic link")
        self.assets = AssetStore(index_root)
        self.vectors = VectorStore(settings.qdrant_url, f"{settings.namespace}_index")
        self._text = TextEncoder() if share_encoders is None else share_encoders._text
        self._code = CodeEncoder() if share_encoders is None else share_encoders._code
        self._sparse = SparseEncoder() if share_encoders is None else share_encoders._sparse
        self._visual = VisualEncoder() if share_encoders is None else share_encoders._visual

    def index(self, path: str | Path, *, ignore: tuple[str, ...] = (), ocr: bool = False) -> IndexResult:
        """Index a file or directory without removing missing sources."""
        _, files = discover(path, ignore=ignore, excluded_root=self._managed_root)
        return self._index_files(Manifest(self.assets), files, ocr)

    def sync(self, path: str | Path, *, ignore: tuple[str, ...] = (), ocr: bool = False) -> IndexResult:
        """Index a directory and remove missing, non-ignored sources within it."""
        scope, files = discover(path, ignore=ignore, excluded_root=self._managed_root)
        if not scope.is_dir():
            raise ValueError("Sync requires an existing directory")
        manifest = Manifest(self.assets)
        result = self._index_files(manifest, files, ocr)
        for entry in tuple(manifest.entries.values()):
            source = entry.source
            source_path = Path(source.path)
            if source_path == scope or not source_path.is_relative_to(scope):
                continue
            relative = source_path.relative_to(scope)
            if is_ignored(relative, ignore):
                continue
            try:
                if _missing(scope, relative):
                    self._remove(manifest, entry)
                    result.removed.append(source)
            except Exception as error:
                result.failures[source.id] = _failure(source_path, error)
        return result

    def remove(self, path: str | Path) -> bool:
        """Remove one registered source, including one whose input file is gone."""
        manifest = Manifest(self.assets)
        entry = manifest.entries.get(_source_id(Path(abspath(path))))
        if entry is None:
            return False
        self._remove(manifest, entry)
        return True

    def inspect(self, path: str | Path) -> SourceInspection | None:
        entry = Manifest(self.assets).entries.get(_source_id(Path(abspath(path))))
        if entry is None:
            return None
        evidence = []
        if entry.status == "indexed":
            evidence = [self.assets.read_evidence(relative) for relative in entry.evidence.values()]
        return SourceInspection(entry, evidence)

    def stats(self) -> dict[str, int]:
        counts = {"indexed": 0, "pending": 0, "removing": 0, "evidence": 0}
        for entry in Manifest(self.assets).entries.values():
            counts[entry.status] += 1
            if entry.status == "indexed":
                counts["evidence"] += len(entry.evidence)
        return counts

    def _index_files(self, manifest: Manifest, files: list[Path], ocr: bool) -> IndexResult:
        result = IndexResult()
        for path in files:
            try:
                source = Source.from_path(path)
                kind = source_type(path)
                pipeline = f"{PIPELINE_VERSION}:ocr={int(ocr)}" if kind == "pdf" else PIPELINE_VERSION
                previous = manifest.entries.get(source.id)
                if (previous and previous.status == "indexed" and previous.source == source
                        and previous.pipeline == pipeline):
                    result.skipped.append(source)
                    continue

                match kind:
                    case "pdf":
                        parsed = parse_pdf(path, ocr=ocr)
                    case "code":
                        parsed = parse_code(path)
                    case "text":
                        parsed = parse_text(path)
                    case "image":
                        parsed = parse_image(path)
                    case _:
                        raise ValueError(f"Unsupported source: {path}")
                if parsed.source != source:
                    raise ValueError("Source changed during parsing. Retry indexing.")

                pending = ManifestEntry(source, pipeline, "pending")
                manifest.put(pending)
                files_kept, evidence = self._save_evidence(parsed)
                profiles, points_kept = self._write_vectors(parsed.evidence)
                if Source.from_path(path) != source:
                    raise ValueError("Source changed during indexing. Retry indexing.")
                self._prune(source.id, files_kept, points_kept)
                manifest.put(replace(pending, status="indexed", evidence=evidence, profiles=profiles))
                result.indexed.append(source)
            except Exception as error:
                result.failures[_source_id(path)] = _failure(path, error)
        return result

    def _save_evidence(self, parsed: ParsedOutput) -> tuple[set[str], dict[str, str]]:
        directory = self._source_directory(parsed.source.id)
        evidence = {item.id: item for item in parsed.evidence}
        if len(evidence) != len(parsed.evidence):
            raise ValueError("Parser returned duplicate evidence IDs")
        files_kept = set()
        for artifact in parsed.artifacts:
            item = evidence[artifact.evidence_id]
            extension = ARTIFACT_EXTENSIONS[artifact.media_type]
            relative = f"{directory}/{item.id}-{artifact.role}{extension}"
            self.assets.write(relative, artifact.data)
            files_kept.add(relative)
            item.metadata.setdefault("assets", {})[artifact.role] = relative
            if artifact.role in PRIMARY_ASSETS:
                item.asset = relative
        records = {item.id: self.assets.save_evidence(item, directory=directory) for item in parsed.evidence}
        files_kept.update(records.values())
        return files_kept, records

    def _write_vectors(self, evidence: list[Evidence]) -> tuple[dict[str, EmbeddingProfile], dict[str, set[str]]]:
        from PIL import Image

        profiles: dict[str, EmbeddingProfile] = {}
        points = {space: set() for space in SPACES}

        def write(item: Evidence, dense: Embedding, sparse: Embedding | None = None):
            self.vectors.upsert(item, dense, sparse)
            profiles[dense.profile.space] = dense.profile
            if sparse is not None:
                profiles["sparse"] = sparse.profile
            points[dense.profile.space].add(item.id)

        text = [item for item in evidence if item.kind in {"text", "table", "figure"}
                and item.content and item.content.strip() and item.metadata.get("embeddable", True)]
        code = [item for item in evidence if item.kind == "code" and item.content and item.content.strip()]
        for items, encoder in ((text, self._text), (code, self._code)):
            for start in range(0, len(items), 16):
                batch = items[start:start + 16]
                contents = [item.content or "" for item in batch]
                dense_rows = encoder.documents(contents)
                sparse_rows = self._sparse.documents(contents)
                for item, dense, sparse in zip(batch, dense_rows, sparse_rows, strict=True):
                    write(item, dense, sparse)

        for item in evidence:
            if item.kind in {"page", "image"}:
                if item.asset is None:
                    raise ValueError(f"No render available for {item.kind} evidence {item.id}")
                with Image.open(BytesIO(self.assets.read(item.asset))) as image:
                    write(item, self._visual.document(image))
        return profiles, points

    def _source_directory(self, source_id: str) -> str:
        relative = f"sources/{source_id}"
        if (self.assets.root / relative).is_symlink() or self.assets.path(relative) != self.assets.root / relative:
            raise ValueError("Source storage directory must stay at its managed path")
        return relative

    def _prune(self, source_id: str, files_kept: set[str], points_kept: dict[str, set[str]]) -> None:
        for space in SPACES:
            keep = points_kept.get(space, ())
            if keep or self.vectors.client.collection_exists(self.vectors.collection(space)):
                self.vectors.delete_source(space, source_id, keep=keep)
        directory = self.assets.path(self._source_directory(source_id))
        if not directory.exists():
            return
        for file in directory.iterdir():
            if file.relative_to(self.assets.root).as_posix() not in files_kept:
                file.unlink()
        if not files_kept:
            directory.rmdir()

    def _remove(self, manifest: Manifest, entry: ManifestEntry) -> None:
        manifest.put(replace(entry, status="removing"))
        self._prune(entry.source.id, set(), {})
        manifest.discard(entry.source.id)


def _source_id(path: Path) -> str:
    return stable_id("source", path.as_posix())


def _failure(path: Path, error: Exception) -> str:
    return f"{path}: {type(error).__name__}: {error}"


def _missing(scope: Path, relative: Path) -> bool:
    """Check each component so sync never marks a linked subtree as missing."""
    if not S_ISDIR(scope.lstat().st_mode):
        raise ValueError("Sync scope stopped being a directory")
    path = scope
    for index, part in enumerate(relative.parts):
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            return True
        if index < len(relative.parts) - 1 and not S_ISDIR(info.st_mode):
            return False
    return False

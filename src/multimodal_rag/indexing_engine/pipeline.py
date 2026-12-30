"""Single-writer, file-level indexing and source lifecycle operations."""
from dataclasses import asdict, dataclass, field, replace
from functools import wraps
from hashlib import sha256
from io import BytesIO
from os.path import abspath
from pathlib import Path
import re
from stat import S_ISDIR

from ..core.config import Settings
from ..core.embeddings import Encoders
from ..core.models import Embedding, EmbeddingProfile, Evidence, ParsedOutput, Source, stable_id
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore, WriteProfiles, evidence_hash
from .ingestion.code import parse_code
from .ingestion.discovery import discover, is_ignored, source_type
from .ingestion.image import parse_image
from .ingestion.pdf import parse_pdf
from .ingestion.text import parse_text
from .manifest import Manifest, ManifestEntry

PIPELINE_VERSION = "part2-v1"
TEXT_PIPELINE_VERSION = "text-v2"
CODE_PIPELINE_VERSION = "code-v2"
PDF_PIPELINE_VERSION = "pdf-v3"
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


def _writer(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.assets.snapshot(writer=True):
            return method(self, *args, **kwargs)

    return locked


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
        self.encoders = Encoders() if share_encoders is None else share_encoders.encoders

    @_writer
    def index(self, path: str | Path, *, ignore: tuple[str, ...] = (), ocr: bool = False) -> IndexResult:
        """Index a file or directory without removing missing sources."""
        _, files = discover(path, ignore=ignore, excluded_root=self._managed_root)
        return self._index_files(Manifest(self.assets), files, ocr)

    @_writer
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

    @_writer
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

    def _integrity(self, entry: ManifestEntry, *, validate_collections: bool = True) -> None:
        if entry.status != "indexed":
            raise ValueError(f"Source is {entry.status}")
        expected = {space: {} for space in SPACES}
        for key, path in entry.evidence.items():
            item = self.assets.read_evidence(path)
            if item.id != key or item.source_id != entry.source.id:
                raise ValueError("Evidence identity mismatch")
            for role, asset in item.metadata.get("assets", {}).items():
                data = self.assets.read(asset)
                digest = item.metadata.get("asset_hashes", {}).get(role)
                if not data or (digest and sha256(data).hexdigest() != digest):
                    raise ValueError(f"Invalid artifact {asset}")
            if item.kind in {"page", "image"}:
                if not item.asset or not self.assets.path(item.asset).is_file():
                    raise ValueError("Missing visual artifact")
                space = "visual"
            elif item.content and item.content.strip() and item.metadata.get("embeddable", True):
                space = "code" if item.kind == "code" else "text"
            else:
                continue
            expected[space][key] = evidence_hash(item)
        for space, items in expected.items():
            if not items:
                continue
            name = self.vectors.collection(space)
            client = self.vectors.client
            if not client.collection_exists(name):
                raise ValueError(f"Missing collection {name}")
            profile = entry.profiles[space]
            if validate_collections:
                self.vectors.validate_collection(profile)
            ids = list(items)
            for start in range(0, len(ids), 64):
                batch = ids[start:start + 64]
                rows = client.retrieve(name, ids=batch, with_payload=True, with_vectors=True)
                if {str(row.id) for row in rows} != set(batch):
                    raise ValueError(f"Missing vectors in {name}")
                for row in rows:
                    payload = row.payload or {}
                    if payload.get("source_id") != entry.source.id or payload.get("evidence_hash") != items[str(row.id)]:
                        raise ValueError(f"Stale or mismatched evidence in {name}")
                    if payload.get("model_profile") != asdict(profile):
                        raise ValueError(f"Incompatible point in {name}")
                    if not row.vector or space not in row.vector:
                        raise ValueError(f"Missing {space} vector")
                    if space != "visual" and ("sparse" not in row.vector or
                            payload.get("sparse_profile") != asdict(entry.profiles["sparse"])):
                        raise ValueError(f"Missing or incompatible sparse vector in {name}")

    def check_integrity(self) -> dict[str, str]:
        """Report source problems without changing the index."""
        problems = {}
        with self.assets.snapshot():
            for key, entry in Manifest(self.assets).entries.items():
                try:
                    self._integrity(entry)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    problems[key] = str(error)
        return problems

    def _can_skip(self, entry: ManifestEntry) -> bool:
        if not entry.point_counts:
            return False
        if not all(self.assets.path(path).is_file() for path in (*entry.evidence.values(), *entry.artifacts)):
            return False
        for space, count in entry.point_counts.items():
            if not self.vectors.client.collection_exists(self.vectors.collection(space)):
                return False
            if self.vectors.count_source(space, entry.source.id) != count:
                return False
        return True

    def _index_files(self, manifest: Manifest, files: list[Path], ocr: bool) -> IndexResult:
        result = IndexResult()
        validated: WriteProfiles = {}
        for path in files:
            try:
                source = Source.from_path(path)
                kind = source_type(path)
                pipeline = {"text": TEXT_PIPELINE_VERSION, "code": CODE_PIPELINE_VERSION,
                            "pdf": f"{PDF_PIPELINE_VERSION}:ocr={int(ocr)}", "image": PIPELINE_VERSION}[kind]
                previous = manifest.entries.get(source.id)
                if previous and previous.status == "removing":
                    self._remove(manifest, previous)
                    previous = None
                if (previous and previous.status == "indexed" and previous.source == source
                        and previous.pipeline == pipeline and self._can_skip(previous)):
                    result.skipped.append(source)
                    continue

                match kind:
                    case "pdf":
                        parsed = parse_pdf(path, ocr=ocr, source=source)
                    case "code":
                        parsed = parse_code(path, source=source)
                    case "text":
                        parsed = parse_text(path, source=source)
                    case "image":
                        parsed = parse_image(path, source=source)
                    case _:
                        raise ValueError(f"Unsupported source: {path}")
                self._fit_chunks(parsed)
                if not parsed.evidence:
                    raise ValueError("Source contains no usable evidence")
                pending = ManifestEntry(source, pipeline, "pending")
                manifest.put(pending)

                files_kept, evidence = self._save_evidence(parsed)
                profiles, points_kept = self._write_vectors(parsed.evidence, validated)
                self._prune(source.id, files_kept, points_kept)
                pages = {}
                if kind == "pdf":
                    for item in parsed.evidence:
                        if item.kind in {"text", "figure", "table"} and any(loc.bounds for loc in item.locations):
                            page = stable_id(source.id, f"page:{item.locations[0].page}")
                            if page in evidence:
                                pages.setdefault(page, []).append(item.id)
                indexed = replace(
                    pending, status="indexed", evidence=evidence, profiles=profiles, pages=pages,
                    point_counts={space: len(ids) for space, ids in points_kept.items() if ids},
                    artifacts=sorted(files_kept - set(evidence.values())),
                )
                self._integrity(indexed, validate_collections=False)
                if Source.from_path(path) != source:
                    raise ValueError("Source changed during indexing")
                manifest.put(indexed)
                result.indexed.append(source)
            except Exception as error:
                result.failures[_source_id(path)] = f"{_failure(path, error)}. Fix the error and reindex this file."
        return result

    def _fit_chunks(self, parsed: ParsedOutput) -> None:
        """Keep parser boundaries unless the actual document tokenizer requires a split."""
        chunks = []
        for item in parsed.evidence:
            if not item.content or not item.content.strip() or not item.metadata.get("embeddable", True):
                chunks.append(item)
                continue
            encoder = self.encoders.code if item.kind == "code" else self.encoders.text
            spans = encoder.document_spans(item.content)
            if len(spans) == 1:
                chunks.append(item)
                continue
            parent = item.parent_id
            if item.kind in {"table", "figure"}:
                item.metadata["embeddable"] = False
                chunks.append(item)
                parent = item.id
            for start, end in spans:
                content = item.content[start:end]
                metadata = {**item.metadata, "embeddable": True, "chunk_offsets": [start, end]}
                locations = item.locations
                if "offsets" in metadata:
                    origin = metadata["offsets"][0]
                    metadata["offsets"] = [origin + start, origin + end]
                    first = item.locations[0].lines[0]
                    line = first + len(re.findall(r"\r\n|\r|\n", item.content[:start]))
                    last = line + len(re.findall(r"\r\n|\r|\n", content.rstrip("\r\n")))
                    locations = [replace(item.locations[0], lines=(line, last))]
                chunks.append(replace(item, id=stable_id(item.id, f"tokens:{start}:{end}"),
                                      content=content, locations=locations, metadata=metadata, parent_id=parent))
        parsed.evidence = chunks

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
            item.metadata.setdefault("asset_hashes", {})[artifact.role] = sha256(artifact.data).hexdigest()
            if artifact.role in PRIMARY_ASSETS:
                item.asset = relative
        records = {item.id: self.assets.save_evidence(item, directory=directory) for item in parsed.evidence}
        files_kept.update(records.values())
        return files_kept, records

    def _write_vectors(
        self, evidence: list[Evidence], validated: WriteProfiles,
    ) -> tuple[dict[str, EmbeddingProfile], dict[str, set[str]]]:
        from PIL import Image

        profiles: dict[str, EmbeddingProfile] = {}
        points = {space: set() for space in SPACES}

        def write(rows: list[tuple[Evidence, Embedding, Embedding | None]]):
            self.vectors.upsert_batch(rows, validated=validated)
            for item, dense, sparse in rows:
                profiles[dense.profile.space] = dense.profile
                if sparse is not None:
                    profiles["sparse"] = sparse.profile
                points[dense.profile.space].add(item.id)

        text = [item for item in evidence if item.kind in {"text", "table", "figure"}
                and item.content and item.content.strip() and item.metadata.get("embeddable", True)]
        code = [item for item in evidence if item.kind == "code" and item.content and item.content.strip()]
        for items, encoder in ((text, self.encoders.text), (code, self.encoders.code)):
            for start in range(0, len(items), 16):
                batch = items[start:start + 16]
                contents = [item.content or "" for item in batch]
                dense_rows = encoder.documents(contents)
                sparse_rows = self.encoders.sparse.documents(contents)
                write(list(zip(batch, dense_rows, sparse_rows, strict=True)))

        for item in evidence:
            if item.kind in {"page", "image"}:
                if item.asset is None:
                    raise ValueError(f"No render available for {item.kind} evidence {item.id}")
                with Image.open(BytesIO(self.assets.read(item.asset))) as image:
                    # Bound memory to one page's multivector, even for large PDFs.
                    write([(item, self.encoders.visual.document(image), None)])
        return profiles, points

    def _source_directory(self, source_id: str) -> str:
        relative = f"sources/{source_id}"
        if (self.assets.root / relative).is_symlink() or self.assets.path(relative) != self.assets.root / relative:
            raise ValueError("Source storage directory must stay at its managed path")
        return relative

    def _prune(self, source_id: str, files_kept: set[str], points_kept: dict[str, set[str]]) -> None:
        directory = self.assets.path(self._source_directory(source_id))
        for space in SPACES:
            keep = points_kept.get(space, ())
            if self.vectors.client.collection_exists(self.vectors.collection(space)):
                self.vectors.delete_source(space, source_id, keep=keep)
        if not directory.exists():
            return
        for file in directory.iterdir():
            if file.is_dir() or file.is_symlink():
                raise ValueError(f"Unexpected directory or link in source storage: {file}")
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

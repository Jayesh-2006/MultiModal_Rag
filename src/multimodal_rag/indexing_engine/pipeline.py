"""Single-writer, file-level indexing and source lifecycle operations."""
from dataclasses import asdict, dataclass, field, replace
from functools import wraps
from hashlib import sha256
from io import BytesIO
from os.path import abspath
from pathlib import Path
import re
from shutil import rmtree
from stat import S_ISDIR
from uuid import uuid4

from ..core.config import Settings
from ..core.embeddings import Encoders
from ..core.models import Embedding, EmbeddingProfile, Evidence, ParsedOutput, Source, stable_id
from ..core.storage.assets import AssetStore
from ..core.storage.qdrant import VectorStore, WriteProfiles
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

    def _integrity(self, entry: ManifestEntry) -> None:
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
            point_id = stable_id(entry.generation, key) if entry.generation else key
            expected[space][point_id] = item
        for space, items in expected.items():
            if not items:
                continue
            name = self.vectors.collection(space)
            client = self.vectors.client
            if not client.collection_exists(name):
                raise ValueError(f"Missing collection {name}")
            profile = entry.profiles[space]
            self.vectors.validate_collection(profile)
            ids = list(items)
            for start in range(0, len(ids), 64):
                batch = ids[start:start + 64]
                rows = client.retrieve(name, ids=batch, with_payload=True, with_vectors=True)
                if {str(row.id) for row in rows} != set(batch):
                    raise ValueError(f"Missing vectors in {name}")
                for row in rows:
                    payload = row.payload or {}
                    item = items[str(row.id)]
                    if (payload.get("id") != item.id or payload.get("source_id") != item.source_id
                            or payload.get("generation") != entry.generation
                            or payload.get("model_profile") != asdict(profile)):
                        raise ValueError(f"Incompatible point in {name}")
                    if not row.vector or space not in row.vector:
                        raise ValueError(f"Missing {space} vector")
                    if space != "visual" and ("sparse" not in row.vector or
                            payload.get("sparse_profile") != asdict(entry.profiles["sparse"])):
                        raise ValueError(f"Missing or incompatible sparse vector in {name}")

    @_writer
    def check_integrity(self, *, repair: bool = False) -> dict[str, str]:
        """Return unresolved source problems, optionally rebuilding from available originals."""
        manifest = Manifest(self.assets)
        problems = {}
        for key, entry in list(manifest.entries.items()):
            try:
                if repair and entry.status == "removing":
                    self._remove(manifest, entry)
                    continue
                self._integrity(entry)
                if self._dirty(key).exists():
                    if not repair:
                        raise ValueError("Interrupted indexing cleanup")
                    self._cleanup(entry)
            except (OSError, ValueError, KeyError, TypeError) as error:
                if not repair:
                    problems[key] = str(error)
                    continue
                result = self._index_files(manifest, [Path(entry.source.path)], entry.pipeline.endswith("ocr=1"))
                problems.update(result.failures)
        return problems

    def _dirty(self, source_id: str) -> Path:
        return self.assets.path(f"{self._source_directory(source_id)}/.staging")

    def _cleanup(self, entry: ManifestEntry) -> None:
        keep = {stable_id(entry.generation, key) if entry.generation else key for key in entry.evidence}
        files = set(entry.evidence.values())
        if not entry.generation:
            directory = self.assets.path(self._source_directory(entry.source.id))
            files.update(p.relative_to(self.assets.root).as_posix() for p in directory.iterdir() if p.is_file())
        self._prune(entry.source.id, files, {space: keep for space in entry.profiles},
                    generation=entry.generation)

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
                if previous and self._dirty(source.id).exists():
                    self._cleanup(previous)
                if (previous and previous.status == "indexed" and previous.source == source
                        and previous.pipeline == pipeline):
                    try:
                        self._integrity(previous)
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                    else:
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
                self._fit_chunks(parsed)

                generation = str(uuid4())
                pending = ManifestEntry(source, pipeline, "pending", generation=generation)
                if previous is None:
                    manifest.put(pending)
                self.assets.write(f"{self._source_directory(source.id)}/.staging", generation.encode())
                files_kept, evidence = self._save_evidence(parsed, generation)
                profiles, points_kept = self._write_vectors(parsed.evidence, validated, generation)
                committed = replace(pending, status="indexed", evidence=evidence, profiles=profiles)
                self._integrity(committed)
                if Source.from_path(path) != source:
                    raise ValueError("Source changed during indexing. Retry indexing.")
                manifest.put(committed)
                self._prune(source.id, files_kept, points_kept, generation=generation)
                result.indexed.append(source)
            except Exception as error:
                result.failures[_source_id(path)] = _failure(path, error)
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

    def _save_evidence(self, parsed: ParsedOutput, generation: str) -> tuple[set[str], dict[str, str]]:
        directory = f"{self._source_directory(parsed.source.id)}/{generation}"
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
        self, evidence: list[Evidence], validated: WriteProfiles, generation: str,
    ) -> tuple[dict[str, EmbeddingProfile], dict[str, set[str]]]:
        from PIL import Image

        profiles: dict[str, EmbeddingProfile] = {}
        points = {space: set() for space in SPACES}

        def write(rows: list[tuple[Evidence, Embedding, Embedding | None]]):
            self.vectors.upsert_batch(rows, validated=validated, generation=generation)
            for item, dense, sparse in rows:
                profiles[dense.profile.space] = dense.profile
                if sparse is not None:
                    profiles["sparse"] = sparse.profile
                points[dense.profile.space].add(stable_id(generation, item.id))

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

    def _prune(self, source_id: str, files_kept: set[str], points_kept: dict[str, set[str]],
               *, generation: str | None = None) -> None:
        for space in SPACES:
            keep = points_kept.get(space, ())
            if self.vectors.client.collection_exists(self.vectors.collection(space)):
                self.vectors.delete_source(space, source_id, keep=keep)
        directory = self.assets.path(self._source_directory(source_id))
        if not directory.exists():
            return
        for file in directory.iterdir():
            if file.name in {generation, ".staging"}:
                continue
            if file.is_dir() and not file.is_symlink():
                if not re.fullmatch(r"[0-9a-f-]{36}", file.name):
                    raise ValueError(f"Unexpected directory in source storage: {file}")
                rmtree(file)
            elif file.relative_to(self.assets.root).as_posix() not in files_kept:
                file.unlink()
        self._dirty(source_id).unlink(missing_ok=True)
        if not files_kept and not generation:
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

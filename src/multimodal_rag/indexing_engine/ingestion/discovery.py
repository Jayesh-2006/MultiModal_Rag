"""Discover supported sources under a file or directory supplied by the caller."""

from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Literal


SourceType = Literal["pdf", "text", "code", "image"]

_CODE_SUFFIXES = {
    ".c", ".cc", ".cpp", ".cs", ".cxx", ".dart", ".go", ".h", ".hpp", ".java",
    ".js", ".jsx", ".kt", ".kts", ".lua", ".php", ".py", ".pyi", ".r", ".rb",
    ".rs", ".scala", ".sh", ".sql", ".swift", ".ts", ".tsx", ".vue", ".zsh",
}
_IGNORED_DIRECTORIES = {"__pycache__", "build", "dist", "node_modules", "target", "vendor", "venv"}


def source_type(path: Path) -> SourceType | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".txt"}:
        return "text"
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image"
    if suffix in _CODE_SUFFIXES:
        return "code"
    return None


def is_ignored(relative: Path, ignore: tuple[str, ...] = ()) -> bool:
    """Check a relative path and its ancestors with or without on-disk entries."""
    return any(
        candidate.name.startswith(".") or candidate.name.lower() in _IGNORED_DIRECTORIES
        or any(fnmatchcase(candidate.as_posix(), pattern) for pattern in ignore)
        for candidate in (relative, *relative.parents) if candidate.name
    )


def _raise_scan_error(error: OSError) -> None:
    raise error


def discover(
    path: str | Path, *, ignore: tuple[str, ...] = (), excluded_root: Path | None = None,
) -> tuple[Path, list[Path]]:
    """Return a canonical scope and its supported files, in path order.

    Case-sensitive fnmatch patterns match slash-separated paths relative to the
    scope, or the basename for a direct file. A matching directory is pruned.
    """
    requested = Path(path).absolute()
    if any(candidate.is_symlink() for candidate in (requested, *requested.parents)):
        raise ValueError(f"Source path cannot traverse a symbolic link: {path}")
    scope = requested.resolve(strict=True)
    excluded = excluded_root.resolve() if excluded_root is not None else None
    if excluded is not None and scope.is_relative_to(excluded):
        raise ValueError(f"Cannot index the managed storage directory: {scope}")

    mode = scope.stat().st_mode
    if S_ISREG(mode):
        if source_type(scope) is None:
            raise ValueError(f"Unsupported source type: {scope}")
        if is_ignored(Path(scope.name), ignore):
            raise ValueError(f"Source path is ignored: {scope}")
        return scope, [scope]
    if not S_ISDIR(mode):
        raise ValueError(f"Source must be a regular file or directory: {scope}")

    def ignored(candidate: Path) -> bool:
        return (is_ignored(candidate.relative_to(scope), ignore)
                or (excluded is not None and candidate.is_relative_to(excluded)))

    files = []
    for directory, subdirs, names in scope.walk(on_error=_raise_scan_error):
        subdirs[:] = [name for name in subdirs if not ignored(directory / name)]
        for name in names:
            candidate = directory / name
            if (source_type(candidate) is not None and not ignored(candidate)
                    and S_ISREG(candidate.lstat().st_mode)):
                files.append(candidate)
    return scope, sorted(files)

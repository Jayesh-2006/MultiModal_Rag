"""Persistent names for the Streamlit app's managed SDK namespaces."""

import json
import re
from pathlib import Path
from shutil import rmtree

from multimodal_rag.core.storage.assets import AssetStore
from multimodal_rag.core.storage.qdrant import VectorStore
from multimodal_rag.indexing_engine.pipeline import SPACES

DEMO_NAMESPACE = "part55_demo"
DEMO_NAME = "Demo corpus"
BASE_ID = re.compile(r"kb_[0-9a-f]{32}")
CATALOG = "knowledge-bases.json"


def check_managed_path(path: Path) -> None:
    if any(candidate.is_symlink() for candidate in (path, *path.parents)):
        raise ValueError("Managed storage paths cannot contain symbolic links.")


def read_bases(root: Path) -> dict[str, dict]:
    path = root / CATALOG
    check_managed_path(path)
    try:
        bases = json.loads(path.read_bytes())
    except FileNotFoundError:
        bases = {}
    if not isinstance(bases, dict) or any(
        (key != DEMO_NAMESPACE and not BASE_ID.fullmatch(key)) or not isinstance(row, dict)
        or not isinstance(row.get("name"), str) or not row["name"].strip()
        or type(row.get("deleting")) is not bool
        or (key == DEMO_NAMESPACE and row["name"] != DEMO_NAME)
        or ("deleted" in row and (key != DEMO_NAMESPACE or type(row["deleted"]) is not bool))
        for key, row in bases.items()
    ):
        raise ValueError("Invalid knowledge base catalog.")
    # Older catalogs kept the demo implicit. Retain a deletion record so it stays hidden on restart.
    return {DEMO_NAMESPACE: {"name": DEMO_NAME, "deleting": False}, **bases}


def write_bases(root: Path, bases: dict[str, dict]) -> None:
    check_managed_path(root / CATALOG)
    AssetStore(root).write(CATALOG, json.dumps(bases, ensure_ascii=False, indent=2).encode())


def display_name(value: str, bases: dict[str, dict], namespace: str | None = None) -> str:
    name = value.strip()
    used = {row["name"].casefold() for key, row in bases.items() if key != namespace}
    if not 1 <= len(name) <= 64 or not name.isprintable():
        raise ValueError("Enter a name with 1–64 printable characters.")
    if name.casefold() in used | {DEMO_NAME.casefold()}:
        raise ValueError("A knowledge base with that name already exists.")
    return name


def uploads_path(root: Path, namespace: str) -> Path:
    return root / "uploads" if namespace == DEMO_NAMESPACE else root / "bases" / namespace / "uploads"


def delete_base(root: Path, namespace: str, bases: dict[str, dict], qdrant_url: str) -> None:
    demo = namespace == DEMO_NAMESPACE
    if (not demo and not BASE_ID.fullmatch(namespace)) or namespace not in bases or bases[namespace].get("deleted"):
        raise ValueError("Only a registered knowledge base can be deleted.")
    uploads = uploads_path(root, namespace)
    # The demo uploads live directly under root, alongside the catalog and other bases.
    paths = (root / "indexes" / namespace, uploads if demo else uploads.parent)
    for path in paths:
        check_managed_path(path)
        if path.exists() and not path.is_dir():
            raise ValueError("Expected a managed knowledge base directory.")

    # Keep a retryable entry if either storage backend fails mid-delete.
    bases[namespace]["deleting"] = True
    write_bases(root, bases)
    vectors = VectorStore(qdrant_url, f"{namespace}_index")
    try:
        for space in SPACES:
            collection = vectors.collection(space)
            if vectors.client.collection_exists(collection) and not vectors.client.delete_collection(collection):
                raise RuntimeError(f"Could not delete the {space} collection.")
    finally:
        vectors.client.close()
    for path in paths:
        if path.exists():
            rmtree(path)

    if demo:
        bases[namespace] = {"name": DEMO_NAME, "deleting": False, "deleted": True}
    else:
        del bases[namespace]
    write_bases(root, bases)

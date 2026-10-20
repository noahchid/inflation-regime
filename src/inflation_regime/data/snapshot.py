"""Cache raw source downloads with a SHA-256 manifest so analyses run on frozen data."""

import hashlib
import json
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

MANIFEST_NAME = "manifest.json"
USER_AGENT = "inflation-regime/0.1 (academic research)"

Fetcher = Callable[[str], bytes]


class SnapshotError(RuntimeError):
    """Raised when the raw-data snapshot is missing, empty, or has been modified."""


@dataclass(frozen=True)
class ManifestEntry:
    name: str
    url: str
    filename: str
    sha256: str
    fetched_at: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def http_fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def load_manifest(raw_dir: Path) -> dict[str, ManifestEntry]:
    path = raw_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {name: ManifestEntry(**entry) for name, entry in raw.items()}


def _write_manifest(raw_dir: Path, manifest: dict[str, ManifestEntry]) -> None:
    payload = {name: asdict(entry) for name, entry in sorted(manifest.items())}
    (raw_dir / MANIFEST_NAME).write_text(json.dumps(payload, indent=2) + "\n")


def fetch_source(
    name: str,
    url: str,
    filename: str,
    raw_dir: Path,
    fetcher: Fetcher = http_fetch,
    refresh: bool = False,
) -> ManifestEntry:
    """Download `url` into `raw_dir/filename` unless an identical cached copy exists."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    existing = manifest.get(name)
    target = raw_dir / filename
    if existing is not None and not refresh and existing.url == url and target.exists():
        return existing
    data = fetcher(url)
    if not data:
        raise SnapshotError(f"empty download for '{name}' from {url}")
    target.write_bytes(data)
    entry = ManifestEntry(
        name=name,
        url=url,
        filename=filename,
        sha256=sha256_bytes(data),
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    manifest[name] = entry
    _write_manifest(raw_dir, manifest)
    return entry


def verify_snapshot(
    raw_dir: Path,
    names: Iterable[str],
    expected: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Path]:
    """Return paths for `names`, raising if any is absent or differs from its manifest hash.

    `expected` maps a source name to the (url, filename) the config asks for; a snapshot
    fetched from a different URL or into a different file is rejected rather than reused.
    """
    manifest = load_manifest(raw_dir)
    paths: dict[str, Path] = {}
    for name in names:
        entry = manifest.get(name)
        if entry is None:
            raise SnapshotError(
                f"source '{name}' missing from manifest in {raw_dir}; run `inflation-regime fetch`"
            )
        if expected is not None and name in expected:
            url, filename = expected[name]
            if (entry.url, entry.filename) != (url, filename):
                raise SnapshotError(
                    f"config source for '{name}' differs from snapshot "
                    f"({entry.url} -> {url}); run `inflation-regime fetch`"
                )
        path = raw_dir / entry.filename
        if not path.exists():
            raise SnapshotError(f"file {path} for source '{name}' is missing")
        if sha256_bytes(path.read_bytes()) != entry.sha256:
            raise SnapshotError(f"hash mismatch for '{name}' ({path}); file changed since fetch")
        paths[name] = path
    return paths

from pathlib import Path

import pytest

from inflation_regime.data.snapshot import (
    SnapshotError,
    fetch_source,
    load_manifest,
    sha256_bytes,
    verify_snapshot,
)


class CountingFetcher:
    def __init__(self, payload: bytes = b"a,b\n1,2\n") -> None:
        self.payload = payload
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        return self.payload


def test_fetch_writes_file_and_manifest(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    entry = fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    assert (tmp_path / "cpi.csv").read_bytes() == fetcher.payload
    assert entry.sha256 == sha256_bytes(fetcher.payload)
    assert load_manifest(tmp_path)["cpi"] == entry


def test_cached_source_not_refetched(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    assert len(fetcher.calls) == 1


def test_refresh_and_url_change_refetch(tmp_path: Path) -> None:
    fetcher = CountingFetcher()
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher)
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=fetcher, refresh=True)
    fetch_source("cpi", "https://x.test/cpi2", "cpi.csv", tmp_path, fetcher=fetcher)
    assert len(fetcher.calls) == 3


def test_empty_download_rejected(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="empty"):
        fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher(b""))


def test_verify_snapshot_ok(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    assert verify_snapshot(tmp_path, ["cpi"]) == {"cpi": tmp_path / "cpi.csv"}


def test_verify_snapshot_detects_tampering(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    (tmp_path / "cpi.csv").write_bytes(b"tampered")
    with pytest.raises(SnapshotError, match="hash mismatch"):
        verify_snapshot(tmp_path, ["cpi"])


def test_verify_snapshot_missing_source(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="inflation-regime fetch"):
        verify_snapshot(tmp_path, ["cpi"])


def test_verify_snapshot_missing_file(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    (tmp_path / "cpi.csv").unlink()
    with pytest.raises(SnapshotError, match="missing"):
        verify_snapshot(tmp_path, ["cpi"])


def test_verify_snapshot_rejects_config_mismatch(tmp_path: Path) -> None:
    fetch_source("cpi", "https://x.test/cpi", "cpi.csv", tmp_path, fetcher=CountingFetcher())
    ok = {"cpi": ("https://x.test/cpi", "cpi.csv")}
    assert verify_snapshot(tmp_path, ["cpi"], expected=ok) == {"cpi": tmp_path / "cpi.csv"}
    with pytest.raises(SnapshotError, match=r"'cpi'.*differs.*inflation-regime fetch"):
        verify_snapshot(tmp_path, ["cpi"], expected={"cpi": ("https://x.test/new", "cpi.csv")})
    with pytest.raises(SnapshotError, match=r"'cpi'.*differs"):
        verify_snapshot(tmp_path, ["cpi"], expected={"cpi": ("https://x.test/cpi", "other.csv")})

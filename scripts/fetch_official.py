"""Fetch official source PDFs listed in data/sources.yaml.

Idempotent and provenance-locked: downloads are verified as real PDFs
(%PDF magic + expected size when known), SHA-256 hashed, and recorded in
data/raw_official/manifest_lock.json. Re-runs skip files whose hash still
matches the lock. Each PDF gets a ``<filename>.meta.json`` sidecar with
doc_id/doc_type/effective_fy/status/publisher/source_url — the parser
merges sidecars over its defaults, which is how scanned gazette PDFs get
correct temporal metadata.

Usage:
    python scripts/fetch_official.py [--force] [--probe]
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.yaml"
OUT_DIR = ROOT / "data" / "raw_official"
LOCK_PATH = OUT_DIR / "manifest_lock.json"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClauseGuard/1.0 (official-source fetch)"}
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download_httpx(url: str, dest: Path) -> tuple[int, int]:
    origin = url.rsplit("/", 2)[0] if "://" in url else url
    headers = {
        "User-Agent": BROWSER_UA, "Accept": "application/pdf,*/*",
        "Referer": origin + "/", "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        expected = int(r.headers.get("Content-Length", 0) or 0)
        written = 0
        with dest.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                written += len(chunk)
        if expected and written != expected:
            raise OSError(f"size mismatch: got {written}, expected {expected}")
        return r.status_code, written


def _download_curl(url: str, dest: Path) -> tuple[int, int]:
    """Fallback transport: some .gov.in hosts bot-block non-browser TLS
    fingerprints (httpx) while curl succeeds. Same integrity checks apply."""
    import shutil
    import subprocess

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("curl not available as fallback transport")
    origin = url.rsplit("/", 2)[0] if "://" in url else url
    proc = subprocess.run(
        [curl, "-sL", "--fail", "--max-time", "300", "-A", BROWSER_UA,
         "-e", origin + "/", "-o", str(dest), url],
        capture_output=True, text=True, timeout=360, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    return 200, dest.stat().st_size


def download(url: str, dest: Path, retries: int = 3) -> tuple[int, int]:
    """Try httpx (browser headers), then curl fallback. Returns (status, bytes)."""
    last_exc: Exception | None = None
    backoff = 1.0
    for transport in (_download_httpx, _download_curl):
        for attempt in range(retries):
            try:
                return transport(url, dest)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                dest.unlink(missing_ok=True)
                time.sleep(backoff)
                backoff *= 2
    raise RuntimeError(f"download failed (httpx+curl): {last_exc}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="re-download even if lock matches")
    p.add_argument("--probe", action="store_true", help="HEAD-only check, no downloads")
    args = p.parse_args()

    manifest = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))
    sources = manifest["sources"]
    print(f"{len(sources)} official sources in {SOURCES.relative_to(ROOT)}")

    if args.probe:
        with httpx.Client(headers=UA, follow_redirects=True, timeout=60) as client:
            for s in sources:
                try:
                    r = client.head(s["url"])
                    print(f"{r.status_code}  {r.headers.get('content-type','?')}  "
                          f"{r.headers.get('content-length','?')}B  {s['id']}")
                except Exception as exc:  # noqa: BLE001
                    print(f"ERR {exc}  {s['id']}")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock: dict = {}
    if LOCK_PATH.exists():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    failures = []
    for s in sources:
        dest = OUT_DIR / s["filename"]
        entry = lock.get(s["id"], {})
        if not args.force and dest.exists() and entry.get("sha256") == sha256_file(dest):
            print(f"skip (locked)  {s['id']}")
            continue
        print(f"fetching       {s['id']}  <- {s['url']}")
        try:
            status, nbytes = download(s["url"], dest)
            magic = dest.read_bytes()[:4]
            if magic != b"%PDF":
                raise OSError(f"not a PDF (magic={magic!r})")
            digest = sha256_file(dest)
            sidecar = {
                "doc_id": s["id"], "doc_title": s["title"], "publisher": s["publisher"],
                "doc_type": s["doc_type"], "effective_fy": s["effective_fy"],
                "status": s["status"], "source_url": s["url"],
            }
            (OUT_DIR / (s["filename"] + ".meta.json")).write_text(
                json.dumps(sidecar, indent=2), encoding="utf-8")
            lock[s["id"]] = {
                "url": s["url"], "filename": s["filename"], "sha256": digest,
                "bytes": nbytes, "http_status": status,
                "fetched_at": datetime.now(UTC).isoformat(),
            }
            print(f"  ok  {nbytes} bytes  sha256={digest[:16]}…")
        except Exception as exc:  # noqa: BLE001
            failures.append((s["id"], str(exc)))
            print(f"  FAILED: {exc}")

    LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nlock written: {LOCK_PATH.relative_to(ROOT)} ({len(lock)} entries)")
    if failures:
        print("failures:", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

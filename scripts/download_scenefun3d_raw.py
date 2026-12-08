#!/usr/bin/env python3
"""Download and verify the original SceneFun3D pilot-scene assets.

The two full RGB/depth ZIPs are fetched as small, resumable HTTP byte ranges.
Each range is checked against Content-Range, the declared total size, and the
archive ETag before it is kept. Completed ZIPs are CRC-tested before promotion.
No archive is extracted or replaced by a sampled subset.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE = "https://cvg-data.inf.ethz.ch/scenefun3d/v1/train"
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def request(url, headers, timeout=90):
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def remote_info(url):
    for attempt in range(1, 7):
        try:
            with request(url, {"User-Agent": "SceneFun3D-E0-raw-data/1.0"}, timeout=60) as response:
                size = int(response.headers["Content-Length"])
                return size, response.headers.get("ETag"), response.headers.get("Last-Modified")
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            if attempt == 6:
                raise
            emit("remote_info_retry", url=url, attempt=attempt, error=str(error))
            time.sleep(min(10 * attempt, 60))


def fetch_chunk(url, start, end, total, etag, chunk_dir, retries, timeout):
    end_inclusive = end - 1
    chunk = chunk_dir / f"{start}-{end_inclusive}.part"
    receipt = chunk.with_suffix(chunk.suffix + ".json")
    expected_size = end - start
    if chunk.is_file() and chunk.stat().st_size == expected_size:
        try:
            saved = json.loads(receipt.read_text()) if receipt.is_file() else {}
            chunk_hash = sha256(chunk)
            if saved.get("bytes") == expected_size and saved.get("sha256") == chunk_hash:
                return chunk
            # Older resumable downloads saved complete, range-checked .part
            # files without receipts. Record their local digest so they can be
            # reused; the final assembled archive still must pass ZIP CRC.
            if not saved and not receipt.exists():
                atomic_json(receipt, {"bytes": expected_size, "sha256": chunk_hash,
                                      "migrated_legacy_range": True})
                emit("legacy_chunk_adopted", start=start, end=end_inclusive,
                     bytes=expected_size)
                return chunk
        except (OSError, ValueError, TypeError):
            pass
    for attempt in range(1, retries + 1):
        temporary = chunk.with_suffix(chunk.suffix + ".tmp")
        try:
            headers = {
                "Range": f"bytes={start}-{end_inclusive}",
                "Accept-Encoding": "identity",
                "User-Agent": "SceneFun3D-E0-raw-data/1.0",
            }
            if etag and not etag.startswith("W/"):
                headers["If-Range"] = etag
            with request(url, headers, timeout=timeout) as response:
                if response.status != 206:
                    raise IOError(f"expected HTTP 206 for byte range, got {response.status}")
                match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if not match or tuple(map(int, match.groups())) != (start, end_inclusive, total):
                    raise IOError(f"unexpected Content-Range: {response.headers.get('Content-Range')}")
                response_etag = response.headers.get("ETag")
                if etag and response_etag and response_etag != etag:
                    raise IOError("archive ETag changed during download")
                data = response.read(expected_size + 1)
            if len(data) != expected_size:
                raise IOError(f"truncated chunk: expected {expected_size}, got {len(data)}")
            temporary.write_bytes(data)
            temporary.replace(chunk)
            atomic_json(receipt, {"bytes": expected_size, "sha256": hashlib.sha256(data).hexdigest()})
            return chunk
        except urllib.error.HTTPError as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"range {start}-{end_inclusive} failed after {retries} attempts: HTTP {error.code}") from error
            retry_after = error.headers.get("Retry-After") if error.headers else None
            try:
                wait = max(10, min(float(retry_after), 120)) if retry_after else min(15 * attempt, 60)
            except (TypeError, ValueError):
                wait = min(15 * attempt, 60)
            emit("chunk_retry", start=start, end=end_inclusive, attempt=attempt,
                 error=f"HTTP {error.code}", wait_seconds=wait)
            time.sleep(wait)
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"range {start}-{end_inclusive} failed after {retries} attempts: {error}") from error
            emit("chunk_retry", start=start, end=end_inclusive, attempt=attempt, error=str(error))
            time.sleep(min(2 * attempt, 15))
    raise AssertionError("unreachable")


def ensure_zip_crc(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        entries = len(archive.infolist())
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure at member {bad}")
    return entries


def download_archive(url, path, chunk_size, workers, retries, timeout):
    path.parent.mkdir(parents=True, exist_ok=True)
    total, etag, modified = remote_info(url)
    emit("archive_remote", asset=path.name, bytes=total, etag=etag, last_modified=modified)
    if path.is_file() and path.stat().st_size == total:
        entries = ensure_zip_crc(path)
        emit("archive_verified_existing", asset=path.name, bytes=total, entries=entries)
        return {"bytes": total, "sha256": sha256(path), "etag": etag,
                "last_modified": modified, "zip_entries": entries}

    if shutil.disk_usage(path.parent).free < total + 512 * 2**20:
        raise RuntimeError(f"Insufficient free disk space to download {path.name}")
    chunk_dir = path.parent / ".range_chunks" / path.name
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + chunk_size, total)) for start in range(0, total, chunk_size)]
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch_chunk, url, start, end, total, etag,
                               chunk_dir, retries, timeout) for start, end in ranges]
        for future in as_completed(pending):
            future.result()
            completed += 1
            if completed == len(ranges) or completed % 8 == 0:
                emit("archive_progress", asset=path.name, chunks=completed,
                     chunk_count=len(ranges), percent=round(completed * 100 / len(ranges), 1))

    assembling = path.with_name(path.name + ".assembling")
    digest = hashlib.sha256()
    written = 0
    with assembling.open("wb") as output:
        for start, end in ranges:
            chunk = chunk_dir / f"{start}-{end-1}.part"
            data = chunk.read_bytes()
            if len(data) != end - start:
                raise RuntimeError(f"Cached range has wrong size: {chunk}")
            output.write(data)
            digest.update(data)
            written += len(data)
        output.flush()
        os.fsync(output.fileno())
    if written != total:
        raise RuntimeError(f"Assembled size mismatch: {written} != {total}")
    try:
        entries = ensure_zip_crc(assembling)
    except Exception:
        assembling.unlink(missing_ok=True)
        raise
    assembling.replace(path)
    emit("archive_verified", asset=path.name, bytes=written, entries=entries,
         sha256=digest.hexdigest())
    return {"bytes": written, "sha256": digest.hexdigest(), "etag": etag,
            "last_modified": modified, "zip_entries": entries}


def download_small(url, path, retries):
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_size, etag, modified = remote_info(url)
    if path.exists() and path.stat().st_size == expected_size:
        return {"bytes": path.stat().st_size, "sha256": sha256(path)}
    partial = path.with_name(path.name + ".part")
    if partial.exists() and partial.stat().st_size == expected_size:
        partial.replace(path)
        return {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if partial.exists() and partial.stat().st_size > expected_size:
        partial.unlink()
    for attempt in range(1, retries + 1):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "SceneFun3D-E0-raw-data/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with request(url, headers, timeout=90) as response:
                append = offset > 0 and response.status == 206
                if append:
                    match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                    if not match or int(match.group(1)) != offset or int(match.group(3)) != expected_size:
                        raise IOError("unexpected Content-Range while resuming metadata file")
                else:
                    offset = 0
                mode = "ab" if append else "wb"
                with partial.open(mode) as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
            actual_size = partial.stat().st_size
            if actual_size != expected_size:
                raise IOError(f"downloaded size mismatch: {actual_size} != {expected_size}")
            partial.replace(path)
            return {"bytes": path.stat().st_size, "sha256": sha256(path)}
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            if attempt == retries:
                raise RuntimeError(f"metadata download failed: {url}: {error}") from error
            emit("metadata_retry", asset=path.name, attempt=attempt, error=str(error))
            time.sleep(min(2 * attempt, 15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visit", default="420673")
    parser.add_argument("--video", default="42445198")
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=60,
                        help="per-range socket timeout in seconds")
    parser.add_argument("--assets", nargs="+", help="optional asset names to download")
    args = parser.parse_args()
    if args.chunk_mib < 1 or args.workers < 1 or args.workers > 4 or args.retries < 1 or args.timeout < 10:
        parser.error("chunk-mib/retries must be positive and workers must be 1..4")

    visit_dir = ROOT / "data/scenefun3d" / args.visit
    video_dir = visit_dir / args.video
    visit_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = visit_dir / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "visit_id": args.visit, "video_id": args.video, "assets": {},
        "official_downloader": "https://github.com/SceneFun3D/scenefun3d/blob/main/data_downloader/download_utils/download_data.py",
        "license": "https://scenefun3d.github.io/documentation/license/",
    }
    manifest.setdefault("assets", {})
    base = f"{BASE}/{args.visit}"
    chunk_size = args.chunk_mib * 2**20
    assets = [
        ("hires_depth", f"{args.video}/hires_depth.zip", video_dir / "hires_depth.zip", True),
        ("hires_wide", f"{args.video}/hires_wide.zip", video_dir / "hires_wide.zip", True),
        ("laser_scan_5mm", f"{args.visit}_laser_scan.ply", visit_dir / f"{args.visit}_laser_scan.ply", False),
        ("annotations", f"{args.visit}_annotations.json", visit_dir / f"{args.visit}_annotations.json", False),
        ("descriptions", f"{args.visit}_descriptions.json", visit_dir / f"{args.visit}_descriptions.json", False),
        ("motions", f"{args.visit}_motions.json", visit_dir / f"{args.visit}_motions.json", False),
        ("estimated_transform", f"{args.video}/{args.video}_estimated_transform.npy", video_dir / f"{args.video}_estimated_transform.npy", False),
        ("refined_transform", f"{args.video}/{args.video}_refined_transform.npy", video_dir / f"{args.video}_refined_transform.npy", False),
    ]
    if args.assets:
        available = {name for name, _, _, _ in assets}
        unknown = set(args.assets) - available
        if unknown:
            parser.error(f"unknown asset name(s): {', '.join(sorted(unknown))}")
        assets = [item for item in assets if item[0] in set(args.assets)]
    for asset, relative, path, is_zip in assets:
        url = f"{base}/{relative}"
        result = (download_archive(url, path, chunk_size, args.workers, args.retries, args.timeout)
                  if is_zip else download_small(url, path, args.retries))
        manifest["assets"][asset] = {
            "url": url, "path": str(path.relative_to(ROOT)), **result,
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json(manifest_path, manifest)
    manifest["raw_download_scope"] = "Complete original RGB and depth ZIPs plus visit annotations, descriptions, motions, and video transforms; ZIPs CRC-tested and retained without extracting all frames."
    atomic_json(manifest_path, manifest)
    emit("all_original_pilot_assets_ready", visit=args.visit, video=args.video,
         assets=[name for name, _, _, _ in assets], manifest=str(manifest_path))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch selected SceneFun3D ZIP members using validated HTTP byte ranges.

The HTTP/ZIP implementation uses only the Python standard library. Frame
selection deliberately calls the existing E0 adapter (and its installed NumPy
dependencies), so its FPS order is identical to the experiment's selection.

Examples, from E0/:
  .venv/bin/python scripts/fetch_scenefun_frames.py --probe
  .venv/bin/python scripts/fetch_scenefun_frames.py --frames-only

No request is permitted to fall back from HTTP 206 to an entire-archive GET.
Requests are serial. HTTP 429 and transient server/network failures are retried
with 15/30/45-second backoff; a longer Retry-After value is respected.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import email.utils
from email.parser import BytesParser
from email.policy import default as email_policy
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
BASE = "https://cvg-data.inf.ethz.ch/scenefun3d/v1/train"
ASSETS = ("hires_depth", "hires_wide")
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def event(kind, **values):
    print(json.dumps({"event": kind, **values}, ensure_ascii=False), flush=True)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class RangeNotSupported(RuntimeError):
    """Server did not honor the byte range; no response body was consumed."""


class RemoteArchiveChanged(RuntimeError):
    """Archive identity changed while reading it; never combine its versions."""


class RemoteRangeReader(io.RawIOBase):
    """Seekable reader with bounded, strictly checked HTTP Range requests.

    ZIP central-directory reads are persisted in a versioned metadata cache.
    A whole compressed member can be prefetched as one transient range, so
    ZipFile's small local-header reads do not cause additional network calls.
    """

    def __init__(self, url, cache_dir, retries=4, min_delay=.25, opener=None):
        super().__init__()
        self.url = url
        self.cache_root = Path(cache_dir)
        self.retries = retries
        self.min_delay = min_delay
        self.opener = opener or urllib.request.urlopen
        self.position = 0
        self.total_bytes = None
        self.etag = None
        self.last_modified = None
        self.request_count = 0
        self.transferred_bytes = 0
        self._last_request_finished = 0.0
        self._metadata_phase = True
        self._cached = []
        self._transient = None
        self._identity_verified_this_run = False
        # A saved strong identity permits reuse of verified central-directory
        # bytes. The next actual request sends If-Range and rejects changed data.
        source_path = self.cache_root / "source.json"
        if source_path.exists():
            try:
                saved = json.loads(source_path.read_text())
                if (saved.get("source_url") == url and saved.get("total_bytes", 0) > 0
                        and (saved.get("etag") or saved.get("last_modified"))):
                    self.total_bytes = int(saved["total_bytes"])
                    self.etag = saved.get("etag")
                    self.last_modified = saved.get("last_modified")
                    self.version_dir = self.cache_root / self._version()
                    self._load_cached_ranges()
                    if self._cached:
                        event("metadata_cache_reused", **self.source_metadata())
                        return
            except (OSError, ValueError, KeyError, TypeError):
                pass
            self.total_bytes = self.etag = self.last_modified = None
            self._cached = []
        # The suffix request supplies size and the EOCD in one small operation.
        # 256 KiB also contains SceneFun3D's ~1041-entry central directory.
        start, payload, headers = self._http_range(suffix=262144)
        self.version_dir = self.cache_root / self._version()
        self.version_dir.mkdir(parents=True, exist_ok=True)
        self._load_cached_ranges()
        self._remember(start, payload)
        atomic_json(self.cache_root / "source.json", self.source_metadata())
        event("range_supported", **self.source_metadata())

    def _version(self):
        identity = json.dumps({"url": self.url, "size": self.total_bytes,
                               "etag": self.etag, "last_modified": self.last_modified},
                              sort_keys=True).encode()
        return hashlib.sha256(identity).hexdigest()[:24]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.total_bytes + offset
        else:
            raise ValueError("Unknown seek origin")
        if position < 0:
            raise ValueError("Negative seek")
        self.position = int(position)
        return self.position

    def read(self, size=-1):
        if self.closed:
            raise ValueError("I/O operation on closed archive")
        if size is None or size < 0:
            size = self.total_bytes - self.position
        size = min(int(size), max(0, self.total_bytes - self.position))
        if size <= 0:
            return b""
        start = self.position
        end = start + size
        for cached_start, cached_data in ([self._transient] if self._transient else []) + self._cached:
            if cached_start <= start and end <= cached_start + len(cached_data):
                value = cached_data[start-cached_start:end-cached_start]
                self.position = end
                return value
        _, value, _ = self._http_range(start=start, end=end-1)
        if self._metadata_phase:
            self._remember(start, value)
        self.position = end
        return value

    def readinto(self, buffer):
        value = self.read(len(buffer))
        buffer[:len(value)] = value
        return len(value)

    def finish_metadata(self):
        self._metadata_phase = False

    def prefetch_member(self, start, end_exclusive):
        """Fetch exactly one local-header/member span, then serve ZIP reads locally."""
        if not 0 <= start < end_exclusive <= self.total_bytes:
            raise ValueError("Invalid ZIP member span")
        self._transient = None
        _, payload, _ = self._http_range(start=start, end=end_exclusive-1)
        self._transient = (start, payload)

    def release_member(self):
        self._transient = None

    def source_metadata(self):
        return {"source_url": self.url, "total_bytes": self.total_bytes,
                "etag": self.etag, "last_modified": self.last_modified,
                "http_range_verified": True, "request_count": self.request_count,
                "identity_verified_this_run": self._identity_verified_this_run,
                "transferred_bytes": self.transferred_bytes}

    def _load_cached_ranges(self):
        # Same-length replacements cannot be detected without an HTTP identity.
        # In that unusual case, only cache ranges within the current process.
        if not self.etag and not self.last_modified:
            return
        index = self.version_dir / "ranges.json"
        if not index.exists():
            return
        try:
            entries = json.loads(index.read_text())
        except (OSError, ValueError):
            return
        for row in entries:
            path = self.version_dir / row["file"]
            if not path.is_file():
                continue
            payload = path.read_bytes()
            if len(payload) == row["bytes"] and hashlib.sha256(payload).hexdigest() == row["sha256"]:
                self._cached.append((int(row["start"]), payload))

    def _remember(self, start, payload):
        # Metadata is small; never persist compressed image payloads here.
        if any(a == start and b == payload for a, b in self._cached):
            return
        self._cached.append((start, payload))
        rows = []
        for offset, value in self._cached:
            name = f"{offset}-{offset+len(value)-1}.bin"
            path = self.version_dir / name
            if not path.exists():
                path.write_bytes(value)
            rows.append({"start": offset, "bytes": len(value), "file": name,
                         "sha256": hashlib.sha256(value).hexdigest()})
        atomic_json(self.version_dir / "ranges.json", rows)

    @staticmethod
    def _retry_delay(attempt, response_headers=None):
        default = 15 * (attempt + 1)
        retry_after = (response_headers or {}).get("Retry-After")
        if not retry_after:
            return default
        try:
            return max(default, float(retry_after))
        except ValueError:
            try:
                value = email.utils.parsedate_to_datetime(retry_after)
                if value.tzinfo is None:
                    value = value.replace(tzinfo=timezone.utc)
                return max(default, (value-datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return default

    def _http_range(self, start=None, end=None, suffix=None):
        range_value = f"bytes=-{suffix}" if suffix is not None else f"bytes={start}-{end}"
        headers = {"Range": range_value, "Accept-Encoding": "identity",
                   "User-Agent": "E0-SceneFun3D-selected-frames/1.0"}
        if self.etag and not self.etag.startswith("W/"):
            headers["If-Range"] = self.etag
        elif self.last_modified:
            headers["If-Range"] = self.last_modified
        request = urllib.request.Request(self.url, headers=headers)
        for attempt in range(self.retries):
            idle = self.min_delay-(time.monotonic()-self._last_request_finished)
            if idle > 0:
                time.sleep(idle)
            try:
                self.request_count += 1
                with self.opener(request, timeout=90) as response:
                    status = getattr(response, "status", response.getcode())
                    if status != 206:
                        # Closing before reading is essential: never consume a 200 ZIP.
                        raise RangeNotSupported(f"Expected HTTP 206, received {status}: {self.url}")
                    match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                    if not match:
                        raise RangeNotSupported("Missing or invalid Content-Range")
                    actual_start, actual_end, total = map(int, match.groups())
                    expected_start = max(0, total-suffix) if suffix is not None else start
                    expected_end = total-1 if suffix is not None else end
                    if (actual_start, actual_end) != (expected_start, expected_end):
                        raise RangeNotSupported(f"Unexpected Content-Range: {match.group(0)}; requested {range_value}")
                    if total <= actual_end or actual_start < 0 or actual_end < actual_start:
                        raise RangeNotSupported("Impossible byte range")
                    encoding = response.headers.get("Content-Encoding", "identity")
                    if encoding not in ("identity", ""):
                        raise RangeNotSupported(f"Encoded byte ranges are unsupported: {encoding}")
                    etag = response.headers.get("ETag")
                    modified = response.headers.get("Last-Modified")
                    if self.total_bytes is not None and total != self.total_bytes:
                        raise RemoteArchiveChanged("Remote ZIP size changed")
                    if self.etag and etag and etag != self.etag:
                        raise RemoteArchiveChanged("Remote ZIP ETag changed")
                    if self.last_modified and modified and modified != self.last_modified:
                        raise RemoteArchiveChanged("Remote ZIP Last-Modified changed")
                    expected_size = actual_end-actual_start+1
                    declared = response.headers.get("Content-Length")
                    if declared and int(declared) != expected_size:
                        raise RangeNotSupported("Content-Length does not match Content-Range")
                    payload = response.read(expected_size+1)
                    if len(payload) != expected_size:
                        raise OSError(f"Truncated range: expected {expected_size}, got {len(payload)}")
                    self.total_bytes = total
                    self.etag = self.etag or etag
                    self.last_modified = self.last_modified or modified
                    self.transferred_bytes += len(payload)
                    self._identity_verified_this_run = True
                    return actual_start, payload, dict(response.headers)
            except urllib.error.HTTPError as error:
                if error.code not in (408, 425, 429, 500, 502, 503, 504) or attempt+1 >= self.retries:
                    raise
                delay = self._retry_delay(attempt, error.headers)
                error.close()
                event("http_retry", source_url=self.url, status=error.code,
                      attempt=attempt+1, wait_seconds=delay)
                time.sleep(delay)
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                if attempt+1 >= self.retries:
                    raise
                delay = self._retry_delay(attempt)
                event("network_retry", source_url=self.url, reason=str(error),
                      attempt=attempt+1, wait_seconds=delay)
                time.sleep(delay)
            finally:
                self._last_request_finished = time.monotonic()
        raise RuntimeError("Range retries exhausted")

    def fetch_ranges(self, ranges, multipart=True):
        """Return {(start, end_exclusive): bytes}, bounding multipart body size."""
        ranges = list(ranges)
        if not ranges:
            return {}
        if any(not 0 <= start < end <= self.total_bytes for start, end in ranges):
            raise ValueError("Invalid member byte range")
        if len(ranges) == 1 or not multipart:
            return {(start, end): self._http_range(start=start, end=end-1)[1]
                    for start, end in ranges}
        header = ",".join(f"{start}-{end-1}" for start, end in ranges)
        headers = {"Range": "bytes="+header, "Accept-Encoding": "identity",
                   "User-Agent": "E0-SceneFun3D-selected-frames/1.0"}
        if self.etag and not self.etag.startswith("W/"):
            headers["If-Range"] = self.etag
        elif self.last_modified:
            headers["If-Range"] = self.last_modified
        request = urllib.request.Request(self.url, headers=headers)
        expected_payload = sum(end-start for start, end in ranges)
        maximum_body = expected_payload + max(65536, 4096*len(ranges))
        for attempt in range(self.retries):
            idle = self.min_delay-(time.monotonic()-self._last_request_finished)
            if idle > 0:
                time.sleep(idle)
            try:
                self.request_count += 1
                with self.opener(request, timeout=120) as response:
                    status = getattr(response, "status", response.getcode())
                    if status != 206:
                        raise RangeNotSupported(f"Multipart range expected HTTP 206, received {status}")
                    content_type = response.headers.get("Content-Type", "")
                    if not content_type.lower().startswith("multipart/byteranges"):
                        # Some servers ignore the list or coalesce it to a huge
                        # range. Do not read that response; use bounded fallback.
                        raise RangeNotSupported(f"Multipart unsupported: {content_type}")
                    if response.headers.get("Content-Encoding", "identity") not in ("", "identity"):
                        raise RangeNotSupported("Encoded multipart ranges are unsupported")
                    declared = response.headers.get("Content-Length")
                    if declared and int(declared) > maximum_body:
                        raise RangeNotSupported("Multipart body exceeds requested bytes plus bounded MIME overhead")
                    etag = response.headers.get("ETag")
                    modified = response.headers.get("Last-Modified")
                    if self.etag and etag and self.etag != etag:
                        raise RemoteArchiveChanged("Multipart ZIP ETag changed")
                    if self.last_modified and modified and self.last_modified != modified:
                        raise RemoteArchiveChanged("Multipart ZIP Last-Modified changed")
                    body = response.read(maximum_body+1)
                    if len(body) > maximum_body or (declared and len(body) != int(declared)):
                        raise RangeNotSupported("Invalid multipart body length")
                    self.transferred_bytes += len(body)
                    values = parse_multipart_ranges(content_type, body, ranges, self.total_bytes)
                    self._identity_verified_this_run = True
                    return values
            except urllib.error.HTTPError as error:
                if error.code in (400, 416):
                    error.close()
                    raise RangeNotSupported(f"Multipart request rejected with HTTP {error.code}")
                if error.code not in (408, 425, 429, 500, 502, 503, 504) or attempt+1 >= self.retries:
                    raise
                delay = self._retry_delay(attempt, error.headers)
                error.close()
                event("multipart_http_retry", source_url=self.url, status=error.code,
                      attempt=attempt+1, wait_seconds=delay)
                time.sleep(delay)
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                if attempt+1 >= self.retries:
                    raise
                delay = self._retry_delay(attempt)
                event("multipart_network_retry", source_url=self.url, reason=str(error),
                      attempt=attempt+1, wait_seconds=delay)
                time.sleep(delay)
            finally:
                self._last_request_finished = time.monotonic()
        raise RuntimeError("Multipart range retries exhausted")


def parse_multipart_ranges(content_type, body, ranges, total_bytes):
    """Strictly check each MIME part, its range, total size and decoded length."""
    message = BytesParser(policy=email_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body)
    if not message.is_multipart() or message.defects:
        raise RangeNotSupported("Malformed multipart range body")
    expected = set(ranges)
    result = {}
    for part in message.iter_parts():
        match = CONTENT_RANGE.fullmatch(part.get("Content-Range", ""))
        if not match:
            raise RangeNotSupported("Multipart part lacks a valid Content-Range")
        start, inclusive_end, total = map(int, match.groups())
        span = (start, inclusive_end+1)
        if total != total_bytes:
            raise RemoteArchiveChanged("Multipart total size differs from indexed ZIP")
        if span not in expected or span in result or part.defects:
            raise RangeNotSupported(f"Unexpected or duplicate multipart range: {span}")
        value = part.get_payload(decode=True)
        if not isinstance(value, bytes) or len(value) != span[1]-span[0]:
            raise RangeNotSupported("Multipart decoded payload size mismatch")
        result[span] = value
    if set(result) != expected:
        raise RangeNotSupported("Multipart response omitted requested ranges")
    return result


def plan_member_groups(items, maximum_bytes=8*1024*1024, gap_bytes=512*1024):
    """Merge nearby selected member spans; do not decompress intervening data."""
    groups = []
    for item in sorted(items, key=lambda value: value[2]["header_offset"]):
        row = item[2]
        start, end = row["header_offset"], row["end_offset"]
        if (groups and start-groups[-1]["end"] <= gap_bytes
                and end-groups[-1]["start"] <= maximum_bytes):
            groups[-1]["end"] = end
            groups[-1]["items"].append(item)
        else:
            groups.append({"start": start, "end": end, "items": [item]})
    return groups


def plan_range_batches(groups, maximum_bytes=8*1024*1024, maximum_ranges=32):
    batches = []
    for group in groups:
        span_size = group["end"]-group["start"]
        if (batches and len(batches[-1]) < maximum_ranges
                and sum(value["end"]-value["start"] for value in batches[-1])+span_size <= maximum_bytes):
            batches[-1].append(group)
        else:
            batches.append([group])
    return batches


def transfer_plan(items, groups, batches):
    compressed = sum(info.compress_size for _, info, _ in items)
    selected_spans = sum(row["end_offset"]-row["header_offset"] for _, _, row in items)
    range_bytes = sum(group["end"]-group["start"] for group in groups)
    return {"selected_file_count": len(items), "selected_compressed_bytes": compressed,
            "selected_member_span_bytes": selected_spans, "range_payload_bytes": range_bytes,
            "extra_unselected_gap_bytes": range_bytes-selected_spans,
            "selected_header_descriptor_bytes": selected_spans-compressed,
            "merged_range_count": len(groups), "multipart_batch_count": len(batches),
            "estimated_requests_if_multipart": len(batches),
            "estimated_requests_if_merged": len(groups),
            "unselected_members_decompressed": 0}


def archive_inventory(reader, archive, output):
    """Persist the complete central directory before fetching any image."""
    infos = archive.infolist()
    ordered = sorted(infos, key=lambda info: info.header_offset)
    end_offsets = {info.header_offset: (ordered[i+1].header_offset
                   if i+1 < len(ordered) else archive.start_dir)
                   for i, info in enumerate(ordered)}
    entries = []
    by_key = {}
    for info in infos:
        row = {"member": info.filename, "bytes": info.file_size,
               "compressed_bytes": info.compress_size, "compression": info.compress_type,
               "crc32": f"{info.CRC:08x}", "header_offset": info.header_offset,
               "end_offset": end_offsets[info.header_offset], "flags": info.flag_bits}
        if not info.is_dir() and "__MACOSX" not in info.filename and not Path(info.filename).name.startswith("."):
            timestamp = re.search(r"(\d+(?:\.\d+)?)$", Path(info.filename).stem)
            if timestamp:
                key = f"{float(timestamp.group(1)):.6f}"
                row["timestamp"] = key
                if key in by_key:
                    raise ValueError(f"Duplicate timestamp in remote ZIP: {key}")
                by_key[key] = (info, row)
        entries.append(row)
    value = {**reader.source_metadata(), "entry_count": len(infos),
             "timestamp_count": len(by_key), "entries": entries}
    atomic_json(output, value)
    reader.finish_metadata()
    return value, by_key


def choose_frames(video_dir, inventories, reference_count, candidate_count):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    # Reuse the approved experiment's exact implementation rather than silently
    # substituting a different geometric sampling algorithm in the downloader.
    import numpy as np
    from src.scenefun_dataset import read_poses, farthest_indices, frame_key
    pose_path = video_dir / "hires_poses.traj"
    intrinsics_path = video_dir / "hires_wide_intrinsics.zip"
    poses = read_poses(pose_path)
    with zipfile.ZipFile(intrinsics_path) as cameras:
        intrinsics = {frame_key(name) for name in cameras.namelist()
                      if name.endswith(".pincam") and "__MACOSX" not in name}
    common = sorted(set(poses) & intrinsics & set(inventories["hires_depth"])
                    & set(inventories["hires_wide"]), key=float)
    if len(common) < 16:
        raise ValueError(f"Only {len(common)} exact RGB/depth/K/pose timestamps")
    reference_indices = farthest_indices(np.asarray([poses[key] for key in common]),
                                         min(reference_count, len(common)))
    references = [common[index] for index in reference_indices]
    candidate_indices = farthest_indices(np.asarray([poses[key] for key in references]),
                                         min(candidate_count, len(references)))
    candidates = [references[index] for index in candidate_indices]
    return {"algorithm": "src.scenefun_dataset.farthest_indices; position+orientation",
            "reference_frame_ids": references, "candidate_frame_ids": candidates,
            "candidate_reference_indices": candidate_indices,
            "exact_correspondence_count": len(common),
            "pose_count": len(poses), "intrinsics_count": len(intrinsics),
            "selection_input_hashes": {"hires_poses.traj": sha256_file(pose_path),
                                       "hires_wide_intrinsics.zip": sha256_file(intrinsics_path)}}


def verify_local(path, info):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != info.file_size:
        return None
    digest = hashlib.sha256()
    crc = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
            crc = zlib.crc32(block, crc)
    if crc & 0xffffffff != info.CRC:
        return None
    return digest.hexdigest()


def fetch_member(video_dir, asset, key, reader, archive, info, index_row, prefetched=False):
    directory = video_dir / "selected" / asset
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(info.filename).name
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {path}")
    digest = verify_local(path, info)
    reused = digest is not None
    if not reused:
        if not prefetched:
            reader.prefetch_member(info.header_offset, index_row["end_offset"])
        try:
            payload = archive.read(info)  # ZipFile checks decompression and CRC.
        finally:
            if not prefetched:
                reader.release_member()
        if len(payload) != info.file_size or zlib.crc32(payload) & 0xffffffff != info.CRC:
            raise zipfile.BadZipFile(f"Member CRC/size mismatch: {info.filename}")
        temporary = path.with_name(path.name + ".part")
        if temporary.is_symlink():
            raise ValueError(f"Refusing to write a symlink: {temporary}")
        temporary.write_bytes(payload)
        temporary.replace(path)
        digest = hashlib.sha256(payload).hexdigest()
    return {"asset": asset, "timestamp": key, "path": str(path.relative_to(video_dir)),
            "member": info.filename, "sha256": digest, "crc32": f"{info.CRC:08x}",
            "bytes": info.file_size, "compressed_bytes": info.compress_size,
            "source_url": reader.url, "source_total_bytes": reader.total_bytes,
            "source_etag": reader.etag, "reused_verified_file": reused}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="Verify Range support and save ZIP indexes; no image downloads")
    mode.add_argument("--frames-only", action="store_true", help="Fetch only selected RGB/depth frames, never full ZIPs")
    mode.add_argument("--plan-only", action="store_true", help="Save selection and transfer estimates, without image downloads")
    parser.add_argument("--visit-id", default="420673")
    parser.add_argument("--video-id", default="42445198")
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/scenefun3d")
    parser.add_argument("--reference-count", type=int, default=128)
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--min-delay", type=float, default=.25)
    parser.add_argument("--range-mode", choices=["auto", "multipart", "merged", "single"], default="auto")
    parser.add_argument("--batch-mib", type=float, default=8,
                        help="Maximum compressed range bytes per batch (one oversized member stays intact)")
    parser.add_argument("--batch-ranges", type=int, default=32)
    parser.add_argument("--merge-gap-kib", type=float, default=512)
    args = parser.parse_args()
    if (not (16 <= args.candidate_count <= args.reference_count) or args.retries < 1
            or args.batch_mib <= 0 or args.batch_ranges < 1 or args.merge_gap_kib < 0):
        parser.error("Require 16 <= candidate-count <= reference-count and retries >= 1")
    video_dir = (args.video_dir or args.data_root/args.visit_id/args.video_id).resolve()
    video_dir.mkdir(parents=True, exist_ok=True)
    cache_root = video_dir / "remote_zip_metadata"
    manifest_path = video_dir / "selected_frames_manifest.json"
    readers, archives, indexes, inventories = {}, {}, {}, {}
    with ExitStack() as stack:
        for asset in ASSETS:
            url = f"{BASE}/{args.visit_id}/{args.video_id}/{asset}.zip"
            reader = stack.enter_context(RemoteRangeReader(url, cache_root/asset,
                        retries=args.retries, min_delay=args.min_delay))
            archive = stack.enter_context(zipfile.ZipFile(reader))
            index_path = cache_root / f"{asset}_archive_index.json"
            index, inventory = archive_inventory(reader, archive, index_path)
            readers[asset], archives[asset] = reader, archive
            indexes[asset], inventories[asset] = index, inventory
            event("archive_index_saved", asset=asset, total_bytes=reader.total_bytes,
                  entry_count=index["entry_count"], timestamp_count=len(inventory), path=str(index_path))
        if args.probe:
            event("probe_complete", archives={asset: {k: value for k, value in indexes[asset].items()
                  if k != "entries"} for asset in ASSETS})
            return
        selection = choose_frames(video_dir, inventories, args.reference_count, args.candidate_count)
        previous = {}
        if manifest_path.exists():
            try:
                previous = json.loads(manifest_path.read_text())
            except (OSError, ValueError):
                pass
        manifest = {"schema_version": 1, "visit_id": args.visit_id, "video_id": args.video_id,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "complete": False,
                    "transfer_mode": "HTTP multipart ranges / bounded merged fallback / selected ZIP members / CRC verified",
                    **selection, "archives": {asset: {key: value for key, value in index.items()
                     if key != "entries"} for asset, index in indexes.items()}, "files": [],
                    "transfer_plan": {}, "transfer_batches": [],
                    "previous_transfer_batches": previous.get("previous_transfer_batches", [])
                        + previous.get("transfer_batches", []),
                    "unselected_members_decompressed": 0}
        maximum_bytes = int(args.batch_mib*1024*1024)
        gap_bytes = int(args.merge_gap_kib*1024)
        remaining, completed = {}, {}
        for asset, frame_ids in (("hires_depth", selection["reference_frame_ids"]),
                                 ("hires_wide", selection["candidate_frame_ids"])):
            items = [(key, *inventories[asset][key]) for key in frame_ids]
            pending = []
            for key, info, row in items:
                path = video_dir/"selected"/asset/Path(info.filename).name
                if verify_local(path, info) is None:
                    pending.append((key, info, row))
                else:
                    manifest["files"].append(fetch_member(video_dir, asset, key,
                        readers[asset], archives[asset], info, row))
            def make_groups(values):
                if args.range_mode == "single":
                    return [{"start": row["header_offset"], "end": row["end_offset"],
                             "items": [(key, info, row)]} for key, info, row in values]
                return plan_member_groups(values, maximum_bytes, gap_bytes)
            groups = make_groups(pending)
            batches = plan_range_batches(groups, maximum_bytes, args.batch_ranges)
            full_groups = make_groups(items)
            full_batches = plan_range_batches(full_groups, maximum_bytes, args.batch_ranges)
            plan = transfer_plan(items, full_groups, full_batches)
            plan["remaining"] = transfer_plan(pending, groups, batches)
            plan.update(maximum_batch_bytes=maximum_bytes, maximum_batch_ranges=args.batch_ranges,
                        maximum_merged_gap_bytes=gap_bytes, requested_mode=args.range_mode)
            manifest["transfer_plan"][asset] = plan
            remaining[asset] = batches if args.range_mode in ("auto", "multipart") else [[group] for group in groups]
            completed[asset] = len(items)-len(pending)
            event("transfer_plan", asset=asset, **plan)
        atomic_json(manifest_path, manifest)
        event("selection_saved", reference_frames=len(selection["reference_frame_ids"]),
              candidate_frames=len(selection["candidate_frame_ids"]),
              exact_correspondences=selection["exact_correspondence_count"], path=str(manifest_path))
        if args.plan_only:
            return
        for asset in ASSETS:
            reader, archive = readers[asset], archives[asset]
            use_multipart = args.range_mode in ("auto", "multipart")
            def consume(groups, values, mode, before_bytes, before_requests):
                items = [item for group in groups for item in group["items"]]
                plan = transfer_plan(items, groups, [groups])
                manifest["transfer_batches"].append({"asset": asset, "mode": mode,
                    "ranges": [[group["start"], group["end"]-1] for group in groups],
                    **plan, "actual_body_bytes": reader.transferred_bytes-before_bytes,
                    "mime_overhead_bytes": max(0, reader.transferred_bytes-before_bytes-plan["range_payload_bytes"]),
                    "http_attempts": reader.request_count-before_requests})
                for group in groups:
                    reader._transient = (group["start"], values[(group["start"], group["end"])])
                    try:
                        for key, info, row in group["items"]:
                            record = fetch_member(video_dir, asset, key, reader, archive, info, row, prefetched=True)
                            manifest["files"].append(record)
                            completed[asset] += 1
                            manifest["archives"][asset].update(reader.source_metadata())
                            atomic_json(manifest_path, manifest)
                            event("frame_ready", asset=asset, frame=completed[asset],
                                  frame_count=manifest["transfer_plan"][asset]["selected_file_count"],
                                  timestamp=key, bytes=record["bytes"], reused=record["reused_verified_file"])
                    finally:
                        reader.release_member()
            for batch in remaining[asset]:
                before_bytes, before_requests = reader.transferred_bytes, reader.request_count
                if use_multipart and len(batch) > 1:
                    try:
                        values = reader.fetch_ranges([(group["start"], group["end"]) for group in batch])
                        manifest["archives"][asset]["multipart_supported"] = True
                        consume(batch, values, "multipart", before_bytes, before_requests)
                        continue
                    except RangeNotSupported as error:
                        use_multipart = False
                        manifest["archives"][asset]["multipart_supported"] = False
                        manifest["transfer_batches"].append({"asset": asset,
                            "mode": "multipart_rejected", "reason": str(error),
                            "actual_body_bytes": reader.transferred_bytes-before_bytes,
                            "http_attempts": reader.request_count-before_requests})
                        atomic_json(manifest_path, manifest)
                        event("multipart_fallback", asset=asset, reason=str(error))
                for group in batch:
                    before_bytes, before_requests = reader.transferred_bytes, reader.request_count
                    values = reader.fetch_ranges([(group["start"], group["end"])], multipart=False)
                    consume([group], values, "merged" if len(group["items"]) > 1 else "single",
                            before_bytes, before_requests)
        manifest["complete"] = True
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(manifest_path, manifest)
        event("selected_frames_complete", files=len(manifest["files"]),
              extracted_bytes=sum(row["bytes"] for row in manifest["files"]),
              path=str(manifest_path))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        event("stopped", error_type=type(error).__name__, reason=str(error))
        raise

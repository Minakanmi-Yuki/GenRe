"""Parallel HTTP-Range streaming extractor for lightweight GraspNet-1B ``scenes.tar``.

Streams ``scenes.tar`` directly through ``tarfile.open(..., mode="r|")`` backed by
concurrent ordered HTTP ``Range`` workers, keeping only non-RGB scene observations
(``depth/``, ``label/``, ``meta/``, ``annotations/``, calibration/poses, and metadata).
"""

from __future__ import annotations

import contextlib
import os
import re
import tarfile
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:  # pragma: no cover - optional fallback when requests is absent
    requests = None  # type: ignore[assignment]

from genre.core.paths import GRASPNET1B_CAMERAS, normalize_camera

DEFAULT_GRASPNET_SCENES_REPO = "DravenALG/GraspNet-1Billion"
DEFAULT_GRASPNET_SCENES_FILENAME = "scenes.tar"
DEFAULT_GRASPNET_MODELS_FILENAME = "models.tar"
SCENE_MEMBER_RE = re.compile(r"^(?:\./)?scenes/scene_(\d{4})(?:/(.*))?$")
MODEL_MEMBER_RE = re.compile(r"^(?:\./)?models/(\d{3})/([^/]+)$")


@dataclass(frozen=True)
class StreamOptions:
    """Low-level HTTP streaming parameters for :class:`ParallelRangeHTTPStream`."""

    workers: int = 8
    chunk_bytes: int = 16 * 1024 * 1024
    prefetch_chunks: int | None = None
    token: str | None = None
    chunk_log_bytes: int = 2 * 1024**3
    max_retries: int = 20
    timeout: int = 45
    max_bytes: int | None = None
    quiet: bool = False


def resolve_graspnet_scenes_url(
    url: str | None = None,
    *,
    repo_id: str | None = None,
    filename: str = DEFAULT_GRASPNET_SCENES_FILENAME,
) -> str:
    """Resolve the GraspNet-1B ``scenes.tar`` URL, honoring ``HF_ENDPOINT`` mirrors."""
    if url:
        return url
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    repo = (repo_id or DEFAULT_GRASPNET_SCENES_REPO).strip("/")
    fname = filename.lstrip("/")
    return f"{endpoint}/datasets/{repo}/resolve/main/{fname}"


def normalize_camera_set(camera: str) -> set[str]:
    """Normalize GraspNet-1B camera selector (`realsense`/`kinect`/`both`/`all` or aliases)."""
    tok = camera.strip().lower()
    if tok in ("both", "all"):
        return set(GRASPNET1B_CAMERAS)
    cams: set[str] = set()
    for piece in tok.split(","):
        clean = piece.strip()
        if not clean:
            continue
        if clean in ("both", "all"):
            return set(GRASPNET1B_CAMERAS)
        cam = normalize_camera(clean)
        if cam not in GRASPNET1B_CAMERAS:
            raise ValueError(
                f"GraspNet-1B does not support camera {piece!r}; "
                f"expected realsense, kinect, or both."
            )
        cams.add(cam)
    if not cams:
        raise ValueError(
            f"Unsupported camera selector {camera!r}; expected realsense, kinect, or both."
        )
    return cams


def should_extract_scene_member(
    name: str,
    *,
    cameras: set[str],
    min_scene: int = 0,
    max_scene: int = 189,
    include_rgb: bool = False,
) -> tuple[bool, int | None, str]:
    """Decide whether a tar member from ``scenes.tar`` should be extracted."""
    clean = name.lstrip("./")
    match = SCENE_MEMBER_RE.match(clean)
    if not match:
        return False, None, clean
    sid = int(match.group(1))
    rest = match.group(2) or ""
    if not rest or sid < min_scene or sid > max_scene:
        return False, sid, clean
    if "/" not in rest:
        return True, sid, clean
    parts = rest.split("/")
    keep = parts[0] in cameras and (include_rgb or len(parts) < 2 or parts[1] != "rgb")
    return keep, sid, clean


def should_extract_model_member(
    name: str,
    *,
    include_textured: bool = False,
) -> tuple[bool, int | None, str]:
    """Decide whether a tar member from ``models.tar`` should be extracted."""
    clean = name.lstrip("./")
    match = MODEL_MEMBER_RE.match(clean)
    if not match:
        return False, None, clean
    oid = int(match.group(1))
    filename = match.group(2)
    keep = include_textured or filename == "nontextured.ply"
    return keep, oid, clean


def _build_requests_session(pool_size: int) -> Any:
    if requests is None:
        return None
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


class ParallelRangeHTTPStream:
    """Sequential file-like reader backed by concurrent ordered HTTP ``Range`` prefetching."""

    def __init__(self, url: str, options: StreamOptions | None = None) -> None:
        opts = options or StreamOptions()
        self.origin_url = url
        self.workers = max(1, int(opts.workers))
        self.chunk_bytes = max(1024, int(opts.chunk_bytes))
        self.prefetch_chunks = max(self.workers, int(opts.prefetch_chunks or (self.workers + 8)))
        self.token = opts.token
        self.chunk_log_bytes = max(1, int(opts.chunk_log_bytes))
        self.max_retries = max(1, int(opts.max_retries))
        self.timeout = max(1, int(opts.timeout))
        self.quiet = bool(opts.quiet)

        self._url_lock = threading.Lock()
        self._session = _build_requests_session(self.workers + 8)
        self.cdn_url, full_size = self._resolve_cdn()
        self.total_size = (
            min(full_size, int(opts.max_bytes)) if opts.max_bytes is not None else full_size
        )
        self.num_chunks = (self.total_size + self.chunk_bytes - 1) // self.chunk_bytes

        self.pos = 0
        self.started_at = time.monotonic()
        self._next_log = self.chunk_log_bytes
        self.extracted_files = 0
        self.extracted_bytes = 0
        self.skipped_files = 0

        self._executor = ThreadPoolExecutor(max_workers=self.workers)
        self._queue: deque[tuple[int, Future[bytes]]] = deque()
        self._next_submit = 0
        self._cur_buf: memoryview | None = None
        self._cur_off = 0
        self._closed = False
        self._fill_prefetch()

    def _origin_headers(self) -> dict[str, str]:
        hdrs = {"User-Agent": "genre-graspnet-streamer/2.0"}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        return hdrs

    def _resolve_cdn(self) -> tuple[str, int]:
        if self._session is not None:
            resp = self._session.head(
                self.origin_url,
                headers=self._origin_headers(),
                allow_redirects=True,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            cl = resp.headers.get("Content-Length")
            if not cl:
                raise RuntimeError(f"Missing Content-Length from HEAD {self.origin_url}")
            return str(resp.url), int(cl)
        req = urllib.request.Request(self.origin_url, headers=self._origin_headers(), method="HEAD")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if not cl:
                raise RuntimeError(f"Missing Content-Length from HEAD {self.origin_url}")
            return str(resp.geturl()), int(cl)

    def _refresh_cdn_url(self, failed_url: str) -> str:
        with self._url_lock:
            if self.cdn_url == failed_url:
                self.cdn_url, _ = self._resolve_cdn()
            return self.cdn_url

    def _download_range(self, url: str, start: int, end: int) -> bytes:
        hdrs = {
            "User-Agent": "genre-graspnet-streamer/2.0",
            "Range": f"bytes={start}-{end}",
        }
        if self.token and url == self.origin_url:
            hdrs["Authorization"] = f"Bearer {self.token}"
        if self._session is not None:
            resp = self._session.get(url, headers=hdrs, timeout=self.timeout)
            if resp.status_code in (401, 403):
                self._refresh_cdn_url(url)
                raise RuntimeError(f"HTTP {resp.status_code} (refreshed CDN URL)")
            resp.raise_for_status()
            return bytes(resp.content)
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return bytes(resp.read())

    def _fetch_chunk(self, chunk_idx: int) -> bytes:
        start = chunk_idx * self.chunk_bytes
        end = min(start + self.chunk_bytes, self.total_size) - 1
        expected = end - start + 1
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            with self._url_lock:
                url = self.cdn_url
            try:
                data = self._download_range(url, start, end)
                if len(data) != expected:
                    raise OSError(f"Short chunk {chunk_idx}: got {len(data)} != {expected}")
                return data
            except Exception as exc:
                last_err = exc
                if attempt % 3 == 0:
                    with contextlib.suppress(Exception):
                        self._refresh_cdn_url(url)
                time.sleep(min(15.0, 0.25 * attempt))
        raise RuntimeError(
            f"Failed chunk {chunk_idx} ({start}-{end}) after {self.max_retries} attempts: "
            f"{last_err}"
        )

    def _fill_prefetch(self) -> None:
        while (
            not self._closed
            and self._next_submit < self.num_chunks
            and len(self._queue) < self.prefetch_chunks
        ):
            idx = self._next_submit
            self._next_submit += 1
            self._queue.append((idx, self._executor.submit(self._fetch_chunk, idx)))

    def _advance_chunk(self) -> bool:
        if not self._queue:
            return False
        _, fut = self._queue.popleft()
        self._fill_prefetch()
        self._cur_buf = memoryview(fut.result())
        self._cur_off = 0
        return True

    def _read_bounded(self, size: int) -> bytes:
        out_parts: list[bytes] = []
        remaining = size
        while remaining > 0 and self.pos < self.total_size:
            if (self._cur_buf is None or self._cur_off >= len(self._cur_buf)) and not (
                self._advance_chunk()
            ):
                break
            assert self._cur_buf is not None
            take = min(remaining, len(self._cur_buf) - self._cur_off)
            out_parts.append(self._cur_buf[self._cur_off : self._cur_off + take].tobytes())
            self._cur_off += take
            self.pos += take
            remaining -= take
            if self._cur_off >= len(self._cur_buf):
                self._cur_buf = None
        return out_parts[0] if len(out_parts) == 1 else b"".join(out_parts)

    def read(self, size: int = -1) -> bytes:
        """Read up to ``size`` bytes (or the current prefetched chunk if ``size < 0``)."""
        if self._closed or self.pos >= self.total_size or size == 0:
            return b""
        if size > 0:
            data = self._read_bounded(size)
            self._maybe_log()
            return data
        if (self._cur_buf is None or self._cur_off >= len(self._cur_buf)) and not (
            self._advance_chunk()
        ):
            return b""
        assert self._cur_buf is not None
        data = self._cur_buf[self._cur_off :].tobytes()
        self.pos += len(data)
        self._cur_buf = None
        self._cur_off = 0
        self._maybe_log()
        return data

    def _maybe_log(self) -> None:
        if self.quiet or self.pos < self._next_log:
            return
        elapsed = max(time.monotonic() - self.started_at, 1e-6)
        mbps = (self.pos / 1e6) / elapsed
        print(
            f"[graspnet-stream] read={self.pos / 1e9:.2f}GB/{self.total_size / 1e9:.2f}GB "
            f"({mbps:.1f} MB/s) | extracted={self.extracted_files:,} files "
            f"({self.extracted_bytes / 1e9:.2f}GB) | skipped={self.skipped_files:,}",
            flush=True,
        )
        self._next_log = ((self.pos // self.chunk_log_bytes) + 1) * self.chunk_log_bytes

    def close(self) -> None:
        """Cancel pending range fetches and release HTTP resources."""
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._session is not None:
            self._session.close()


def verify_graspnet_scenes(
    dest: Path,
    *,
    cameras: set[str],
    min_scene: int = 0,
    max_scene: int = 189,
    frames_per_scene: int = 256,
    include_rgb: bool = False,
) -> dict[str, int]:
    """Verify extracted GraspNet-1B scene completeness by file counts and presence."""
    scenes_root = Path(dest) / "scenes"
    required_dirs = [("depth", "*.png"), ("label", "*.png"), ("meta", "*.mat")]
    required_dirs.append(("annotations", "*.xml"))
    if include_rgb:
        required_dirs.append(("rgb", "*.png"))
    required_files = ("camK.npy", "camera_poses.npy", "cam0_wrt_table.npy")
    counts: dict[str, int] = {}
    for cam in sorted(cameras):
        ok = 0
        for sid in range(min_scene, max_scene + 1):
            sd = scenes_root / f"scene_{sid:04d}" / cam
            dirs_ok = all(
                (sd / sub).is_dir() and len(list((sd / sub).glob(pat))) == frames_per_scene
                for sub, pat in required_dirs
            )
            files_ok = all((sd / name).is_file() for name in required_files)
            if dirs_ok and files_ok:
                ok += 1
        counts[cam] = ok
    return counts


def _extract_tar_member(
    tf: tarfile.TarFile,
    member: tarfile.TarInfo,
    dest_path: Path,
    rel: str,
) -> None:
    target = (dest_path / rel).resolve()
    if not target.is_relative_to(dest_path):
        raise ValueError(f"Blocked path traversal in tar member: {member.name!r}")
    if target.is_file() and target.stat().st_size == int(member.size):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    src_fh = tf.extractfile(member)
    if src_fh is None:
        return
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with src_fh, tmp.open("wb") as out_fh:
            while buf := src_fh.read(1024 * 1024):
                out_fh.write(buf)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _stream_members(
    stream: ParallelRangeHTTPStream,
    dest_path: Path,
    *,
    cameras: set[str],
    scene_range: tuple[int, int],
    include_rgb: bool,
    dry_run: bool,
) -> set[int]:
    min_scene, max_scene = scene_range
    seen_scenes: set[int] = set()
    with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as tf:
        for member in tf:
            if not member.isfile():
                continue
            keep, sid, rel = should_extract_scene_member(
                member.name,
                cameras=cameras,
                min_scene=min_scene,
                max_scene=max_scene,
                include_rgb=include_rgb,
            )
            if not keep:
                stream.skipped_files += 1
                continue
            if sid is not None:
                seen_scenes.add(sid)
            if not dry_run:
                _extract_tar_member(tf, member, dest_path, rel)
            stream.extracted_files += 1
            stream.extracted_bytes += int(member.size)
    return seen_scenes


def stream_graspnet_scenes(
    dest: Path | str,
    *,
    camera: str = "realsense",
    scene_range: tuple[int, int] = (0, 189),
    include_rgb: bool = False,
    url: str | None = None,
    repo_id: str | None = None,
    dry_run: bool = False,
    options: StreamOptions | None = None,
) -> dict[str, Any]:
    """Stream-extract selected GraspNet-1B scenes into ``dest`` without storing ``scenes.tar``."""
    opts = options or StreamOptions()
    min_scene, max_scene = int(scene_range[0]), int(scene_range[1])
    cameras = normalize_camera_set(camera)
    resolved_url = resolve_graspnet_scenes_url(url=url, repo_id=repo_id)
    dest_path = Path(dest).resolve()
    if not dry_run:
        dest_path.mkdir(parents=True, exist_ok=True)
    if not opts.quiet:
        print(
            f"[graspnet-stream] url={resolved_url} | workers={opts.workers} "
            f"chunk={opts.chunk_bytes / (1024**2):.1f}MiB | cameras={sorted(cameras)} "
            f"scenes={min_scene}..{max_scene} include_rgb={include_rgb} -> {dest_path}",
            flush=True,
        )

    stream = ParallelRangeHTTPStream(resolved_url, options=opts)
    t0 = time.monotonic()
    try:
        seen_scenes = _stream_members(
            stream,
            dest_path,
            cameras=cameras,
            scene_range=(min_scene, max_scene),
            include_rgb=include_rgb,
            dry_run=dry_run,
        )
    except tarfile.ReadError:
        if opts.max_bytes is None:
            raise
        seen_scenes = set()
    finally:
        stream.close()

    elapsed = max(time.monotonic() - t0, 1e-6)
    verified = (
        {}
        if (dry_run or opts.max_bytes is not None)
        else verify_graspnet_scenes(
            dest_path,
            cameras=cameras,
            min_scene=min_scene,
            max_scene=max_scene,
            include_rgb=include_rgb,
        )
    )
    if (
        not dry_run
        and opts.max_bytes is None
        and max_scene >= min_scene
        and sum(verified.values()) == 0
    ):
        raise RuntimeError(
            f"GraspNet-1B raw stream extracted zero complete scenes for {sorted(cameras)} "
            f"in range [{min_scene}, {max_scene}]."
        )
    report: dict[str, Any] = {
        "dest": str(dest_path),
        "cameras": sorted(cameras),
        "scene_range": [min_scene, max_scene],
        "include_rgb": bool(include_rgb),
        "dry_run": bool(dry_run),
        "elapsed_sec": round(elapsed, 2),
        "bytes_read": int(stream.pos),
        "total_size": int(stream.total_size),
        "avg_mbps": round((stream.pos / 1e6) / elapsed, 2),
        "scenes_seen": len(seen_scenes),
        "extracted_files": int(stream.extracted_files),
        "extracted_bytes": int(stream.extracted_bytes),
        "skipped_files": int(stream.skipped_files),
        "verified_complete_scenes": verified,
    }
    if not opts.quiet:
        print(
            f"[graspnet-stream] done in {report['elapsed_sec']}s ({report['avg_mbps']} MB/s) | "
            f"scenes={report['scenes_seen']} | extracted={report['extracted_files']:,} files "
            f"({report['extracted_bytes'] / 1e9:.2f}GB) | verified={verified}",
            flush=True,
        )
    return report


def verify_graspnet_models(dest: Path, *, expected_count: int = 88) -> dict[str, int]:
    """Verify extracted GraspNet-1B object CAD ``nontextured.ply`` files by presence and size."""
    models_root = Path(dest) / "models"
    present = sum(
        1
        for oid in range(int(expected_count))
        if (p := models_root / f"{oid:03d}" / "nontextured.ply").is_file() and p.stat().st_size > 0
    )
    return {"models_present": present, "expected": int(expected_count)}


def _stream_model_members(
    stream: ParallelRangeHTTPStream,
    dest_path: Path,
    *,
    include_textured: bool,
    dry_run: bool,
) -> set[int]:
    seen_models: set[int] = set()
    with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as tf:
        for member in tf:
            if not member.isfile():
                continue
            keep, oid, rel = should_extract_model_member(
                member.name, include_textured=include_textured
            )
            if not keep:
                stream.skipped_files += 1
                continue
            if oid is not None:
                seen_models.add(oid)
            if not dry_run:
                _extract_tar_member(tf, member, dest_path, rel)
            stream.extracted_files += 1
            stream.extracted_bytes += int(member.size)
    return seen_models


def stream_graspnet_models(
    dest: Path | str,
    *,
    include_textured: bool = False,
    url: str | None = None,
    repo_id: str | None = None,
    dry_run: bool = False,
    options: StreamOptions | None = None,
) -> dict[str, Any]:
    """Stream-extract GraspNet-1B ``nontextured.ply`` meshes without storing ``models.tar``."""
    opts = options or StreamOptions()
    resolved_url = resolve_graspnet_scenes_url(
        url=url, repo_id=repo_id, filename=DEFAULT_GRASPNET_MODELS_FILENAME
    )
    dest_path = Path(dest).resolve()
    if not dry_run:
        dest_path.mkdir(parents=True, exist_ok=True)
    if not opts.quiet:
        print(
            f"[graspnet-models] url={resolved_url} | workers={opts.workers} "
            f"include_textured={include_textured} -> {dest_path}",
            flush=True,
        )

    stream = ParallelRangeHTTPStream(resolved_url, options=opts)
    t0 = time.monotonic()
    try:
        seen_models = _stream_model_members(
            stream, dest_path, include_textured=include_textured, dry_run=dry_run
        )
    except tarfile.ReadError:
        if opts.max_bytes is None:
            raise
        seen_models = set()
    finally:
        stream.close()

    elapsed = max(time.monotonic() - t0, 1e-6)
    verified = {} if (dry_run or opts.max_bytes is not None) else verify_graspnet_models(dest_path)
    if not dry_run and opts.max_bytes is None and verified.get("models_present", 0) == 0:
        raise RuntimeError(
            f"GraspNet-1B model stream extracted zero CAD meshes into {dest_path / 'models'}."
        )
    report: dict[str, Any] = {
        "dest": str(dest_path),
        "include_textured": bool(include_textured),
        "dry_run": bool(dry_run),
        "elapsed_sec": round(elapsed, 2),
        "bytes_read": int(stream.pos),
        "total_size": int(stream.total_size),
        "avg_mbps": round((stream.pos / 1e6) / elapsed, 2),
        "models_seen": len(seen_models),
        "extracted_files": int(stream.extracted_files),
        "extracted_bytes": int(stream.extracted_bytes),
        "skipped_files": int(stream.skipped_files),
        "verified_models": verified,
    }
    if not opts.quiet:
        print(
            f"[graspnet-models] done in {report['elapsed_sec']}s ({report['avg_mbps']} MB/s) | "
            f"models={report['models_seen']} | extracted={report['extracted_files']:,} files "
            f"({report['extracted_bytes'] / 1e9:.2f}GB) | verified={verified}",
            flush=True,
        )
    return report

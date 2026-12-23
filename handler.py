"""CUDA-only ABR HLS encoder for RunPod Serverless (BYO-RunPod).

One public image serves every uploader: all URLs, buckets and secrets arrive
per job in ``event["input"]``; only the webhook settings may fall back to the
endpoint template env (``WEBHOOK_URL`` / ``WEBHOOK_SECRET``).

Pipeline: download the source, stream-copy it into 5-minute ``part_XXX.mp4``
chunks, then encode each chunk to byte-range HLS (one ``.ts`` per resolution
per chunk, AES-128). Each chunk's ``.ts`` files are uploaded to R2 and deleted
from ``/tmp`` immediately; the temporary playlists are kept in memory and
stitched into ``{res}.m3u8`` at the end.

The AES-128 key is written to a short-lived file for FFmpeg and wiped in
``finally``. It is never logged or returned in the webhook payload.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import boto3
import requests

DEFAULT_RESOLUTIONS = ["1080p", "720p", "480p", "360p", "270p"]
TMP_ROOT = Path("/tmp")
WORKDIR_PREFIX = "encode-"
SECRET_FIELDS = ("aes_key_hex", "content_key_hex", "r2_access_key", "r2_secret_key", "webhook_secret")
SENSITIVE_FILE_NAMES = {"content.key", "key_info"}
CHUNK_SECONDS = 300
HLS_SEGMENT_SECONDS = 10
BYTERANGE_RE = re.compile(r"^(\d+)(?:@(\d+))?$")

RENDITIONS: dict[str, dict[str, Any]] = {
    "1080p": {"width": 1920, "height": 1080, "bitrate": "5000k", "bandwidth": 5_500_000},
    "720p": {"width": 1280, "height": 720, "bitrate": "2800k", "bandwidth": 3_000_000},
    "480p": {"width": 854, "height": 480, "bitrate": "1400k", "bandwidth": 1_600_000},
    "360p": {"width": 640, "height": 360, "bitrate": "800k", "bandwidth": 900_000},
    "270p": {"width": 480, "height": 270, "bitrate": "400k", "bandwidth": 500_000},
}

CONTENT_TYPES = {
    ".m3u8": "application/vnd.apple.mpegurl",
    ".ts": "video/mp2t",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".key": "application/octet-stream",
}


class JobError(Exception):
    """Raised when a job payload or encode step is invalid."""


@dataclass
class ByteRangeSegment:
    duration: float
    length: int
    offset: int
    uri: str


@dataclass
class ChunkPlaylist:
    """Parsed temporary playlist of one chunk; the chunk file itself is already deleted."""

    key_line: str
    segments: list[ByteRangeSegment] = field(default_factory=list)


def handler(event: dict[str, Any]) -> dict[str, Any]:
    job_id = str(event.get("id") or "")
    raw_input = event.get("input")
    payload = raw_input if isinstance(raw_input, dict) else event
    workdir: Path | None = None
    normalized: dict[str, Any] | None = None
    try:
        workdir = Path(tempfile.mkdtemp(prefix=WORKDIR_PREFIX, dir=TMP_ROOT))
        normalized = normalize_payload(payload)
        result = encode_and_publish(normalized, workdir, job_id)
        notify_webhook(normalized, result)
        return result
    except Exception as exc:  # noqa: BLE001 - webhook must report any failure
        failure = {
            "video_id": _safe_str(payload, "video_id"),
            "node_id": _safe_str(payload, "node_id"),
            "gpu_job_id": job_id,
            "status": "failed",
            "error": _public_error(exc),
        }
        webhook = normalized or resolve_webhook(payload)
        if webhook.get("webhook_url") and webhook.get("webhook_secret"):
            notify_webhook(webhook, failure)
        return failure
    finally:
        if workdir is not None:
            wipe_tree(workdir)
        scrub_secrets(payload)
        if normalized is not None:
            scrub_secrets(normalized)


def resolve_webhook(payload: dict[str, Any]) -> dict[str, str]:
    """Job input wins; the endpoint template env is only a fallback."""
    return {
        "webhook_url": first_text(payload, "webhook_url", "webhook_callback_url")
        or os.environ.get("WEBHOOK_URL", "").strip(),
        "webhook_secret": first_text(payload, "webhook_secret")
        or os.environ.get("WEBHOOK_SECRET", "").strip(),
    }


def scrub_secrets(payload: Any) -> None:
    if not isinstance(payload, dict):
        return
    for field_name in SECRET_FIELDS:
        if field_name in payload:
            payload[field_name] = ""
    nested = payload.get("r2")
    if isinstance(nested, dict):
        for field_name in ("access_key_id", "secret_access_key"):
            if field_name in nested:
                nested[field_name] = ""


def normalize_payload(payload: dict[str, Any], require_key: bool = True) -> dict[str, Any]:
    video_id = require_text(payload, "video_id")
    node_id = require_text(payload, "node_id")
    source_url = first_text(payload, "raw_r2_presigned_get", "source_url")
    if not source_url:
        raise JobError("missing raw video URL")

    nested = payload.get("r2") if isinstance(payload.get("r2"), dict) else {}
    endpoint = first_text(payload, "r2_endpoint") or _safe_str(nested, "endpoint")
    access_key = first_text(payload, "r2_access_key") or _safe_str(nested, "access_key_id")
    secret_key = first_text(payload, "r2_secret_key") or _safe_str(nested, "secret_access_key")
    bucket = first_text(payload, "r2_bucket") or _safe_str(nested, "bucket")
    if not endpoint or not access_key or not secret_key or not bucket:
        raise JobError("missing R2 upload credentials")

    key_hex = first_text(payload, "aes_key_hex", "content_key_hex").lower()
    if require_key and (len(key_hex) != 32 or any(ch not in "0123456789abcdef" for ch in key_hex)):
        raise JobError("aes_key_hex must be 16 bytes of hex")

    key_uri = require_text(payload, "key_uri")
    webhook = resolve_webhook(payload)
    webhook_url = webhook["webhook_url"]
    webhook_secret = webhook["webhook_secret"]
    if not webhook_url or not webhook_secret:
        raise JobError("missing webhook configuration")

    resolutions = payload.get("resolutions")
    if not isinstance(resolutions, list) or not resolutions:
        resolutions = list(DEFAULT_RESOLUTIONS)
    chosen = [str(item) for item in resolutions if str(item) in RENDITIONS]
    if not chosen:
        chosen = list(DEFAULT_RESOLUTIONS)

    prefix = first_text(payload, "output_prefix") or f"videos/{video_id}/"
    if not prefix.endswith("/"):
        prefix += "/"

    return {
        "video_id": video_id,
        "node_id": node_id,
        "source_url": source_url,
        "r2_endpoint": endpoint.rstrip("/"),
        "r2_access_key": access_key,
        "r2_secret_key": secret_key,
        "r2_bucket": bucket,
        "output_prefix": prefix,
        "resolutions": chosen,
        "aes_key_hex": key_hex,
        "key_uri": key_uri,
        "webhook_url": webhook_url,
        "webhook_secret": webhook_secret,
        "audio_bitrate": first_text(payload, "audio_bitrate") or "128k",
    }


def encode_and_publish(job: dict[str, Any], workdir: Path, job_id: str) -> dict[str, Any]:
    source = workdir / "source.mp4"
    download_source(job["source_url"], source)
    duration_sec = probe_duration(source)
    audio = probe_has_audio(source)

    output_dir = workdir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    extract_thumbnail(source, output_dir / "thumbnail.jpg")

    parts = split_source(source, workdir)
    source.unlink(missing_ok=True)

    key_path = workdir / "content.key"
    key_info = workdir / "key_info"
    write_key_material(job["aes_key_hex"], job["key_uri"], key_path, key_info)
    job["aes_key_hex"] = ""

    client = r2_client(job)
    resolutions: list[str] = job["resolutions"]
    playlists: dict[str, list[ChunkPlaylist]] = {name: [] for name in resolutions}
    for idx, part in enumerate(parts):
        for name in resolutions:
            ts_path, playlist_path = encode_chunk(part, output_dir, key_info, name, idx, job["audio_bitrate"], audio)
            playlists[name].append(parse_chunk_playlist(playlist_path, ts_path, idx))
            upload_file(client, job, ts_path)
            playlist_path.unlink(missing_ok=True)
            ts_path.unlink(missing_ok=True)
        part.unlink(missing_ok=True)

    wipe_file(key_path)
    wipe_file(key_info)

    for name in resolutions:
        write_variant_playlist(output_dir / f"{name}.m3u8", playlists[name])
    write_master_playlist(output_dir, resolutions)
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in (".m3u8", ".jpg"):
            upload_file(client, job, path)

    prefix = job["output_prefix"]
    return {
        "video_id": job["video_id"],
        "node_id": job["node_id"],
        "gpu_job_id": job_id,
        "status": "published",
        "duration_sec": duration_sec,
        "hls_master_key": f"{prefix}master.m3u8",
        "thumbnail_key": f"{prefix}thumbnail.jpg",
    }


def download_source(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    if dest.stat().st_size <= 0:
        raise JobError("downloaded video is empty")


def split_source(source: Path, workdir: Path) -> list[Path]:
    """Stream-copy the source into 5-minute ``part_XXX.mp4`` chunks without re-encoding."""
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        str(CHUNK_SECONDS),
        "-reset_timestamps",
        "1",
        "-segment_start_number",
        "0",
        str(workdir / "part_%03d.mp4"),
    ]
    run_ffmpeg(command)
    parts = sorted(path for path in workdir.glob("part_*.mp4") if path.stat().st_size > 0)
    if not parts:
        raise JobError("splitting produced no chunks")
    return parts


def write_key_material(key_hex: str, key_uri: str, key_path: Path, key_info: Path) -> None:
    key_path.write_bytes(bytes.fromhex(key_hex))
    # FFmpeg key info: URI written into the playlist, local key path, optional IV.
    key_info.write_text(f"{key_uri}\n{key_path.as_posix()}\n", encoding="utf-8")


def encode_chunk(
    part: Path,
    output_dir: Path,
    key_info: Path,
    name: str,
    idx: int,
    audio_bitrate: str,
    audio: bool,
) -> tuple[Path, Path]:
    """Encode one chunk/resolution to a single-file byte-range HLS output."""
    spec = RENDITIONS[name]
    ts_path = output_dir / f"{name}_part_{idx:03d}.ts"
    playlist_path = output_dir / f"{name}_part_{idx:03d}.m3u8"
    command = [
        "ffmpeg",
        "-y",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(part),
        "-vf",
        f"scale_cuda={spec['width']}:{spec['height']}",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p4",
        "-b:v",
        str(spec["bitrate"]),
        "-maxrate",
        str(spec["bitrate"]),
        "-bufsize",
        str(spec["bitrate"]),
        "-force_key_frames",
        f"expr:gte(t,n_forced*{HLS_SEGMENT_SECONDS})",
    ]
    if audio:
        command.extend(["-c:a", "aac", "-b:a", audio_bitrate, "-ac", "2"])
    else:
        command.append("-an")
    command.extend(
        [
            "-f",
            "hls",
            "-hls_time",
            str(HLS_SEGMENT_SECONDS),
            "-hls_playlist_type",
            "vod",
            "-hls_flags",
            "single_file",
            # Each chunk restarts its media sequence at 0, so the IV is pinned per
            # chunk; the stitched playlist repeats this IV on every #EXT-X-KEY.
            "-hls_iv",
            chunk_iv(idx),
            "-hls_key_info_file",
            str(key_info),
            "-hls_segment_filename",
            str(ts_path),
            str(playlist_path),
        ]
    )
    run_ffmpeg(command)
    if not ts_path.exists() or ts_path.stat().st_size <= 0:
        raise JobError(f"chunk {idx} {name} produced no output")
    return ts_path, playlist_path


def chunk_iv(idx: int) -> str:
    return f"{idx + 1:032x}"


def parse_chunk_playlist(playlist_path: Path, ts_path: Path, idx: int) -> ChunkPlaylist:
    """Read the temporary playlist into memory with every byte range as <length>@<offset>."""
    if not playlist_path.exists():
        raise JobError(f"missing chunk playlist {playlist_path.name}")
    file_size = ts_path.stat().st_size
    key_line = ""
    duration: float | None = None
    pending_range: tuple[int, int] | None = None
    cursor = 0
    segments: list[ByteRangeSegment] = []
    for raw in playlist_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#EXT-X-KEY:"):
            key_line = with_explicit_iv(line, idx)
        elif line.startswith("#EXTINF:"):
            duration = parse_duration(line)
        elif line.startswith("#EXT-X-BYTERANGE:"):
            pending_range = parse_byterange(line.split(":", 1)[1], cursor)
        elif line.startswith("#"):
            continue
        else:
            if duration is None:
                raise JobError(f"segment without #EXTINF in {playlist_path.name}")
            length, offset = pending_range if pending_range is not None else (file_size - cursor, cursor)
            if length <= 0 or offset + length > file_size:
                raise JobError(f"byte range outside {ts_path.name}")
            segments.append(ByteRangeSegment(duration=duration, length=length, offset=offset, uri=ts_path.name))
            cursor = offset + length
            duration = None
            pending_range = None
    if not segments:
        raise JobError(f"chunk playlist {playlist_path.name} has no segments")
    if not key_line:
        raise JobError(f"chunk playlist {playlist_path.name} is not AES-128 encrypted")
    return ChunkPlaylist(key_line=key_line, segments=segments)


def parse_duration(line: str) -> float:
    try:
        return float(line.split(":", 1)[1].split(",", 1)[0])
    except ValueError as exc:
        raise JobError("invalid #EXTINF duration") from exc


def parse_byterange(value: str, cursor: int) -> tuple[int, int]:
    match = BYTERANGE_RE.match(value.strip())
    if not match:
        raise JobError("invalid #EXT-X-BYTERANGE")
    length = int(match.group(1))
    offset = int(match.group(2)) if match.group(2) is not None else cursor
    return length, offset


def with_explicit_iv(key_line: str, idx: int) -> str:
    if "METHOD=AES-128" not in key_line:
        raise JobError("chunk playlist is not AES-128 encrypted")
    if "IV=" in key_line:
        return key_line
    return f"{key_line},IV=0x{chunk_iv(idx)}"


def write_variant_playlist(dest: Path, chunks: list[ChunkPlaylist]) -> None:
    """Stitch chunk playlists; each chunk is a separate .ts file, so a discontinuity is required."""
    if not chunks:
        raise JobError(f"no chunks for {dest.name}")
    longest = max(segment.duration for chunk in chunks for segment in chunk.segments)
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:4",
        f"#EXT-X-TARGETDURATION:{max(1, math.ceil(longest))}",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        "#EXT-X-INDEPENDENT-SEGMENTS",
    ]
    for position, chunk in enumerate(chunks):
        if position > 0:
            lines.append("#EXT-X-DISCONTINUITY")
        lines.append(chunk.key_line)
        for segment in chunk.segments:
            lines.append(f"#EXTINF:{segment.duration:.6f},")
            lines.append(f"#EXT-X-BYTERANGE:{segment.length}@{segment.offset}")
            lines.append(segment.uri)
    lines.append("#EXT-X-ENDLIST")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_master_playlist(output_dir: Path, resolutions: list[str]) -> None:
    lines = ["#EXTM3U", "#EXT-X-VERSION:4", "#EXT-X-INDEPENDENT-SEGMENTS"]
    for name in resolutions:
        spec = RENDITIONS[name]
        lines.append(
            f"#EXT-X-STREAM-INF:BANDWIDTH={spec['bandwidth']},RESOLUTION={spec['width']}x{spec['height']}"
        )
        lines.append(f"{name}.m3u8")
    (output_dir / "master.m3u8").write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_thumbnail(source: Path, dest: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-hwaccel",
        "cuda",
        "-ss",
        "1",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        "scale_cuda=640:360",
        str(dest),
    ]
    try:
        run_ffmpeg(command)
    except JobError:
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-ss",
                "1",
                "-i",
                str(source),
                "-frames:v",
                "1",
                str(dest),
            ]
        )
    if not dest.exists() or dest.stat().st_size <= 0:
        raise JobError("thumbnail extraction failed")


def r2_client(job: dict[str, Any]) -> Any:
    return boto3.client(
        "s3",
        endpoint_url=job["r2_endpoint"],
        aws_access_key_id=job["r2_access_key"],
        aws_secret_access_key=job["r2_secret_key"],
        region_name="auto",
    )


def upload_file(client: Any, job: dict[str, Any], path: Path) -> None:
    if path.suffix == ".key" or path.name in SENSITIVE_FILE_NAMES:
        raise JobError("refusing to upload key material")
    key = f"{job['output_prefix']}{path.name}"
    extra = {"ContentType": CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")}
    client.upload_file(str(path), job["r2_bucket"], key, ExtraArgs=extra)


def notify_webhook(job: dict[str, Any], payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    timestamp = str(int(time.time()))
    signature = hmac.new(
        job["webhook_secret"].encode("utf-8"),
        f"{timestamp}.{body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    headers = {
        "content-type": "application/json",
        "x-webhook-timestamp": timestamp,
        "x-webhook-signature": signature,
    }
    last_error: Exception | None = None
    for _ in range(3):
        try:
            response = requests.post(job["webhook_url"], data=body, headers=headers, timeout=30)
            if response.ok:
                return
            last_error = JobError(f"webhook status {response.status_code}")
        except requests.RequestException as exc:
            last_error = exc
        time.sleep(2)
    if last_error is not None:
        print(f"webhook delivery failed: {type(last_error).__name__}")


def probe_duration(source: Path) -> int:
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source),
        ],
        text=True,
    ).strip()
    try:
        return max(0, int(float(output)))
    except ValueError as exc:
        raise JobError("unable to read duration") from exc


def probe_has_audio(source: Path) -> bool:
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(source),
        ],
        text=True,
    )
    return bool(output.strip())


def run_ffmpeg(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        # stderr can contain file paths but must never be assumed to contain the key.
        tail = (completed.stderr or "")[-400:].replace("\n", " ")
        raise JobError(f"ffmpeg failed: {tail}")


def wipe_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    size = path.stat().st_size
    with path.open("r+b") as handle:
        handle.write(b"\x00" * size)
        handle.flush()
        os.fsync(handle.fileno())
    path.unlink(missing_ok=True)


def wipe_tree(path: Path) -> None:
    """Zero-fill key material, then delete the whole job dir (source, chunks, HLS, key)."""
    if not path.exists():
        return
    for child in path.rglob("*"):
        if child.is_file() and (child.name in SENSITIVE_FILE_NAMES or child.suffix == ".key"):
            try:
                wipe_file(child)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        print(f"workdir cleanup incomplete: {path.name}")


def sweep_stale_workdirs() -> None:
    """Remove job dirs left behind by a crashed process before taking new jobs."""
    if not TMP_ROOT.exists():
        return
    for child in TMP_ROOT.glob(f"{WORKDIR_PREFIX}*"):
        if child.is_dir():
            wipe_tree(child)


def require_text(payload: dict[str, Any], key: str) -> str:
    value = _safe_str(payload, key)
    if not value:
        raise JobError(f"missing {key}")
    return value


def first_text(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = _safe_str(payload, key)
        if value:
            return value
    return ""


def _safe_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    return value.strip() if isinstance(value, str) else ""


def _public_error(exc: Exception) -> str:
    message = str(exc).strip() or type(exc).__name__
    return message[:300]


if __name__ == "__main__":
    import runpod

    sweep_stale_workdirs()
    runpod.serverless.start({"handler": handler})

"""CUDA-only ABR HLS encoder for RunPod Serverless.

The AES-128 key is written to a short-lived file for FFmpeg and wiped in
``finally``. It is never logged or returned in the webhook payload.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import boto3
import requests

DEFAULT_RESOLUTIONS = ["1080p", "720p", "480p", "360p", "270p"]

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


def handler(event: dict[str, Any]) -> dict[str, Any]:
    job_id = str(event.get("id") or "")
    raw_input = event.get("input")
    payload = raw_input if isinstance(raw_input, dict) else event
    workdir = Path("/tmp") / f"encode-{uuid.uuid4().hex}"
    normalized: dict[str, Any] | None = None
    try:
        workdir.mkdir(parents=True, exist_ok=True)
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
        if normalized is not None:
            notify_webhook(normalized, failure)
        elif _safe_str(payload, "webhook_url") or _safe_str(payload, "webhook_callback_url"):
            try:
                notify_webhook(normalize_payload(payload, require_key=False), failure)
            except Exception:
                pass
        return failure
    finally:
        wipe_tree(workdir)
        if isinstance(payload, dict):
            for secret_key in ("aes_key_hex", "content_key_hex", "r2_secret_key", "webhook_secret"):
                if secret_key in payload:
                    payload[secret_key] = ""
            nested = payload.get("r2")
            if isinstance(nested, dict) and "secret_access_key" in nested:
                nested["secret_access_key"] = ""


def normalize_payload(payload: dict[str, Any], require_key: bool = True) -> dict[str, Any]:
    video_id = require_text(payload, "video_id")
    node_id = require_text(payload, "node_id")
    source_url = first_text(payload, "raw_r2_presigned_get", "source_url")
    if not source_url:
        raise JobError("missing raw video URL")

    nested = payload.get("r2") if isinstance(payload.get("r2"), dict) else {}
    account_id = first_text(payload, "r2_account_id") or _safe_str(nested, "account_id")
    endpoint = first_text(payload, "r2_endpoint")
    if not endpoint and account_id:
        endpoint = f"https://{account_id}.r2.cloudflarestorage.com"
    access_key = first_text(payload, "r2_access_key") or _safe_str(nested, "access_key_id")
    secret_key = first_text(payload, "r2_secret_key") or _safe_str(nested, "secret_access_key")
    bucket = first_text(payload, "r2_bucket") or _safe_str(nested, "bucket")
    if not endpoint or not access_key or not secret_key or not bucket:
        raise JobError("missing R2 upload credentials")

    key_hex = first_text(payload, "aes_key_hex", "content_key_hex").lower()
    if require_key and (len(key_hex) != 32 or any(ch not in "0123456789abcdef" for ch in key_hex)):
        raise JobError("aes_key_hex must be 16 bytes of hex")

    key_uri = require_text(payload, "key_uri")
    webhook_url = first_text(payload, "webhook_url", "webhook_callback_url")
    webhook_secret = first_text(payload, "webhook_secret")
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

    key_path = workdir / "content.key"
    key_info = workdir / "key_info"
    write_key_material(job["aes_key_hex"], job["key_uri"], key_path, key_info)
    job["aes_key_hex"] = ""

    output_dir = workdir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    encode_abr(source, output_dir, key_info, job["resolutions"], job["audio_bitrate"], audio)
    write_master_playlist(output_dir, job["resolutions"])
    extract_thumbnail(source, output_dir / "thumbnail.jpg")

    wipe_file(key_path)
    wipe_file(key_info)

    upload_directory(job, output_dir)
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


def write_key_material(key_hex: str, key_uri: str, key_path: Path, key_info: Path) -> None:
    key_path.write_bytes(bytes.fromhex(key_hex))
    # FFmpeg key info: URI written into the playlist, local key path, optional IV.
    key_info.write_text(f"{key_uri}\n{key_path.as_posix()}\n", encoding="utf-8")


def encode_abr(
    source: Path,
    output_dir: Path,
    key_info: Path,
    resolutions: list[str],
    audio_bitrate: str,
    audio: bool,
) -> None:
    for name in resolutions:
        spec = RENDITIONS[name]
        variant = output_dir / name
        variant.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-y",
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            "-i",
            str(source),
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
                "6",
                "-hls_playlist_type",
                "vod",
                "-hls_key_info_file",
                str(key_info),
                "-hls_segment_filename",
                str(variant / "seg_%03d.ts"),
                str(variant / "index.m3u8"),
            ]
        )
        run_ffmpeg(command)


def write_master_playlist(output_dir: Path, resolutions: list[str]) -> None:
    lines = ["#EXTM3U", "#EXT-X-VERSION:3"]
    for name in resolutions:
        spec = RENDITIONS[name]
        lines.append(
            f"#EXT-X-STREAM-INF:BANDWIDTH={spec['bandwidth']},RESOLUTION={spec['width']}x{spec['height']}"
        )
        lines.append(f"{name}/index.m3u8")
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


def upload_directory(job: dict[str, Any], output_dir: Path) -> None:
    client = boto3.client(
        "s3",
        endpoint_url=job["r2_endpoint"],
        aws_access_key_id=job["r2_access_key"],
        aws_secret_access_key=job["r2_secret_key"],
        region_name="auto",
    )
    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".key" or path.name == "key_info":
            continue
        relative = path.relative_to(output_dir).as_posix()
        key = f"{job['output_prefix']}{relative}"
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
    if not path.exists():
        return
    for child in path.rglob("*"):
        if child.is_file():
            try:
                wipe_file(child)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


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

    runpod.serverless.start({"handler": handler})

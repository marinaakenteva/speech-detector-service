from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from typing import Iterator, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import requests

import config

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


class AudioInputError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def remove_quietly(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            logger.warning('Не удалось удалить временный файл %s', path)


def download_to_temp(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https'):
        raise AudioInputError('Only http/https URLs are supported')

    _, ext = os.path.splitext(parsed.path)
    if not (0 < len(ext) <= 6):
        ext = '.bin'

    try:
        resp = requests.get(url, stream=True, timeout=(10, config.DOWNLOAD_TIMEOUT_SECONDS))
    except requests.RequestException as e:
        raise AudioInputError(f'Failed to download file: {e}')

    with resp:
        if resp.status_code >= 400:
            raise AudioInputError(f'Failed to download file: HTTP {resp.status_code}')

        length = resp.headers.get('Content-Length')
        if length and length.isdigit() and int(length) > config.MAX_FILE_SIZE_BYTES:
            raise AudioInputError('File is too large', 413)

        fd, path = tempfile.mkstemp(suffix=ext)
        size = 0
        try:
            with os.fdopen(fd, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > config.MAX_FILE_SIZE_BYTES:
                        raise AudioInputError('File is too large', 413)
                    f.write(chunk)
        except requests.RequestException as e:
            remove_quietly(path)
            raise AudioInputError(f'Failed to download file: {e}')
        except Exception:
            remove_quietly(path)
            raise

    if size == 0:
        remove_quietly(path)
        raise AudioInputError('Downloaded file is empty', 422)

    return path


def probe_duration(path: str) -> Optional[float]:
    cmd = [
        config.FFPROBE_PATH, '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None

    if proc.returncode != 0:
        raise AudioInputError('Unsupported or corrupted media file', 422)

    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def ensure_duration_within_limit(path: str) -> None:
    duration = probe_duration(path)
    if duration is not None and duration > config.MAX_DURATION_SECONDS:
        raise AudioInputError(
            f'Audio is too long ({duration:.0f}s > {config.MAX_DURATION_SECONDS:.0f}s)', 413
        )


def _decode_segment(path: str, start: float, duration: float) -> np.ndarray:
    cmd = [
        config.FFMPEG_PATH, '-nostdin', '-v', 'error',
        '-ss', f'{start:.3f}',
        '-t', f'{duration:.3f}',
        '-i', path,
        '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
        '-f', 'f32le', '-',
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        message = proc.stderr.decode('utf-8', errors='ignore').strip()[-500:]
        raise AudioInputError(f'Failed to decode audio: {message}', 422)

    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    max_samples = int(round(duration * SAMPLE_RATE))
    return audio[:max_samples].copy()


def iter_audio_chunks(path: str) -> Iterator[Tuple[float, np.ndarray]]:
    chunk_seconds = config.CHUNK_SECONDS
    index = 0
    while True:
        start = index * chunk_seconds
        if start >= config.MAX_DURATION_SECONDS:
            raise AudioInputError(
                f'Audio is too long (> {config.MAX_DURATION_SECONDS:.0f}s)', 413
            )

        chunk = _decode_segment(path, start, chunk_seconds)
        if len(chunk) == 0:
            if index == 0:
                raise AudioInputError('No audio stream found in file', 422)
            break

        yield start, chunk
        index += 1
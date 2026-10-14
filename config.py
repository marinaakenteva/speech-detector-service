import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')


def _env_str(name: str, default: str = '') -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    value = _env_str(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = _env_str(name)
    return float(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = _env_str(name)
    if not value:
        return default
    return value.lower() in ('1', 'true', 'yes', 'on')


API_TOKEN = _env_str('SPEECH_DETECTOR_TOKEN')
HOST = _env_str('HOST', '0.0.0.0')
PORT = _env_int('PORT', 8010)
LOG_LEVEL = _env_str('LOG_LEVEL', 'INFO').upper()

TORCH_THREADS = _env_int('TORCH_THREADS', 4)
CHUNK_SECONDS = _env_float('CHUNK_SECONDS', 600.0)

MAX_DURATION_SECONDS = _env_float('MAX_DURATION_SECONDS', 3 * 3600)
MAX_FILE_SIZE_BYTES = _env_int('MAX_FILE_SIZE_MB', 2048) * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = _env_float('DOWNLOAD_TIMEOUT_SECONDS', 300.0)

FFMPEG_PATH = _env_str('FFMPEG_PATH', 'ffmpeg')
FFPROBE_PATH = _env_str('FFPROBE_PATH', 'ffprobe')
PANNS_CHECKPOINT_PATH = _env_str('PANNS_CHECKPOINT_PATH') or str(
    Path.home() / 'panns_data' / 'Cnn14_DecisionLevelMax_mAP=0.385.pth'
)

VAD_THRESHOLD = _env_float('VAD_THRESHOLD', 0.5)
VAD_MIN_SPEECH_MS = _env_int('VAD_MIN_SPEECH_MS', 250)
VAD_MIN_SILENCE_MS = _env_int('VAD_MIN_SILENCE_MS', 300)
VAD_SPEECH_PAD_MS = _env_int('VAD_SPEECH_PAD_MS', 100)

SPEECH_THRESHOLD = _env_float('SPEECH_THRESHOLD', 0.3)
SMOOTH_FRAMES = _env_int('SMOOTH_FRAMES', 31)
MERGE_GAP_SECONDS = _env_float('MERGE_GAP_SECONDS', 0.3)
MIN_SEGMENT_SECONDS = _env_float('MIN_SEGMENT_SECONDS', 0.3)
REJECT_MUSIC = _env_bool('REJECT_MUSIC', False)
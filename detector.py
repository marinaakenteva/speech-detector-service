from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

import config
from audio import SAMPLE_RATE, iter_audio_chunks

logger = logging.getLogger(__name__)

SED_SAMPLE_RATE = 32000
SED_WINDOW_SECONDS = 30.0
SED_MIN_SECONDS = 1.0

SPEECH_LABELS: Set[str] = {
    'Speech',
    'Male speech, man speaking',
    'Female speech, woman speaking',
    'Child speech, kid speaking',
    'Conversation',
    'Narration, monologue',
    'Whispering',
}

NON_SPEECH_LABELS: Set[str] = {
    'Singing', 'Choir', 'Yodeling', 'Chant', 'Mantra',
    'Male singing', 'Female singing', 'Child singing', 'Synthetic singing',
    'Rapping', 'Humming',
    'Laughter', 'Baby laughter', 'Giggle', 'Snicker', 'Belly laugh', 'Chuckle, chortle',
    'Crying, sobbing', 'Baby cry, infant cry', 'Whimper', 'Wail, moan',
    'Screaming', 'Sigh', 'Groan', 'Grunt', 'Gasp',
    'Cough', 'Sneeze', 'Breathing', 'Whistling',
}

MUSIC_LABELS: Set[str] = {'Music'}


@dataclass
class Segment:
    start: float
    end: float


@dataclass
class DetectionResult:
    duration_seconds: float
    segments: List[Segment]


def _true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    if mask.size == 0 or not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))


class SpeechDetector:
    def __init__(self) -> None:
        torch.set_num_threads(config.TORCH_THREADS)

        from panns_inference.config import labels
        from panns_inference.models import Cnn14_DecisionLevelMax

        logger.info('Загрузка Silero VAD...')
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False,
            trust_repo=True
        )
        (get_speech_timestamps, _, _, _, _) = utils
        self._vad = model
        self._get_speech_timestamps = get_speech_timestamps

        checkpoint_path = config.PANNS_CHECKPOINT_PATH
        if not os.path.isfile(checkpoint_path):
            raise RuntimeError(
                f'PANNs checkpoint not found: {checkpoint_path}. '
                'Download Cnn14_DecisionLevelMax_mAP=0.385.pth (see README.md).'
            )

        logger.info('Загрузка PANNs из %s...', checkpoint_path)
        model_panns = Cnn14_DecisionLevelMax(
            sample_rate=SED_SAMPLE_RATE,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14000,
            classes_num=len(labels),
        )
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model_panns.load_state_dict(checkpoint['model'])
        model_panns.eval()
        self._sed = model_panns

        self._speech_ids = self._label_ids(labels, SPEECH_LABELS)
        rejected = set(NON_SPEECH_LABELS)
        if config.REJECT_MUSIC:
            rejected |= MUSIC_LABELS
        self._non_speech_ids = self._label_ids(labels, rejected)

        if self._speech_ids.size == 0:
            raise RuntimeError('No speech labels found in PANNs label list')

    @staticmethod
    def _label_ids(all_labels: Sequence[str], wanted: Set[str]) -> np.ndarray:
        ids = [i for i, name in enumerate(all_labels) if name in wanted]
        missing = wanted - set(all_labels)
        if missing:
            logger.warning('Классы отсутствуют в AudioSet: %s', sorted(missing))
        return np.array(ids, dtype=np.int64)

    def detect(self, file_path: str) -> DetectionResult:
        raw: List[Segment] = []
        duration = 0.0

        for offset, chunk in iter_audio_chunks(file_path):
            duration = offset + len(chunk) / SAMPLE_RATE
            for seg in self._detect_chunk(chunk):
                raw.append(Segment(seg.start + offset, seg.end + offset))

        return DetectionResult(
            duration_seconds=round(duration, 3),
            segments=self._postprocess(raw),
        )

    def _detect_chunk(self, chunk: np.ndarray) -> List[Segment]:
        wav = torch.from_numpy(chunk)
        with torch.no_grad():
            vad_segments = self._get_speech_timestamps(
                wav,
                self._vad,
                sampling_rate=SAMPLE_RATE,
                threshold=config.VAD_THRESHOLD,
                min_speech_duration_ms=config.VAD_MIN_SPEECH_MS,
                min_silence_duration_ms=config.VAD_MIN_SILENCE_MS,
                speech_pad_ms=config.VAD_SPEECH_PAD_MS,
            )

        result: List[Segment] = []
        for vs in vad_segments:
            a, b = int(vs['start']), int(vs['end'])
            if b <= a:
                continue

            mask = self._speech_mask(chunk[a:b])
            if mask.size == 0:
                continue

            seg_start = a / SAMPLE_RATE
            frame_dur = (b - a) / SAMPLE_RATE / mask.size
            for fs, fe in _true_runs(mask):
                result.append(Segment(seg_start + fs * frame_dur, seg_start + fe * frame_dur))

        return result

    def _speech_mask(self, wav16: np.ndarray) -> np.ndarray:
        n = len(wav16)
        if n == 0:
            return np.zeros(0, dtype=bool)

        window = int(SED_WINDOW_SECONDS * SAMPLE_RATE)
        parts = [self._sed_frames(wav16[i:i + window]) for i in range(0, n, window)]
        frames = np.concatenate(parts, axis=0)

        speech = frames[:, self._speech_ids].max(axis=1)
        if self._non_speech_ids.size:
            other = frames[:, self._non_speech_ids].max(axis=1)
        else:
            other = np.zeros_like(speech)

        mask = (speech >= config.SPEECH_THRESHOLD) & (speech >= other)

        if config.SMOOTH_FRAMES > 1 and mask.size > 1:
            mask = median_filter(
                mask.astype(np.uint8), size=config.SMOOTH_FRAMES, mode='nearest'
            ).astype(bool)

        return mask

    def _sed_frames(self, piece16: np.ndarray) -> np.ndarray:
        n = len(piece16)
        min_n = int(SED_MIN_SECONDS * SAMPLE_RATE)
        padded = piece16 if n >= min_n else np.pad(piece16, (0, min_n - n))

        wav32 = resample_poly(padded, SED_SAMPLE_RATE // SAMPLE_RATE, 1).astype(np.float32)
        with torch.no_grad():
            output = self._sed(torch.from_numpy(wav32[None, :]), None)
        framewise = output['framewise_output'][0].cpu().numpy()

        keep = max(1, int(round(framewise.shape[0] * n / len(padded))))
        return framewise[:keep]

    @staticmethod
    def _postprocess(segments: List[Segment]) -> List[Segment]:
        if not segments:
            return []

        segments = sorted(segments, key=lambda s: s.start)
        merged: List[Segment] = [Segment(segments[0].start, segments[0].end)]
        for seg in segments[1:]:
            last = merged[-1]
            if seg.start - last.end <= config.MERGE_GAP_SECONDS:
                last.end = max(last.end, seg.end)
            else:
                merged.append(Segment(seg.start, seg.end))

        return [
            Segment(round(s.start, 3), round(s.end, 3))
            for s in merged
            if s.end - s.start >= config.MIN_SEGMENT_SECONDS
        ]

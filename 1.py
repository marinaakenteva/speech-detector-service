import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

import config
from detector import (
    MUSIC_LABELS,
    NON_SPEECH_LABELS,
    SED_SAMPLE_RATE,
    SED_WINDOW_SECONDS,
    SPEECH_LABELS,
)

SAMPLE_RATE = 16000


def format_tc(seconds: float) -> str:
    """Форматирует секунды в ММ:СС.мс (или ЧЧ:ММ:СС.мс) для удобного поиска в плеере."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:04.1f}"
    return f"{minutes:02d}:{secs:04.1f}"


def extract_audio_from_mkv(
    mkv_path: str, track: int = 0, start: float = 0.0, duration: float = 0.0
) -> np.ndarray:
    """Извлекает аудиодорожку из видеофайла через ffmpeg в моно 16 кГц float32."""
    cmd = [config.FFMPEG_PATH, "-nostdin", "-v", "error"]
    if start > 0:
        cmd += ["-ss", str(start)]
    if duration > 0:
        cmd += ["-t", str(duration)]
    cmd += [
        "-i", mkv_path,
        "-map", f"0:a:{track}",
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ошибка ffmpeg:\n{err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def get_silero_frame_probs(wav16: np.ndarray, vad_model) -> np.ndarray:
    """Возвращает покадровые вероятности речи от Silero VAD (окно 512 сэмплов = 32 мс)."""
    vad_model.reset_states()
    window_size = 512  # для 16000 Гц в Silero используется шаг 512 сэмплов (32 мс)
    pad = (-len(wav16)) % window_size
    padded = np.pad(wav16, (0, pad)) if pad else wav16

    chunks = torch.from_numpy(padded.reshape(-1, window_size))
    probs = []
    with torch.no_grad():
        for chunk in chunks:
            prob = vad_model(chunk, SAMPLE_RATE).item()
            probs.append(prob)
    return np.array(probs, dtype=np.float32)


def get_panns_frames(wav16: np.ndarray, sed_model) -> np.ndarray:
    """Прогоняет аудио через PANNs окнами по 30 с и возвращает матрицу [кадры_10мс, 527_классов]."""
    window = int(SED_WINDOW_SECONDS * SAMPLE_RATE)
    parts = []
    for i in range(0, len(wav16), window):
        piece16 = wav16[i : i + window]
        n = len(piece16)
        min_n = SAMPLE_RATE  # минимум 1 секунда для корректной работы сверток PANNs
        padded = piece16 if n >= min_n else np.pad(piece16, (0, min_n - n))

        wav32 = resample_poly(padded, SED_SAMPLE_RATE // SAMPLE_RATE, 1).astype(np.float32)
        with torch.no_grad():
            out = sed_model(torch.from_numpy(wav32[None, :]), None)
            framewise = out["framewise_output"][0].cpu().numpy()

        keep = max(1, int(round(framewise.shape[0] * n / len(padded))))
        parts.append(framewise[:keep])

    return np.concatenate(parts, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Анализ аудиодорожки по шагам 0.5 с")
    parser.add_argument(
        "input",
        nargs="?",
        default="Золотая Антилопа (1954).mkv",
        help="Путь к видео/аудио файлу",
    )
    parser.add_argument("-o", "--output", default="timeline_report.csv", help="Куда сохранить CSV")
    parser.add_argument("--step", type=float, default=0.5, help="Шаг времени в секундах (по умолчанию 0.5)")
    parser.add_argument("--track", type=int, default=0, help="Номер аудиодорожки в mkv (по умолчанию 0)")
    parser.add_argument("--start", type=float, default=0.0, help="С какой секунды начать (0 = с начала)")
    parser.add_argument("--duration", type=float, default=0.0, help="Сколько секунд обработать (0 = весь файл)")
    parser.add_argument("--top", type=int, default=5, help="Сколько топ-меток выводить")
    args = parser.parse_args()

    if not Path(args.input).exists():
        raise FileNotFoundError(f"Файл не найден: {args.input}")

    torch.set_num_threads(config.TORCH_THREADS)

    print(f"1. Извлекаем аудиодорожку #{args.track} из '{args.input}'...")
    wav16 = extract_audio_from_mkv(args.input, track=args.track, start=args.start, duration=args.duration)
    total_sec = len(wav16) / SAMPLE_RATE
    print(f"   Длительность участка: {total_sec:.1f} сек ({format_tc(total_sec)})")

    print("2. Загружаем и запускаем Silero VAD...")
    vad_model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
        trust_repo=True,
    )
    vad_probs = get_silero_frame_probs(wav16, vad_model)

    print("3. Загружаем и запускаем PANNs (Cnn14_DecisionLevelMax)...")
    from panns_inference.config import labels
    from panns_inference.models import Cnn14_DecisionLevelMax

    sed_model = Cnn14_DecisionLevelMax(
        sample_rate=SED_SAMPLE_RATE,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=len(labels),
    )
    checkpoint = torch.load(config.PANNS_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    sed_model.load_state_dict(checkpoint["model"])
    sed_model.eval()

    panns_frames = get_panns_frames(wav16, sed_model)

    # Индексы категорий как в текущем сервисе
    speech_ids = [i for i, name in enumerate(labels) if name in SPEECH_LABELS]
    non_speech_ids = [i for i, name in enumerate(labels) if name in NON_SPEECH_LABELS]
    music_ids = [i for i, name in enumerate(labels) if name in MUSIC_LABELS]

    print(f"4. Агрегируем по интервалам {args.step} с и сохраняем в '{args.output}'...")
    num_steps = int( np.ceil(total_sec / args.step) )

    # Используем utf-8-sig и точку с запятой, чтобы CSV сразу красиво открывался в Excel на русской Windows
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "timecode",
            "start_sec",
            "end_sec",
            "decision",         # Что решил бы сервис на этом куске
            "silero_max",       # Макс. вероятность голоса по Silero на полусекунде
            "silero_mean",      # Средняя вероятность голоса по Silero
            "speech_max",       # Макс. вероятность речевых классов PANNs
            "speech_mean",      # Средняя вероятность речевых классов PANNs
            "non_speech_max",   # Макс. по смеху/пению/вздохам/крикам
            "music_mean",       # Средняя вероятность музыки
            "top_labels_mean",  # Топ классов в среднем за 0.5 с
            "top_labels_max",   # Топ классов в пике за 0.5 с (ловит короткие охи/вскрики)
        ])

        for idx in range(num_steps):
            t0 = idx * args.step
            t1 = min((idx + 1) * args.step, total_sec)

            # Индексы для Silero (1 кадр = 512 / 16000 = 0.032 с)
            v0 = int(t0 * SAMPLE_RATE / 512)
            v1 = max(v0 + 1, int(t1 * SAMPLE_RATE / 512))
            v_slice = vad_probs[v0:v1]
            silero_max = float(v_slice.max()) if len(v_slice) else 0.0
            silero_mean = float(v_slice.mean()) if len(v_slice) else 0.0

            # Индексы для PANNs (1 кадр = 0.01 с, т.е. 100 кадров в секунду)
            p0 = int(round(t0 * 100))
            p1 = max(p0 + 1, int(round(t1 * 100)))
            p_slice = panns_frames[p0:p1]

            if len(p_slice) == 0:
                continue

            # Считаем показатели по группам
            sp_frames = p_slice[:, speech_ids].max(axis=1)
            nsp_frames = p_slice[:, non_speech_ids].max(axis=1)
            mus_frames = p_slice[:, music_ids].max(axis=1)

            speech_max = float(sp_frames.max())
            speech_mean = float(sp_frames.mean())
            non_speech_max = float(nsp_frames.max())
            music_mean = float(mus_frames.mean())

            # Диагностика: почему участок считается или не считается речью
            if silero_max < config.VAD_THRESHOLD:
                decision = "NO_VAD"  # Отсечено еще на этапе Silero
            elif speech_max < config.SPEECH_THRESHOLD:
                decision = "LOW_SPEECH"  # Silero сработал, но PANNs не видит речи выше порога
            elif speech_max < non_speech_max:
                decision = "REJECTED_BY_NON_SPEECH"  # Перебито смехом, вздохом или пением
            else:
                decision = "SPEECH"

            # Топ-N классов по среднему и по максимуму на участке
            mean_scores = p_slice.mean(axis=0)
            max_scores = p_slice.max(axis=0)

            top_mean_ids = np.argsort(mean_scores)[::-1][: args.top]
            top_max_ids = np.argsort(max_scores)[::-1][: args.top]

            top_mean_str = " | ".join(
                f"{labels[i]}: {mean_scores[i]:.2f}" for i in top_mean_ids if mean_scores[i] >= 0.05
            )
            top_max_str = " | ".join(
                f"{labels[i]}: {max_scores[i]:.2f}" for i in top_max_ids if max_scores[i] >= 0.05
            )

            real_t0 = args.start + t0
            real_t1 = args.start + t1

            writer.writerow([
                format_tc(real_t0),
                f"{real_t0:.2f}",
                f"{real_t1:.2f}",
                decision,
                f"{silero_max:.2f}",
                f"{silero_mean:.2f}",
                f"{speech_max:.2f}",
                f"{speech_mean:.2f}",
                f"{non_speech_max:.2f}",
                f"{music_mean:.2f}",
                top_mean_str,
                top_max_str,
            ])

    print("Готово!")


if __name__ == "__main__":
    main()
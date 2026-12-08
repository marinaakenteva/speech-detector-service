import hmac
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import config
from audio import AudioInputError, download_to_temp, ensure_duration_within_limit, remove_quietly
from detector import SpeechDetector

logging.basicConfig(
    level=config.LOG_LEVEL,
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
)
logger = logging.getLogger('speech_detector')

_detector: Optional[SpeechDetector] = None
_busy = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector
    if not config.API_TOKEN:
        raise RuntimeError('SPEECH_DETECTOR_TOKEN is not set')
    logger.info('Загрузка моделей...')
    _detector = SpeechDetector()
    logger.info('Модели загружены, сервис готов')
    yield


app = FastAPI(title='Speech Detector', lifespan=lifespan)


class DetectRequest(BaseModel):
    url: str


def _error(status: int, code: str, message: str, headers: Optional[dict] = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={'error': code, 'message': message}, headers=headers)


def _is_authorized(authorization: Optional[str]) -> bool:
    if not authorization:
        return False
    expected = f'Bearer {config.API_TOKEN}'
    return hmac.compare_digest(authorization.encode('utf-8'), expected.encode('utf-8'))


@app.get('/health')
def health():
    return {
        'status': 'ok' if _detector is not None else 'loading',
        'busy': _busy.locked(),
    }


@app.post('/detect')
def detect(req: DetectRequest, authorization: Optional[str] = Header(default=None)):
    if not _is_authorized(authorization):
        return _error(401, 'unauthorized', 'Invalid or missing token')

    if _detector is None:
        return _error(503, 'loading', 'Service is starting, please try again later', {'Retry-After': '30'})

    waited = 0.0
    if not _busy.acquire(blocking=False):
        timeout = config.QUEUE_TIMEOUT_SECONDS
        if timeout <= 0:
            return _error(503, 'busy', 'Service is busy, please try again later', {'Retry-After': '30'})
        logger.info('Сервис занят, запрос ждёт в очереди (до %.0f с): ...%s', timeout, req.url[-40:])
        wait_started = time.monotonic()
        if not _busy.acquire(timeout=timeout):
            logger.warning('Таймаут ожидания в очереди (%.0f с): ...%s', timeout, req.url[-40:])
            return _error(503, 'busy', 'Service is busy, please try again later', {'Retry-After': '30'})
        waited = round(time.monotonic() - wait_started, 2)

    temp_path = None
    started = time.monotonic()
    try:
        if waited > 0:
            logger.info('Запрос на детекцию (ждал в очереди %.1f с): ...%s', waited, req.url[-40:])
        else:
            logger.info('Запрос на детекцию: ...%s', req.url[-40:])
        temp_path = download_to_temp(req.url)
        ensure_duration_within_limit(temp_path)
        result = _detector.detect(temp_path)
    except AudioInputError as e:
        logger.warning('Ошибка входных данных: %s', e)
        return _error(e.status_code, 'bad_input', str(e))
    except Exception:
        logger.exception('Ошибка детекции речи')
        return _error(500, 'internal_error', 'Internal error during speech detection')
    finally:
        remove_quietly(temp_path)
        _busy.release()

    elapsed = round(time.monotonic() - started, 2)
    logger.info(
        'Готово: аудио %.1f с, сегментов %d, обработка %.1f с',
        result.duration_seconds, len(result.segments), elapsed,
    )
    return {
        'duration_seconds': result.duration_seconds,
        'segments': [{'start': s.start, 'end': s.end} for s in result.segments],
        'processing_seconds': elapsed,
    }


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host=config.HOST, port=config.PORT, workers=1)
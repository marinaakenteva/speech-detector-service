# Speech Detector Service

Микросервис детекции речи (Silero VAD + PANNs AudioSet).

## Запуск локально (Windows)

1. Установить ffmpeg и добавить в PATH.
2. Установить зависимости:
   python -m venv .venv
   .venv\Scripts\activate
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt

3. Скачать файлы в C:\Users\<user>\panns_data\:
   - class_labels_indices.csv (http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv)
   - Cnn14_DecisionLevelMax_mAP=0.385.pth (https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1)

4. Запуск:
   python app.py

## Запуск в Docker

docker build -t speech-detector .
docker run -d --name speech-detector --env-file .env -p 8010:8010 speech-detector
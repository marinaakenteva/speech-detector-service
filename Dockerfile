FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8010

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /root/panns_data
RUN curl -L -o /root/panns_data/class_labels_indices.csv 'http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv'
RUN curl -L -o '/root/panns_data/Cnn14_DecisionLevelMax_mAP=0.385.pth' 'https://zenodo.org/record/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1'

COPY config.py audio.py detector.py app.py ./

EXPOSE 8010

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1
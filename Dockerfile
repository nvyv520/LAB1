# ffmpeg solo se usa para decodificar MP3.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[test]"
COPY . .

ENV MPLBACKEND=Agg \
    PSI_DATA_DIR=/app/data

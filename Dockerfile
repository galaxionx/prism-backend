FROM python:3.11-slim

ARG REQUIREMENTS_FILE=requirements-api.txt

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Create unprivileged runtime user
RUN useradd --create-home --shell /bin/bash prism

COPY requirements-api.txt requirements-docker.txt ./
RUN pip install --upgrade pip && pip install -r "${REQUIREMENTS_FILE}"

# Copy backend code and verified metadata/models
COPY api.py config.py run_live_pipeline.py ./
COPY pipeline ./pipeline
COPY models/artifact_checksums.json models/omni_scaler.pkl models/sdo_flare_meta_v2_5.json ./models/
COPY models/tcn_kp_forecast_3h.keras models/tcn_kp_forecast_6h.keras models/sdo_flare_cnn_v2.keras ./models/

RUN mkdir -p /app/data/raw/sdo /app/data/processed && chown -R prism:prism /app

USER prism

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"7860\")}/api/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]

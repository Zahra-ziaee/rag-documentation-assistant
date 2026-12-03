# Local/self-hosted portfolio demo. Heavy ML dependencies require substantial resources.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/appuser \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# Cache dependency installation separately from application code.
COPY requirements.txt ./

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu --timeout 180 --retries 10 torch==2.12.0 torchvision==0.27.0 && \
    python -m pip install --index-url https://pypi.org/simple --timeout 180 --retries 10 --prefer-binary -r requirements.txt


RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/documents /app/data/vectorstore /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser
COPY --chown=appuser:appuser . /app
USER appuser

EXPOSE 8501

# Streamlit liveness: process is serving requests, not proof of LLM/model readiness.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
 CMD python -c "import os, urllib.request; port=os.getenv('PORT','8501'); urllib.request.urlopen('http://127.0.0.1:'+port+'/_stcore/health',timeout=5).close()" || exit 1

CMD ["python", "-m", "scripts.serve_streamlit"]

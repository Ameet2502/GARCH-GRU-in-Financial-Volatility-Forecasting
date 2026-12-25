# Regime-Aware Volatility & VaR Engine: web page + API.
# Serving only: the model runs in NumPy, so the container needs about 200 MB of
# memory. To train, use requirements.txt on a normal machine (PRODUCTION_GUIDE.md).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    VOLENGINE_CONFIG=/app/configs/production.yaml \
    VOLENGINE_REQUIRE_KEY=1 \
    VOLENGINE_LIVE_DATA=1 \
    OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY volengine/ volengine/
COPY configs/ configs/
COPY data/ data/
COPY registry/ registry/
# the governance log holds every model's status; mount ./logs over it in production
COPY logs/governance.jsonl logs/governance.jsonl

RUN useradd --create-home app && mkdir -p reports && chown -R app /app/logs /app/reports /app/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn volengine.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]

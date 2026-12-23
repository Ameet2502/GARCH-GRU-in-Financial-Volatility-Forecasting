# Regime-Aware Volatility & VaR Engine: API image
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VOLENGINE_CONFIG=/app/configs/production.yaml
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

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
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "volengine.api:app", "--host", "0.0.0.0", "--port", "8000"]

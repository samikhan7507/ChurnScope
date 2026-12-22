FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_ENV=production \
    MODEL_DIR=/app/state/models \
    DATABASE_PATH=/app/state/churnscope.db \
    DATA_PATH=/app/seed/telco_churn.csv

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY churnscope churnscope
COPY api api
COPY config config
COPY scripts scripts
COPY wsgi.py .
COPY data/raw/ /app/seed/

# Non-root user; /app/state is the only writable place (mount a volume there)
RUN useradd --system --uid 10001 --home-dir /app app && mkdir -p /app/state && chown -R app:app /app/state
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1
ENTRYPOINT ["sh", "scripts/docker-entrypoint.sh"]

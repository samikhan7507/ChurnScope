#!/bin/sh
set -eu
python scripts/bootstrap.py
exec gunicorn wsgi:app \
  --bind 0.0.0.0:8000 \
  --workers "${WEB_CONCURRENCY:-1}" --threads "${WEB_THREADS:-8}" \
  --timeout 60 --access-logfile -

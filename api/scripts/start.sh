#!/bin/sh
# Container entrypoint: migrate, optionally seed, then serve.
set -e

alembic upgrade head

if [ "${SEED_ON_START:-false}" = "true" ]; then
    # Idempotent: safe on every deploy.
    python -m app.seed
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips="*"

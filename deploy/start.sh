#!/bin/sh
# Start script for hosted deployments (used by render.yaml).
# Runs database migrations, then starts the API server.
set -e

alembic upgrade head
exec uvicorn coalai.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1

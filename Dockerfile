FROM python:3.12-slim

# Prevent .pyc files, force unbuffered stdout (important for structured logging)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install system dependencies needed by asyncpg
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies before copying source
# (layer caching: deps change less often than source)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Migrations and alembic config (src/ was already copied above)
COPY migrations/ migrations/
COPY alembic.ini .

# Start script for hosted deployments (migrate, then serve); local compose ignores it.
COPY deploy/start.sh /app/start.sh
RUN chmod +x /app/start.sh

# Create non-root user
RUN useradd -m -u 1000 coalai && chown -R coalai:coalai /app
USER coalai

EXPOSE 8000

# Schema migrations run as a separate one-off `migrate` service in compose,
# not here, so workers never race each other on Alembic.
CMD ["uvicorn", "coalai.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

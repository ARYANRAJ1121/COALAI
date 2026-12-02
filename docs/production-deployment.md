# Production deployment

COALAI's regular `docker-compose.yml` is a local development stack. For a
single-host production deployment with an external PostgreSQL and Redis service,
use `docker-compose.prod.yml`. It keeps the gateway off the host network and
puts Caddy in front to obtain and renew HTTPS certificates automatically.

## Before deployment

1. Provision PostgreSQL and Redis with TLS enabled, authentication required,
   private network access, automated backups, and point-in-time recovery.
   The included production profile runs Ollama locally. After first startup,
   pull the configured model (or set `OLLAMA_DEFAULT_MODEL`):

   ```sh
   docker compose -f docker-compose.prod.yml exec ollama ollama pull llama3.2:3b
   ```
2. Create three secret files outside the repository:
   - `database_url`: a SQLAlchemy async PostgreSQL URL (`postgresql+asyncpg://…`).
   - `redis_url`: a Redis URL (`rediss://…` when the managed service requires TLS).
   - `metrics_token`: a random bearer token for Prometheus scrapes.
3. Store those values in your cloud secret manager. Have the host/orchestrator
   materialize them as readable files and set `DATABASE_URL_SECRET_FILE`,
   `REDIS_URL_SECRET_FILE`, and `METRICS_TOKEN_SECRET_FILE` to those paths.
   Compose file-backed secrets mount files into the container; protect the
   source directory and host backups. For multi-host deployments, use the
   orchestrator's native secret store rather than copying files between hosts.
4. Point `COALAI_DOMAIN` at the host, allow inbound TCP 80/443 (and UDP 443 for
   HTTP/3), and set `CORS_ALLOWED_ORIGINS` to the exact browser origins that
   should call the API.

## Release and schema migrations

Build and deploy the new image. The `migrate` service runs `alembic upgrade head`
once, and `app` starts only after it exits successfully:

```sh
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d --remove-orphans
```

If a migration fails, `app` does not start. Check the logs with
`docker compose -f docker-compose.prod.yml logs migrate`.

Take and verify a database backup before every schema change. Run migrations
once per release, never once per application worker. Review the Alembic revision
and rollback plan before applying it to production. Prefer forward fixes; a
database downgrade may lose information.

## Backups and restore drills

The provider-managed database backup and point-in-time recovery are the
production source of truth. Enable retention and encryption in the provider,
and periodically restore a snapshot into an isolated database to verify it.

For the local Compose PostgreSQL service, create a plain SQL backup with:

```sh
python scripts/backup_postgres.py
```

Restore only into an empty, isolated target database:

```sh
python scripts/restore_postgres.py backups/coalai-YYYYMMDDTHHMMSSZ.sql --database coalai_restore
```

The restore helper runs one transaction and does not drop existing objects. A
non-empty target will fail instead of being overwritten.

## Load and failure checks

Use the local Ollama provider and a small model to avoid paid inference. After
the production-like stack is running, set `COALAI_BASE_URL`, `COALAI_API_KEY`,
`COALAI_MODEL`, and optionally `COALAI_REQUESTS` / `COALAI_CONCURRENCY`, then run:

```sh
python benchmarks/load_test.py
```

The script reports throughput, latency percentiles, status counts, and errors.
It does not set a universal pass threshold: establish one from the target host's
capacity and your latency objective. Run it first with low concurrency, then
increase gradually. The Redis integration tests also cover atomic quota,
idempotency reservation, shared circuit-breaker behavior, and fail-closed
handling when Redis is unavailable.

To run the integration suite on Windows without colliding with PostgreSQL or
Redis already using the usual ports, start the isolated test services:

```powershell
docker compose -f docker-compose.test.yml up -d
$env:COALAI_TEST_DB_URL = ((Get-Content .env | Where-Object { $_.StartsWith('DATABASE_URL=') }) -split '=', 2)[1].Replace(':5432/coalai', ':55432/coalai_test')
$env:REDIS_URL = ((Get-Content .env | Where-Object { $_.StartsWith('REDIS_URL=') }) -split '=', 2)[1].Replace(':6379/0', ':6380/0')
pytest tests/integration -m integration -v
Remove-Item Env:COALAI_TEST_DB_URL, Env:REDIS_URL
```

The test services have their own database and named volume. Stop them with
`docker compose -f docker-compose.test.yml stop` when finished.

## Limits of this profile

This Compose profile is a single-host starting point. It does not provide
multi-region failover, autoscaling, a managed secret broker, or a formal
disaster-recovery objective. For Kubernetes or another orchestrator, map the
secret files to native secret mounts and run the migration as a release job.

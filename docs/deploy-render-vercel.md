# Deploying COALAI: Render (gateway) and Vercel (website)

Two parts, deployed separately:

| Part | Where | What it is |
|---|---|---|
| Website | Vercel | The static landing page in `site/` |
| Gateway | Render | The FastAPI app, Postgres, and a Redis-compatible Key Value store, described by `render.yaml` |

Both are deployed. The first Render deploy needed a start-script fix, and the Groq default model had to change after Groq retired `llama-3.1-8b-instant`. The site is at https://coalai-site.vercel.app and talks to the gateway through the Live demo section. Browser calls are allowed only from that origin, through `CORS_ALLOWED_ORIGINS` in `render.yaml`.

## What the free plan means for the gateway

These limits come from Render's own pages. They may change, so check Render's current documentation before relying on them.

- The free web service sleeps after 15 minutes without traffic. The first request after a sleep is slow.
- The free Postgres database expires 30 days after creation, with a 14-day grace period before deletion.
- The free Key Value store is small (25 MB) and keeps nothing across restarts. It holds rate-limit counters and the cache, so a restart resets them.
- Pre-deploy commands are paid-only, so migrations run in the start command (`alembic upgrade head`) before the server starts.

This is fine for a demo. It is not a durable production setup. For that, move the web service, database, and Key Value store to paid plans.

Ollama does not run on Render. The hosted gateway uses Groq (and OpenRouter if you enable it). Because Ollama is registered first in the route chain, the first attempt on each request fails and falls through to Groq until the circuit breaker opens. Expect a little extra latency. Per-tenant route order (`set-route-order`) can put Groq first.

## 1. Website on Vercel

1. In Vercel, choose Add New, then Project, and import the `ARYANRAJ1121/COALAI` repository.
2. Set Root Directory to `site`.
3. Framework Preset: Other. No build command and no output directory are needed.
4. Deploy.

`site/vercel.json` adds basic security headers.

## 2. Gateway on Render

1. In Render, choose New, then Blueprint, and select the `ARYANRAJ1121/COALAI` repository.
2. Render reads `render.yaml` and proposes a web service, a Postgres database, and a Key Value store.
3. When prompted, enter `GROQ_API_KEY`. Leave `OPENROUTER_API_KEY` empty unless you set `OPENROUTER_ENABLED` to `true`.
4. Apply. Wait for the build and for the health check on `/health` to pass.
5. Open `https://<your-service>.onrender.com/ready`. It should report both Postgres and Redis as reachable.

Secrets stay in Render's dashboard. Do not put keys in the repository.

## 3. Create a tenant on the hosted gateway

Run the provisioning script against the hosted database. If the Render shell is available on your plan, run it there:

```bash
python scripts/provision.py create --name demo --rpm 30 --rpd 500
```

Otherwise, run it from your machine with `DATABASE_URL` set to the database's external connection string from the Render dashboard. The script prints the API key once. Save it somewhere private.

Then test it:

```bash
curl https://<your-service>.onrender.com/v1/chat/completions \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"Hello"}]}'
```

## 4. Link the two

Once the gateway has a stable URL, add it to the website (for example a "Live demo" link). Never put an API key on the website.

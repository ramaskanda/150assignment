# 150 · Today & Concierge

Two features for a physician-led preventive health programme:

- **Today**: one action per member per day, picked by 7 ordered rules from the member's Band data and their physician's signed protocol. No AI.
- **Concierge chat**: answers only from the member's own records, with dated sources. It never diagnoses and never changes a medicine, supplement or dose. Red flags are escalated to the physician (simulated).

> **Status:** everything is built. The chat works with any model provider through [LiteLLM](https://docs.litellm.ai/) (`LLM_PROVIDER=litellm`, `LLM_MODEL`, `LLM_API_KEY`). With `LLM_PROVIDER=none`, questions that pass the safety checks get a clear "not switched on" reply instead.

## Repository layout

```
api/   FastAPI + async SQLAlchemy 2 (psycopg 3) + Alembic (Python 3.12). Deployed as its own service.
ui/    React + Vite (TypeScript). A static bundle served by nginx; deployed as its own service.
```

Each folder builds from its own Dockerfile and has its own `railway.toml` with watch patterns, so a change to one doesn't redeploy the other. That also lets each folder get its own GitHub Actions pipeline later.

```
api/app/
  main.py         App factory, router includes, /health
  models.py       Imports every feature's models (Alembic + cross-feature relationships)
  seed.py         Idempotent loader for the synthetic data pack (python -m app.seed)
  core/           config, database (engine, session, Base, RLS scope), deps, shared schemas, formatting
  members/        models · schemas · crud · router      (members, physicians, identity, consent)
  band/           models · schemas · crud · router      (raw readings, latest-version reads, history lookup)
  clinical/       models · schemas · crud · router      (protocol, biomarkers, YouAge, intake)
  today/          schemas · rules · service · router    (rules is the pure engine: snapshot, red flags, 7 rules)
  escalations/    models · schemas · crud · router
  audit/          models · crud
  chat/           models · schemas · crud · router
                  service (pipeline) · safety (pre-check + answer check) · context · llm (prompt + LiteLLM provider)
alembic/versions  0001 schema · 0002 row-level security, role, triggers · 0003 metric definitions
```

Each feature folder holds everything for that feature: ORM models, Pydantic schemas, database queries and HTTP routes, one file each.

## Running locally

Prerequisites: Postgres 16, Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+.

```bash
createdb concierge

# API
cd api
cp .env.example .env                  # adjust DATABASE_URL if needed
uv sync
uv run alembic upgrade head
uv run python -m app.seed
uv run uvicorn app.main:app --reload  # http://localhost:8000/docs

# UI (second terminal)
cd ui
cp .env.example .env.local           # VITE_API_URL
npm install
npm run dev                           # http://localhost:3000
```

### Tests

```bash
createdb concierge_test               # dropped and rebuilt on every run
cd api && uv run pytest               # 110 tests
uv run ruff check . && uv run ruff format --check .
cd ../ui && npm run typecheck
```

The tests cover:

- each Today rule and its edge cases
- the expected action for every member
- duplicate rows and rows that arrived late
- row-level security, for both reads and writes
- the safety pre-check, with 21 red-flag phrasings and 8 ordinary questions that must pass through
- the answer validator
- chat behaviour: idempotent re-send, hidden failed attempts, a question still being answered, stale questions, soft delete, and context isolation

- the model provider, against a fake LiteLLM completion: request shape, cache breakpoints, tool round trips, the tool-call limit, bad tool input, refusals, timeouts and malformed output

The chat tests use a scripted model or a fake completion function, so they need no API key.

## Today: expected result for Fri 27 Nov 2026

| Member | Rule | Why |
|---|---|---|
| Rohan (MBR-001) | 3 · Short sleep | 5 h 12 min last night |
| Meera (MBR-002) | 2 · Missing data | No Band data for last night, so it falls back to the planned session |
| Vikram (MBR-003) | 1 · Red flag | Band BP at or above 140/90 on 7 of the last 7 days. Escalated to Dr. Asha Menon |
| Ananya (MBR-004) | 4 · HRV drop | 41.8 ms, 25% below the 7-night average |
| Karan (MBR-005) | 6 · Low steps | Under 5,000 steps on each of 24, 25 and 26 Nov |

## How the data is handled

- **Band data**
  - Stored append-only in long format (`band_metric_raw`).
  - Exact re-sends are dropped on load.
  - Where a day was re-sent with different values, the most recent version wins.
  - Rows that arrived after the end of the as-of day (in the member's timezone) are ignored, so a rerun of a past day gives the same answer.
- **Missing data**
  - The baseline rules (HRV, resting heart rate, skin temperature) need at least 4 of the previous 7 nights. Otherwise the rule is skipped, and the card says so.
  - The steps rule needs all 3 days present.
- **Units**
  - Band units are checked against metric definitions.
  - Biomarker unit typos are cleaned, and the raw value is kept alongside.

## Privacy and safety design

- **Row-level security**
  - Every request runs as the restricted Postgres role `concierge_app`, with `app.member_id` set for the transaction.
  - Policies on all 12 member-scoped tables mean a missing `WHERE` clause can't leak another member's rows.
  - The app role can't update or delete source data.
- **Identity**
  - Names live in a separate `member_identity` table.
  - The chat context sent to the model has no names or IDs.
- **Safety order:** code check → model → post-answer checks.
  - **Code check:** emergencies, other members, medicine changes, pregnancy, diagnosis and symptoms are handled in code before any model call.
  - **Post-answer checks:** every number must appear in a cited record; dose-change language and other members' names are blocked. An answer that fails is replaced by a safe fallback.
- **Audit**
  - Every response is recorded, including errors and timeouts.
  - The chat history shows only delivered replies.
  - The audit log records which records were read, not their values.

## How the chat answers

One question becomes one model request, plus at most two Band-history lookups (`api/app/chat/`):

1. **Code check** (`safety.py`). Emergencies, medicine changes, pregnancy, diagnosis, symptoms and questions about other people are answered by fixed text, and escalated where needed. The model is never called for these.
2. **Context** (`context.py`). The member's record goes to the model with no names or IDs:
   - a summary of what data exists and what doesn't
   - today's action and its reasons
   - the protocol
   - the latest two blood panels
   - YouAge and intake answers
   - the last 30 days of Band data

   Every item carries a source ID.
3. **Model call** (`llm.py`, prompt included). It goes through LiteLLM, so any provider works. Switch provider by changing `LLM_MODEL`, e.g. `anthropic/claude-haiku-5-5`, `openai/<model>`, `gemini/<model>`, `bedrock/<id>`, `ollama/<model>`, or any OpenAI-compatible server via `LLM_API_BASE`.
   - The fixed rules come first, then the member record. Providers that cache prompt prefixes can reuse the rules across all members. Where the model supports explicit cache breakpoints (Anthropic, detected through LiteLLM's model list), two are placed: after the rules, shared by every member, and after the member's record, reused across that member's questions and tool rounds.
   - The reply is a JSON object: `status`, `answer`, `cited_ids`, `safety_flag`.
     - It's requested through `response_format` where the model supports it. Set `LLM_STRUCTURED_OUTPUT=false` for models that reject it, including Anthropic Haiku 5.5 and Opus 5.5 (LiteLLM sends it to Anthropic as a forced tool call, which that model refuses); the live deploy uses `false`.
     - The prompt describes the format either way, and the parser tolerates code fences.
   - For dates older than 30 days the model may call `get_band_history`. The tool always reads the signed-in member, never a member the model names, and is capped at 92 days per call and 2 calls per question. After 2 calls the next request disallows tools, so the model must answer.
   - One deadline covers all rounds. Settings a provider doesn't support are dropped rather than raising an error (`drop_params`).
   - Privacy: LiteLLM telemetry and its prompt/response logging are off, and its model price list loads from the bundled copy, so nothing is fetched at startup.
4. **Post-answer checks** (`safety.py`).
   - Every cited ID must exist.
   - Every number must appear in a cited record.
   - No dose-change language, and no other member's names.

   A failed check, a model refusal or malformed output gives the member a safe fallback reply. A `safety_flag` from the model escalates to the physician.

The default `LLM_MODEL` is `anthropic/claude-haiku-5-5`, chosen for cost and speed; the answers are short and grounded in a supplied record, and the safety checks run in code either way. Changing it needs only `LLM_MODEL` and that provider's key.

## Deploying to Railway

Railway runs one project with three services: **Postgres**, **api** (Root Directory `/api`) and **web** (Root Directory `/ui`).

| Service | Variables |
|---|---|
| api | `DATABASE_URL=${{Postgres.DATABASE_URL}}`, `CORS_ORIGINS=["https://<web domain>"]`, `SEED_ON_START=true`, `LLM_PROVIDER=litellm`, `LLM_MODEL`, `LLM_API_KEY` |
| web | `VITE_API_URL=https://<api domain>` (inlined at build time) |

The web image builds the bundle with Node, then serves only static files from nginx on `$PORT`, with no Node at runtime. Hashed assets are cached for a year and `index.html` is never cached.

On start, the API container runs `alembic upgrade head`, then the seed loader if `SEED_ON_START=true` (safe to re-run), then uvicorn.

After changing dependencies, regenerate the API image's `requirements.txt` with:

```bash
uv export --no-dev --no-hashes --format requirements-txt -o requirements.txt
```

## API overview

All member endpoints read the member from the `X-Member-Id` header. In this demo the member switcher stands in for login; in production that header would come from an auth token instead.

| Method | Path | |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/api/v1/members` | Switcher list (first and last name only) |
| GET | `/api/v1/me/today?as_of=` | Today's action, evidence, notes, escalations |
| GET | `/api/v1/me/band?start=&end=&metrics=` | Band readings (92-day cap) |
| GET | `/api/v1/me/biomarkers` · `/protocol` · `/youage` · `/intake` · `/escalations` | Records |
| POST / GET | `/api/v1/chat/sessions` | Create / list sessions |
| GET / DELETE | `/api/v1/chat/sessions/{id}` | History (delivered turns only) / soft delete |
| POST | `/api/v1/chat/sessions/{id}/queries` | Ask a question (idempotent on `client_query_id`) |
| POST | `/api/v1/chat/queries/{id}/retry` | Retry a failed question |

## Not done yet

- Choosing the model by running the chat test set against the candidate models (any provider).
- A live run against the real API. Every test so far uses a fake client.
- Results for the chat test set.
- The one-page note, including how this scales to 5,000 members.
- Real authentication and a physician console. Escalations are recorded, but nothing is sent yet.

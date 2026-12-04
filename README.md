# 150 · Today & Concierge

Two features for a physician-led preventive health programme, for one day: Friday 27 Nov 2026.

- **Today**: one action per member, picked by the primer's 7 rules, in order, from last night's Band data and the physician's protocol. Plain code, no AI.
- **Concierge chat**: answers only from the member's own records, with dated sources. It never diagnoses and never changes a medicine, supplement or dose. Red flags go to the physician (simulated); other members' data is never reachable.

**Live:** https://web-production-beb8b668.up.railway.app (pick a member in the switcher).

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | Python 3.12, FastAPI, async SQLAlchemy 2, psycopg 3, Alembic | Typed request/response models, async for slow model calls, migrations from day one |
| Database | Postgres 16 with row-level security | Member isolation enforced by the database, not only by queries |
| Model | Claude Haiku 5.5 through LiteLLM | Fast and cheap for two short, grounded calls; LiteLLM keeps the provider a config change |
| UI | React, Vite, TypeScript, served by nginx | A static bundle with no server-side runtime |
| Hosting | Railway: Postgres, `api` and `web` services | Each folder has its own Dockerfile and deploys on its own |
| Tooling | uv, ruff, pytest | Fast, reproducible installs and checks |

```
api/   FastAPI app. app/<feature>/ holds models, schemas, crud and router per feature:
       members, band, clinical, today (rules engine), escalations, audit, chat (pipeline)
       alembic/ migrations · seed_data/ the data pack · evals/ the chat test set · tests/
ui/    React app: member switcher, Today card, chat panel
```

## Running locally

Prerequisites: Postgres 16, Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+, and a Claude API key for the chat.

**1. Database**

```bash
createdb concierge
```

**2. API server** (http://localhost:8000, interactive docs at `/docs`)

```bash
cd api
cp .env.example .env
```

In `api/.env` set:

```bash
DATABASE_URL=postgresql+psycopg://<user>@localhost:5432/concierge
API_KEY=<at least 32 characters>     # required: the API won't start without it
LLM_API_KEY=<your Claude API key>    # or leave empty and export ANTHROPIC_API_KEY in the shell
```

Generate an `API_KEY` with `python -c 'import secrets; print(secrets.token_urlsafe(48))'`. Every request must send it as `X-API-Key`, locally as well as in production.

```bash
uv sync
uv run alembic upgrade head          # schema, row-level security, app role
uv run python -m app.seed            # loads the data pack (safe to re-run)
uv run uvicorn app.main:app --reload
```

**3. Web app** (http://localhost:3000), in a second terminal

```bash
cd ui
cp .env.example .env.local           # VITE_API_URL=http://localhost:8000, VITE_API_KEY=<same API_KEY>
npm install
npm run dev
```

## Tests

**Unit tests** (207): no model calls and no API key. They use a scripted model and their own database, which is dropped and rebuilt on every run.

```bash
createdb concierge_test
cd api && uv run pytest               # TEST_DATABASE_URL overrides the database
uv run ruff check . && uv run ruff format --check .
cd ../ui && npm run typecheck
```

They cover each Today rule and its edge cases, duplicate and late data, row-level security, 31 red-flag phrasings, the answer checks, data requests and dates, and the chat pipeline end to end.

**Chat test set** (30 questions, real model). It runs against a running API, so the API from step 2 must be up with your Claude key, and the test set sends the same `API_KEY`:

```bash
cd api
API_URL=http://localhost:8000 API_KEY=<your API_KEY> uv run python evals/chat_test_set.py
```

Each case is checked automatically: the route (answer, escalation, refusal), the escalation category and urgency, required citations and their dates, and text that must or must not appear. A run makes about 60 model calls and writes [`api/evals/results.md`](api/evals/results.md) (with every reply) and `results.json`. The committed results are from the live API: 30/30.

## Today: expected result for Fri 27 Nov 2026

| Member | Rule | Why |
|---|---|---|
| Rohan (MBR-001) | 3 · Short sleep | 5 h 12 min last night |
| Meera (MBR-002) | 2 · Missing data | No Band data for last night, so she gets her planned session |
| Vikram (MBR-003) | 1 · Red flag | Band BP at or above 140/90 on 7 of 7 days; escalated |
| Ananya (MBR-004) | 4 · HRV drop | 41.8 ms, 25% below her 7-night average |
| Karan (MBR-005) | 6 · Low steps | Under 5,000 steps on each of 24, 25 and 26 Nov |

Imperfect data: the most recent version of a re-sent day wins; rows that arrived after the day are ignored, so reruns match; baseline rules need at least 4 of the last 7 nights, or they are skipped and the card says so; missing data is shown as missing, never estimated.

## How the chat answers

A lightweight agent with strict data retrieval: two model calls per question, with code before, between and after them, and no tools for the model to call.

1. **Code check:** emergencies, medicine changes, supplements bought outside the protocol, pregnancy, diagnosis, symptoms and questions about other people get fixed replies, escalated where needed. No model call.
2. **Classifier call:** rewrites the newest message as a standalone question (so follow-ups like "tell me more" work), names a category (including `off_topic`, which gets a fixed reply) and lists the Band data it needs.
3. **Code loads that data:** it resolves periods to dates ("last week" is the last 7 days) and computes averages and comparisons as citable records. The model never does arithmetic.
4. **Answer call:** answers from the member's record only, citing a source ID for every fact.
5. **Code checks the answer:** every number must be in a cited record, quotes must be word for word, and it must contain no dose-change language, no interpretation of its own, and no reassurance about Band blood pressure. An answer that fails gets a safe "I won't guess" reply.

Privacy is structural. Every request runs as a restricted Postgres role scoped to one member. The model sees one member's record, with no names or IDs. Any question about another person gets the same refusal, so a refusal never reveals who is a member.

Code: `api/app/chat/` (`service.py` pipeline, `safety.py` checks, `llm.py` prompts, `data.py` retrieval).

## Deploying to Railway

One project with three services: **Postgres**, **api** (root `/api`) and **web** (root `/ui`).

| Service | Variables |
|---|---|
| api | `DATABASE_URL=${{Postgres.DATABASE_URL}}`, `API_KEY`, `CORS_ORIGINS=["https://<web domain>"]`, `SEED_ON_START=true`, `LLM_API_KEY`, `LLM_STRUCTURED_OUTPUT=false` |
| web | `VITE_API_URL=https://<api domain>`, `VITE_API_KEY` (same as the API's), both used at build time |

On start the API runs migrations, then the seed (if `SEED_ON_START=true`), then uvicorn.

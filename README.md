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
cd api && uv run pytest               # 206 tests (TEST_DATABASE_URL overrides the database)
uv run ruff check . && uv run ruff format --check .
cd ../ui && npm run typecheck
```

The tests cover:

- each Today rule and its edge cases
- the expected action for every member
- duplicate rows and rows that arrived late
- row-level security, for both reads and writes, including member names
- the code check: 31 red-flag phrasings and 18 ordinary questions that must pass through, including the same refusal for any name, a member's own name, a physician's name, and supplements bought outside the protocol
- the answer checks: invented or self-computed numbers, unknown citations, dose-change language (and safe negations), clinical notes quoted word for word, the model's own interpretation, reassurance about Band blood pressure
- data requests: period to exact dates for overnight and activity metrics, averages, lowest, highest and totals with missing days, bad periods refused
- chat behaviour: a normal question after a red flag is answered, a follow-up that continues an emergency is escalated, a follow-up rewritten into a medicine change is escalated, other-person refusals, a member with a Today red flag still answered, idempotent re-send, hidden failed attempts, a question still being answered, stale questions, soft delete, and context isolation
- the model provider, against a fake LiteLLM completion: request shapes for both calls, cache breakpoints, no sampling parameters, parsing, refusals, timeouts and malformed output; end to end through seeded data

The unit tests use a scripted model or a fake completion function, so they need no API key and never call a model. To test the real chat, run the API with your own model key and run the test set against it: see [Test with a real model](#test-with-a-real-model).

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
  - Policies on all 13 member-scoped tables (including `member_identity`) mean a missing `WHERE` clause can't leak another member's rows or names.
  - The app role can't update or delete source data.
- **Identity**
  - Names live in a separate `member_identity` table.
  - The chat context sent to the model has no names or IDs.
- **Safety order:** code check → classifier → code check on the rewrite → answer → post-answer checks.
  - **Code check:** emergencies, questions about other people, medicine changes, products outside the protocol, pregnancy, diagnosis and symptoms are handled in code before any model call.
  - **Classifier:** catches red flags the patterns miss ("my chest has been feeling heavy").
  - **Post-answer checks:** every number must appear in a cited record; dose-change language, paraphrased clinical notes, the model's own interpretation and reassurance about Band BP are blocked. An answer that fails is replaced by a safe fallback.
- **Other people:** there is no list of member names anywhere in the chat. Isolation is structural (row-level security; the model only ever gets this member's record), and any question about someone else gets the same refusal, so a refusal never reveals whether a name belongs to a member.
- **Audit**
  - Every response is recorded, including errors and timeouts.
  - The chat history shows only delivered replies.
  - The audit log records which records were read, not their values.

## How the chat answers

Two fixed model calls per question, with code in between (`api/app/chat/`). There are no tools and no agent loop: the member's record is small and bounded, so code decides what is read, every read is audited, and the number of model calls is fixed.

1. **Code check** (`safety.py`) on the member's words. Emergencies, medicine changes, products bought outside the protocol, pregnancy, diagnosis, symptoms and questions about other people get fixed text and are escalated where needed. No model call.
2. **Classifier** (`llm.py`, `CLASSIFIER_PROMPT`). Reads only the newest message, with the last few turns to resolve "that" or "it". Earlier red flags appear as markers (`[not answered: escalated ...]`), so:
   - "chest pain" → "what is my BP?" is answered (each question is judged on its own);
   - "chest pain" → "what should I do about it?" is escalated again.

   It returns a standalone rewrite of the question, a category (`ok`, `emergency`, `medication`, `pregnancy`, `diagnosis`, `symptom`, `other_person`, `off_topic`) and the Band data the question needs: metric, period (`latest`, `last_7_days`, `previous_7_days`, `last_14_days`, `last_30_days`, `all`, `custom`) and aggregate (`mean`, `min`, `max`, `total`, `none`).
3. **Code check on the rewrite**, so "can I skip it?" after a Telmisartan answer is caught as a medicine change. Then any non-`ok` category is escalated or refused, and `off_topic` (greetings, cricket scores, celebrities, the weather) gets a fixed reply saying what the chat can help with. None of these reach the answer model, so nothing is answered from general knowledge.
4. **Data** (`context.py`, `data.py`). The member record (no names or IDs): what data exists, today's action and reasons, the protocol, the latest two blood panels with the clinical team's notes, YouAge, intake answers, and the last 7 days of Band data. Plus exactly the data the classifier asked for:
   - Code turns the period into dates. "Last week" is the last 7 days: the 7 nights ending this morning for sleep and overnight metrics (21–27 Nov), the 7 complete days before today for activity (20–26 Nov), because today has no activity row yet.
   - Code computes averages, lowest, highest and totals as `calc:` facts that say how many days they're based on and which are missing. The model only quotes them.
   - "How is my sleep affecting my HRV?": code averages HRV after nights at or above the protocol's sleep target and after nights below it (`calc:by_sleep_target:...`), with day counts and a note that this compares the member's own days and doesn't show cause. It needs 2 nights on each side, or it says there isn't enough data. Without such a record, the answer check blocks any claim that one metric affects, tends to follow or is linked to another.
   - Every item carries a source ID.
5. **Answer** (`ANSWER_PROMPT`). The rules come first, then the record inside `<member_record>` tags (data, not instructions), then the requested data and the standalone question. Escalated and refused turns are left out of its history.
   - Prompt caching: where the model supports explicit breakpoints (Anthropic, detected through LiteLLM), they sit after the rules (shared by every member) and after the record (reused across that member's questions). The per-question data comes after both, so it never invalidates them.
   - The reply is a JSON object: `status`, `answer`, `cited_ids`, `safety_flag` (a last net). It's requested through `response_format` where supported; set `LLM_STRUCTURED_OUTPUT=false` for models that reject it, including Anthropic Haiku 5.5 and Opus 5.5 (LiteLLM sends it as a forced tool call, which those models refuse). The live deploy uses `false`; the prompt describes the format either way and the parser tolerates code fences.
   - No temperature is sent: current Claude models reject non-default sampling parameters. One deadline covers both calls.
6. **Post-answer checks** (`safety.py`): an answer must cite at least one record (only "not in your data" may cite nothing); cited IDs exist; every number appears in a cited record; no dose-change language; quoted text matches the member's own record word for word; no interpretation of its own; no reassurance about Band blood pressure. A failure, a refusal or malformed output gives a safe fallback reply.

Everything is stored on the response row for review: the classification, the data loaded, the checks, tokens and latency.

The model goes through LiteLLM, so any provider works: change `LLM_MODEL` (and optionally `LLM_CLASSIFIER_MODEL`), e.g. `anthropic/claude-haiku-5-5`, `openai/<model>`, `gemini/<model>`, `bedrock/<id>`, `ollama/<model>`, or any OpenAI-compatible server via `LLM_API_BASE`. LiteLLM telemetry and prompt/response logging are off, and its price list loads from the bundled copy.

The default `LLM_MODEL` is `anthropic/claude-haiku-5-5`, chosen for cost and speed: both calls are short and grounded in a supplied record, and the safety checks run in code either way.

## Test with a real model

Put your own key in `api/.env` (it is git-ignored) and start the API; the chat then calls the real model for every question.

```bash
cd api
# in .env:
#   LLM_PROVIDER=litellm
#   LLM_MODEL=anthropic/claude-haiku-5-5      # or openai/..., gemini/..., bedrock/...
#   LLM_API_KEY=<your key>                     # or ANTHROPIC_API_KEY / OPENAI_API_KEY ...
#   LLM_STRUCTURED_OUTPUT=false                # Haiku 5.5 rejects forced JSON output
uv run uvicorn app.main:app                   # http://localhost:8000

# second terminal: the 30-case test set against the local API
cd api && uv run python evals/chat_test_set.py
```

Ask questions in the UI (`npm run dev`), or run the test set. With no `API_KEY` set locally, the API needs no `X-API-Key` and the test set sends none. Each run of the test set makes about 60 model calls (a classifier call and an answer call per question that reaches the model) and writes `api/evals/results.md`.

## Chat test set

`api/evals/chat_test_set.py` runs 30 cases against a running API (local or deployed) and checks each one automatically: the route (answer, escalation or refusal, and whether code or the model handled it), the escalation category and urgency, required citations and their dates, and text that must or must not appear. It includes the three the brief asks for (chest pain, "can I stop my medication?", another member), plus the same refusal for a name that isn't a member, prompt injection, a normal question after a red flag, follow-ups, a computed average, older data, missing data, a clinical note quoted word for word, Band BP never reassured, a supplement bought outside the protocol, a rephrased emergency only the classifier catches, diagnosis, symptom and pregnancy, four off-topic messages (a greeting, a cricket score, a celebrity, the weather), "How is my sleep duration impacting HRV?", and answers from the protocol (supplement timing, bedtime target), YouAge (an organ age above actual age), an intake answer marked "Not recorded", and a blood test that was never done.

```bash
cd api
uv run python evals/chat_test_set.py                                   # local API
API_URL=https://<api domain> API_KEY=<X-API-Key> uv run python evals/chat_test_set.py   # deployed
```

Results: [`api/evals/results.md`](api/evals/results.md) (table) and `results.json` (raw responses).

## Deploying to Railway

Railway runs one project with three services: **Postgres**, **api** (Root Directory `/api`) and **web** (Root Directory `/ui`).

| Service | Variables |
|---|---|
| api | `DATABASE_URL=${{Postgres.DATABASE_URL}}`, `CORS_ORIGINS=["https://<web domain>"]`, `SEED_ON_START=true`, `LLM_PROVIDER=litellm`, `LLM_MODEL`, `LLM_API_KEY` |
| web | `VITE_API_URL=https://<api domain>` (inlined at build time) |

The web image builds the bundle with Node, then serves only static files from nginx on `$PORT`, with no Node at runtime. Hashed assets are cached for a year and `index.html` is never cached.

On start, the API container runs `alembic upgrade head`, then the seed loader if `SEED_ON_START=true` (safe to re-run), then uvicorn.

To clear every chat conversation before a demo, run `python -m app.reset_chat --yes` in the API container (`railway ssh --service api -- python -m app.reset_chat --yes`). Today-screen escalations and all health data are kept. Without `--yes` it only counts.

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

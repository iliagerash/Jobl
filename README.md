# Jobl

FastAPI service for job postings. It cleans HTML descriptions, finds expiry dates and application emails, picks one of 22 categories, makes the vector for semantic search, matches a normalized job title (the "keyword") and predicts pay where none is stated.

A sync worker pulls every job from the Parser's export API into PostgreSQL.

## Who calls it

- **The Parser**, `POST /v1/process`, for jobs of destinations with the JoblAI switch on. It stores the results and hands them to the boards.
- **The boards' vector runner** (`ops/vectors.mjs` of Workus, MyCarriera and Empleos), `POST /v1/embed`, for employer jobs and resumes, which don't come through the Parser.

### Memory (4 workers)

| Component | Per worker | Purpose |
|---|---|---|
| Bi-encoder (ONNX) | ~2.5 GB | 1024-dim vectors |
| LightGBM categorizer | ~13 MB | One of 22 categories |
| New categorizers, job titles and pay models | no more than the old ones in total (measured in D14) | Their big arrays exist once in memory for all workers |

The new models are read by `app/services/model_file.py`, which maps the arrays from the file instead of copying them. **Never copy a new model over a file the running API uses** (`cp`, `scp`): write it next to it and rename it (`mv`), as the training scripts do. Otherwise the API can crash.

---

## Table of Contents

- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [API Endpoint](#api-endpoint)
  - [`POST /v1/embed`](#post-v1embed)
  - [`POST /v1/process`](#post-v1process)
- [Processing Pipeline](#processing-pipeline)
- [Graceful Degradation](#graceful-degradation)
- [Database](#database)
- [Setup](#setup)
- [Configuration](#configuration)
- [Running Locally](#running-locally)
- [Migrations](#migrations)
- [Categorizer Training](#categorizer-training)
- [Job titles](#job-titles)
- [Pay prediction](#pay-prediction)
- [Keyword Taxonomy](#keyword-taxonomy)
- [Manual Labelling](#manual-labelling)
- [Sync Worker](#sync-worker)
- [Production Deployment](#production-deployment)
  - [Deploying updates / restarting](#deploying-updates--restarting)

---

## Architecture

```
POST /v1/process
      │
      ├─ Language detection (langid)
      ├─ Description cleaning (BeautifulSoup + custom rules)
      ├─ EN/FR only
      │     ├─ Expiry date
      │     └─ Application email, masked as ***email_hidden***
      ├─ EN, DE, FR, ES and GR (without the new models: EN/FR only)
      │     ├─ Category (22 categories), unless the caller sends category_id
      │     └─ Job title of the category
      │   Other languages: original_category passed through
      ├─ Pay prediction (one model per country), unless pay is stated
      └─ Embedding (bi-encoder ONNX, 1024-dim vector)
```

```
POST /v1/embed
      │
      ├─ Embedding (bi-encoder ONNX, 1024-dim vector)
      └─ Job title; the new categorizer first finds the category if none is sent
```

The bi-encoder, the categorizer and the pay models are **optional**. Without one, the API still answers and its fields are `null`.

---

## Project Structure

```
Jobl/
├── app/
│   ├── main.py                  # FastAPI app, lifespan (model loading)
│   ├── core/config.py           # Settings (pydantic-settings, .env)
│   ├── db/                      # SQLAlchemy base, engine and session
│   ├── models/                  # jobs, categories, category_map, countries, keywords, source_countries, sync_state
│   ├── services/
│   │   ├── language.py          # langid-based language detection
│   │   ├── cleaner.py           # HTML cleaner + expiry extractor
│   │   ├── categorizer.py       # LightGBM job categorizer
│   │   ├── biencoder.py         # vectors (ONNX)
│   │   ├── job_titles.py        # Job title of an ad, from the reviewed list
│   │   ├── pay_predictor.py     # Pay prediction
│   │   ├── ad_models.py         # Asks these models for /v1/process and /v1/embed
│   │   ├── model_file.py        # Model files shared by all workers
│   │   └── salary_predictor.py  # Old pay prediction
│   └── api/v1/                  # health.py, process.py, embed.py
├── sync/
│   ├── worker.py, main.py       # jobl-sync: the Parser's export API → jobs
│   └── language_backfill.py     # jobl-sync-language-backfill
├── alembic/versions/            # migrations (linear chain)
├── labelling/                   # labelling web app (port 8002)
├── scripts/                     # training (categories, job titles, pay), labelling, keywords, endpoint tests
├── ml/scripts/                  # keyword taxonomy, ONNX export
├── sql/                         # seeds: categories (22), countries, source_countries, category_map.csv
├── ops/                         # the owner's runbooks
├── deploy/                      # systemd unit
└── pyproject.toml
```

---

## API Endpoint

### `POST /v1/embed`

Generates a 1024-dim embedding vector for a job or resume and matches the nearest keyword.

#### Request

```json
{
  "title": "Senior Software Engineer",
  "description": "...",
  "type": "resume",
  "language": "en",
  "country": "AU",
  "category_id": 4
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `title` | string (1–512 chars) | yes | Job title or resume position |
| `description` | string | no | Raw HTML or plain-text body |
| `type` | `"job"` \| `"resume"` | no | Controls the embedding prefix (default: `"job"`) |
| `language` | string | no | ISO 2-letter language code; auto-detected if omitted |
| `country` | string | no | ISO 2-letter country code |
| `category_id` | int | no | The title is picked from this category. Left out, the new categorizer decides from title and description |

#### Response

```json
{
  "embedding": [0.012, -0.034, "..."],
  "language": "en",
  "keyword": {
    "canonical_id": 18,
    "title": "Software Engineer",
    "distance": 0.2341
  }
}
```

| Field | Type | Description |
|---|---|---|
| `embedding` | array | 1024-dim float vector |
| `language` | string \| null | Detected or provided language code |
| `keyword` | object \| null | `{canonical_id, title, distance}` — the job title, null if none is sure enough; `distance` as in `/v1/process` |

---

### `POST /v1/process`

#### Request

```json
{
  "title": "Senior Software Engineer - Full Time #ABC123",
  "description": "<div><p>Apply by April 30 2026. Send resume to jobs@example.com</p></div>",
  "original_category": "Technology",
  "country_code": "AU",
  "city_title": "Sydney",
  "region_title": "New South Wales",
  "company_name": "Acme Corp",
  "contract": "permanent",
  "is_remote": false,
  "salary_min": null,
  "salary_max": null,
  "salary_period": null,
  "destination": "au.workus.org"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `title` | string (1–512 chars) | yes | Raw job title from source |
| `description` | string | yes | Raw HTML job description |
| `original_category` | string | no | Source category label; passed through for languages without a categorizer |
| `category_id` | int | no | The caller's category, returned as it is. **Leave it out to let the categorizer decide** |
| `country_code` | string | no | ISO 2-letter country code (`GB`, not `UK`); needed for the pay prediction |
| `city_title` | string | no | City name (improves the pay prediction) |
| `region_title` | string | no | Region/state name |
| `company_name` | string | no | Company name, for the new pay prediction |
| `contract` | string | no | Contract type (permanent, contract, etc.) |
| `is_remote` | bool | no | Whether the job is remote (default: false) |
| `salary_min` | float | no | Stated salary min (if present, salary prediction is skipped) |
| `salary_max` | float | no | Stated salary max |
| `salary_period` | string | no | Salary period (hour, day, week, month, year) |
| `destination` | string | no | Target job board domain (not used) |

#### Response

```json
{
  "title_normalized": "Senior Software Engineer - Full Time #ABC123",
  "description_clean": "<p>Apply by April 30 2026. Send resume to ***email_hidden***</p>",
  "application_email": "jobs@example.com",
  "expiry_date": "2026-04-30",
  "category": {
    "id": 4,
    "title": "Information Technology",
    "confidence": 0.872
  },
  "embedding": [0.012, -0.034, ...],
  "keyword": {
    "canonical_id": 18,
    "title": "Software Engineer",
    "distance": 0.2341
  },
  "salary_prediction": {
    "salary_min": 91000.0,
    "salary_max": 120000.0,
    "salary_period": "yearly"
  }
}
```

| Field | Type | Description |
|---|---|---|
| `title_normalized` | string | The title as sent (the normalizer was removed; the field stays for the Parser) |
| `description_clean` | string | Cleaned HTML; email replaced with `***email_hidden***` |
| `application_email` | string \| null | Extracted email, or null |
| `expiry_date` | string \| null | ISO date (YYYY-MM-DD), or null if not found / non-EN/FR |
| `category` | object \| null | `{id, title, confidence}` — null if model not loaded |
| `embedding` | array \| null | 1024-dim float vector; null if bi-encoder not loaded |
| `keyword` | object \| null | `{canonical_id, title, distance}` — the job title, null if none is sure enough. With the new list `distance` is 0.8 × (1 − score), so 0 to 0.4 (MyCarriera hides titles above 0.42); with the old one it is the vectors' distance, up to 0.5 |
| `salary_prediction` | object \| null | `{salary_min, salary_max, salary_period}` — predicted salary range; null if salary already stated, country without a model, estimate not sure enough (new models), or model not loaded |

`category.confidence` of the new categorizers says how often such an answer is right: 0.8 means 8 times out of 10. Below 0.5 the ad goes to Other (22). Of the old one it is the softmax probability. It is `null` where no model ran.

For languages without a categorizer, `category` is `{"id": null, "title": "<original_category>", "confidence": null}` if `original_category` was provided.

`salary_prediction` is skipped when `salary_min > 0` is provided in the request (salary already stated). Supported countries: AU, CA, GB, SG, US, and DE with the new models. Period is `monthly` for SG, `yearly` for others.

---

## Processing Pipeline

### 1. Language Detection

Language is auto-detected from the job content — it is **not** an input parameter.

`app/services/language.py` uses `langid` to classify the title + description blob. Supported codes: `en`, `fr`, `de`, `es`, `pt`, `it`, `nl`, `da`, `uk`, `gr`.

Fallback chain:
1. `langid` detection (if result is in the allowlist)
2. Country-code lookup (e.g. US → `en`, DE → `de`, FR → `fr`)
3. Source DB name heuristic (e.g. `americas` → `es`)

For mixed-language countries (CA, CH, SG), langid result is used directly if in the allowlist, otherwise `None`.

### 2. Description Cleaning

`app/services/cleaner.py` applies an HTML normalization pipeline:

1. URL-decode injected markup
2. Strip JSON-style backslash escapes (`\"` → `"`)
3. Strip malformed sentinel blocks
4. Unwrap layout tags (`div`, `span`, `table`, `font`, `center`, `section`, …)
5. Strip all HTML attributes
6. Remove `<br>` inside bold tags
7. Unwrap nested bold tags
8. Merge consecutive bold headers
9. Promote standalone bold to `<h3>`
10. Wrap bare `<li>` elements (no parent `<ul>`) in `<ul>` before block-splitting
11. Collapse `<br>`-delimited content into `<p>` blocks
12. Promote leading bold in paragraphs to section headers
13. Fix invalid `<h3>` nested inside `<p>`
14. Unwrap double-nested `<p>`
15. Wrap bare text nodes in `<p>`
16. Remove duplicate consecutive `<h3>` headings
17. Remove UI navigation artifacts (see below)
18. Drop empty blocks
19. Enforce allowlist: `p`, `h2`, `h3`, `h4`, `ul`, `ol`, `li`, `strong`, `em`, `a`

**UI artifact removal** strips job-board chrome that leaks into descriptions — standalone paragraphs or headings matching patterns such as:

- Navigation: `Previous job Next job`, `Back to search results`
- Portal prompts: `Are you a [Company] Employee?`, `Open My Career Portal`, `Current Employees should apply …`
- Email widget: `Email This Job To`, `Your email is on its way…`, `Email has not been sent`
- Print notice: `Please print/save this job description …`
- Separator lines, job metadata labels, EEO codes

**Expiry extraction** (`extract_expiry` / `extract_expiry_raw`) uses two paths:

**Path 1 — `<span class="hl-date">` tags**: the raw HTML is searched first. Each tagged date is classified as either an application deadline or a non-deadline date (start date, contract end, etc.) by inspecting the preceding sibling text:
- Classified as **non-deadline** when preceded by: `start date`, `available from`, `begin on`, `end on`, `term start/end`, `fixed to` (fixed-term contract end), `date de début`, `du` (French range start), `entrée en fonction`, …
- All other tagged dates are classified as the application deadline.

**Path 2 — plain-text scan**: applied when no hl-date tag yields a deadline. Scans line by line for:
- Label-based: `Application deadline:`, `Closing date:`, `Closing`, `Closing on:`, `Close date:`, `Posting End Date:`, `Job Posting End Date:`, `Apply by date:`, `Open until:`, `Prior to`, `Application window close`, `Fin de l'affichage`, and French equivalents (`Date limite pour postuler:`, `Date de clôture:`, `Date d'affichage:`, `Période d'inscription:`, `Avant le`, …)
- Inline prose: `posting will close on …`, `posting will expire on or before …`, `apply by April 1, 2026`, `submit a résumé by …`
- French date ranges: `Du 2026-02-26 au 2026-03-15` (the `au` date is extracted as the deadline)
- Date formats: `YYYY-MM-DD`, `MM/DD/YYYY`, `DD/MM/YYYY`, `Month D, YYYY`, `D Month YYYY`, `D mois AAAA`, `M/D/YY` (2-digit year interpreted as 20xx)

**HTML formatting guards** prevent non-deadline bold text from being incorrectly split into separate paragraphs:
- `_is_section_header` skips strings containing `@` (emails), `#` followed by digits (reference codes like `#11-26`), or matching phone number patterns.
- `_MID_SENTENCE_ENDS_RE` blocks mid-sentence bold tags (preceded by articles/prepositions) from triggering a paragraph flush.
- Bold inside `<li>` is never promoted to `<h3>`.

`extract_expiry` returns an ISO date for future deadlines, `"expired"` for past dates, or `None`. `extract_expiry_raw` always returns the date regardless of whether it has passed (used when building training data).

### 3. Email Extraction and Masking (EN/FR only)

A regex (`[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}`) scans the description for candidate emails. Extraction uses two strategies, tried in order:

1. **`<span class="hl-email">` tags** — the raw HTML is searched first. The tag's parent element text plus the immediately preceding sibling element text are checked against an exclusion list.
2. **Plain-text fallback** — scans the cleaned description plain text; requires apply/submit/CV keywords within 250 chars and absence of exclusion keywords within the same window (checked backward-only so boilerplate after the email does not suppress it).

**Exclusion keywords** (email is skipped when these appear in context):
- Accommodation / accessibility language (`accommodation`, `disability`, `handicap`, `accessibility`, …)
- Fraud / data-privacy notices (`fraud`, `scam`, `GDPR`, `CCPA`, `privacy notice`, …)
- EEO boilerplate (`equal employment opportunity`, `institutional equity`)
- Explicit rejection: `not accept[ing] applications via/by/through email`

**Local-part exclusions** suppress the email regardless of context: `noreply`, `donotreply`, `support`, `helpdesk`, `fraud`, `scam`, `eeo`, …

The first accepted email is returned as `application_email`; all occurrences are replaced with `***email_hidden***` in the HTML output.

### 4. Category, job title and pay

**New models** (`CATEGORIZER_MODEL_DIR`, `JOB_TITLES`, `SALARY_MODELS_DIR`): `app/services/ad_models.py` asks them, for both endpoints. See [Categorizer Training](#categorizer-training), [Job titles](#job-titles) and [Pay prediction](#pay-prediction). An ad whose category isn't sure is compared with the whole title list, with a stricter limit.

**Old categorizer** (EN/FR only): used without `CATEGORIZER_MODEL_DIR`, or for a language whose file is missing there. `app/services/categorizer.py` wraps a pickled artifact (TF-IDF vectorizer + native LightGBM booster) trained to classify into 22 categories.

Input text: `f"{title} {title} {title} {description_plain}"` — the raw title is repeated 3× to amplify its signal relative to the full description.

Returns `{"id": N, "title": "...", "confidence": 0.xx}` where `confidence` is the softmax probability of the winning class. Returns `None` when `CATEGORIZER_MODEL_PATH` is not set.

---

## Graceful Degradation

| Condition | Behaviour |
|---|---|
| No new categorizer for EN or FR | The old one answers; `category: null` if `CATEGORIZER_MODEL_PATH` isn't set either |
| No new categorizer for DE, ES or GR | `original_category` passed through |
| `JOB_TITLES` not set, or its model fails to load | EN/FR: nearest row of `keywords`; others: `keyword: null` |
| `SALARY_MODELS_DIR` not set or empty | The old pay models answer |
| `BIENCODER_MODEL_PATH` not set | `embedding: null`, `keyword: null` |
| `INTELLIGENCE_MODELS_PATH` not set | `salary_prediction: null` |
| Any model fails to load at startup | App starts; error logged; the old model answers, or the field is `null` |
| Other language detected | Description cleaned, vector made; `original_category` passed through if provided |
| No email found in description | `application_email: null` |
| Expiry date not found or past | `expiry_date: null` |
| Salary already stated (`salary_min > 0`) | `salary_prediction: null` (skipped) |
| Country not supported for salary (NZ, ZA) | `salary_prediction: null` |
| No matching keyword within distance 0.5 | `keyword: null` |

---

## Database

PostgreSQL. Schema managed by Alembic.

### Tables

| Table | Description |
|---|---|
| `jobs` | Synced job postings (title, description, location, salary, AI fields, predictions) |
| `keywords` | Normalized job title taxonomy (1,391 canonical titles in en, most also in fr and gr, with embeddings) |
| `job_keywords` | Junction table: job → nearest keyword with distance |
| `categories` | 22 categories (id, title) |
| `category_map` | Maps source category strings → local `category_id` |
| `countries` | Country lookup (code, name, alternate_names, language_codes) |
| `source_countries` | Parser market → country/currency/config mapping; new Parser markets are added by `jobl-sync` |
| `sync_state` | Sync cursor: last synced job ID per (source_db, destination) pair |

### Migrations

A linear chain. Current head: `b7d8e9f0a1c2` (drop_revenue_skills_resumes).

---

## Setup

**Requirements**: Python 3.12, PostgreSQL 17+, Ubuntu 24.04 LTS

**System prerequisites**:

```bash
# Python build tools + LightGBM runtime dependency
sudo apt install -y python3.12-venv python3.12-dev libgomp1

# pgvector extension (required for embedding columns)
sudo apt install -y postgresql-17-pgvector
# Then enable it in the database (must be done as postgres superuser):
sudo -u postgres psql -d jobl -c "CREATE EXTENSION IF NOT EXISTS vector"
```

```bash
cd Jobl
python3 -m venv .venv
source .venv/bin/activate

# Production install
pip install -e .

# Development install (adds pytest)
pip install -e ".[dev]"

# Copy and edit environment
cp .env.example .env
$EDITOR .env

# Run migrations
alembic upgrade head

# Seed reference data
psql $DATABASE_URL < sql/seed_categories.sql
psql $DATABASE_URL < sql/seed_countries.sql
psql $DATABASE_URL < sql/seed_source_countries.sql
psql $DATABASE_URL -c "\copy category_map (original_category, category_id) FROM 'sql/category_map.csv' CSV HEADER"
```

### Dependency scopes

| Scope | Command | Includes |
|---|---|---|
| Production | `pip install -e .` | API, sync worker, training scripts, test endpoint script |
| Development | `pip install -e ".[dev]"` | Production + pytest |
| Scripts | `pip install -e ".[scripts]"` | Production + anthropic (`label_ads.py`) and optuna (`tune_categorizer.py`) |

---

## Configuration

All settings are read from environment variables (or `.env`).

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/jobl` | PostgreSQL connection URL |
| `APP_NAME` | `"Jobl API"` | OpenAPI title |
| `APP_VERSION` | `"0.1.0"` | OpenAPI version |
| `API_PREFIX` | `"/v1"` | URL prefix for all routes |
| `CATEGORIZER_MODEL_PATH` | — | Path to `categorizer.pkl` artifact |
| `BIENCODER_MODEL_PATH` | — | Path to bi-encoder ONNX directory (e.g. `models/biencoder-onnx`) |
| `INTELLIGENCE_MODELS_PATH` | — | Path to the directory with the pay models `salary_{CC}.pkl` (e.g. `models`) |
| `CATEGORIZER_MODEL_DIR` | — | Folder with one categorizer per language, `models/categorizer` |
| `JOB_TITLES` | `false` | Job titles from the reviewed list, by `JOB_TITLES_PATH` (default `models/job_titles.pkl`) |
| `SALARY_MODELS_DIR` | — | Folder with one pay model per country, `models/salary` |
| `VERIFIED_LABELLING` | `false` | Labelling UI: show only `verified=true` rows when `true` |

**Sync worker only:**

| Variable | Default | Description |
|---|---|---|
| `PARSER_EXPORT_TOKEN` | — | jobl-sync's own token for the Parser's export API |
| `PARSER_EXPORT_URL` | `https://139.162.187.215:8443` | The export API |
| `PARSER_CA_FILE` | `sync/parser-ca.pem` | The Parser's CA |
| `EXPORT_DESTINATION` | `jobl.ai` | Destination tag written to `sync_state` |
| `SYNC_BATCH_SIZE` | `1000` | Jobs per sync batch |

---

## Running Locally

```bash
# Start API (degraded mode — no ML models)
uvicorn app.main:app --reload

# Test EN job (full pipeline)
curl -X POST http://localhost:8001/v1/process \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Software Engineer - Full Time #ABC123",
    "description": "<p>Apply by April 30, 2026. Email jobs@example.com</p>",
    "original_category": "Technology"
  }'

# Test FR job (expiry auto-detected)
curl -X POST http://localhost:8001/v1/process \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Ingénieur logiciel",
    "description": "<p>Date limite pour postuler: 2 avril 2026</p>"
  }'

# Test non-EN/FR (description cleanup only, category passed through)
curl -X POST http://localhost:8001/v1/process \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Softwareentwickler",
    "description": "<div><span>Wir suchen.</span></div>",
    "original_category": "IT"
  }'
```

### With ML models

Set `CATEGORIZER_MODEL_PATH`, `BIENCODER_MODEL_PATH` and `INTELLIGENCE_MODELS_PATH` in `.env`, then restart.

---

## Migrations

```bash
# Apply all pending migrations
alembic upgrade head

# Roll back one step
alembic downgrade -1

# Show migration history
alembic history

# Generate a new migration after model changes
alembic revision --autogenerate -m "describe change"
# Then review and trim the generated file before committing
```

> **Note**: Autogenerate detects all live DB differences. Always review the generated file and remove any unintended changes before applying.

---

## Categorizer Training

One model per language (`en`, `de`, `fr`, `es`, `gr`), trained on the ads in `category_labels` that Claude Haiku labelled. How the ads are chosen and labelled: `scripts/label_sample.py`, `label_ads.py` and `label_import.py`. Results: `DEV_PLAN.md`, D10.

### 1. Train

```bash
for l in en de fr es gr; do nice .venv/bin/python scripts/train_categorizer.py --lang $l; done
```

Writes `models/categorizer/<lang>.pkl` (about 17 MB) in 1 to 2 minutes per language. It's a linear model (`LinearSVC`) on words and on parts of words of 3 to 5 letters, from the title and the start of the text. 2,500 random ads are held back to turn the scores into a confidence: 0.8 means that about 8 of 10 such ads were right.

The files hold scikit-learn objects, so they need the version in `pyproject.toml` that trained them. After changing that version, train again.

### 2. Score

```bash
.venv/bin/python scripts/score_categorizer.py --limit 0.5
```

Compares the new models with `models/categorizer.pkl` and with the sources' own categories, on the test ads where Opus and Sonnet agree. Never tune on these ads.

`categorizer.pkl` is the old LightGBM model, trained by an older version of `train_categorizer.py` (commit `2392689`).

### 3. Activate the model

Set `CATEGORIZER_MODEL_DIR=models/categorizer` in `.env` and restart the API.

### 4. Evaluate against live data

With the API running, test categorization quality against random jobs from the database:

```bash
python scripts/test_process_endpoint.py --limit 100
python scripts/test_process_endpoint.py --limit 500 --url http://localhost:8001
```

Each row prints: job ID, latency, title, and ✓/✗ for email/expiry/category. Final summary shows hit rates and average latency.

```
[ 1/100] id=12345   142ms | 'Software Engineer - Full Time' | email=✗ expiry=✗ category=Information Technology
...
─────────────────────────────────────
Results (100 jobs)
─────────────────────────────────────
  OK:            98 / 100
  Errors:        2
  With email:    12 (12.0%)
  With expiry:   8 (8.0%)
  With category: 95 (95.0%)
  Avg latency:   138ms
─────────────────────────────────────
```

---

## Labelled ads for five languages

In progress (`DEV_PLAN.md`, D6–D10): one categoriser each for English, German, French, Spanish and Greek. The training and test ads are in the table `category_labels`, chosen and labelled under `labelling/category-rules.md`. Run on the Jobl server:

| Script | What it does |
|---|---|
| `scripts/label_import.py` | Stores earlier test ads, exports test ads for labelling, and stores the labels from Opus and Sonnet |
| `scripts/load_job_titles.py` | Checks the job-title list in `labelling/` (`--check`) and loads it into `job_titles` with vectors |
| `scripts/label_sample.py test\|train` | Chooses the ads from `jobs`; `--dry-run` only counts |
| `scripts/label_ads.py test\|train` | Labels ads with Claude Haiku; `--estimate` prints the price, `--batch` halves it. Needs `ANTHROPIC_API_KEY` in `.env` |

All three can be stopped and started again.

---

## Job titles

`labelling/job-titles.csv` is the reviewed list of 1,277 jobs in five languages. To change a title, edit the file, then on the server:

```bash
.venv/bin/python scripts/load_job_titles.py --check   # only checks the files
nice .venv/bin/python scripts/load_job_titles.py      # fills job_titles, about 18 minutes
nice .venv/bin/python scripts/train_job_titles.py     # writes models/job_titles.pkl, 5 to 25 minutes; then restart the API
```

`app/services/job_titles.py` picks an ad's title from the jobs of its category: it compares the ad's title with all names of each job (vector, words, parts of words, level such as assistant or manager), and a small model turns that into a score. Below the language's limit the ad gets no title. The limits aim at 95% right titles; ads without a sure category are compared with the whole list and have a stricter limit.

The model learns from two sets:

- `labelling/job-title-matches.csv`: 2,000 ads with all the titles that are right for them, as judged by Opus and Sonnet. They also set the limits. `unsure_titles` are those where the two differed; they aren't used for training.
- 120,000 training ads whose titles Claude Haiku chose (`scripts/label_titles.py`, $3.57), stored in `category_labels.labels` under `titles`. Where Opus judged an ad again, `titles_opus` counts. New ads are also compared with these ads' titles, and the most similar ones vote.

After adding jobs to the list, the labelled ads don't know them yet; the matcher then finds them only by their names. The API uses the matcher with `JOB_TITLES=true`. Results: `DEV_PLAN.md`, D12.

## Pay prediction

The API estimates the pay of ads that don't state it.

**New models (`SALARY_MODELS_DIR`):** one per country for US, CA, GB, AU, SG and DE. A linear model reads the words of the ad (title, text, employer, place), a LightGBM corrects it, and a second LightGBM estimates how far off the answer is. If that is above the country's limit, no estimate is given. Pay words and numbers are removed from the text first. Singapore's estimates are monthly, all others yearly.

They learn from ads with stated pay in the `salary` schema (built by the scripts of SalaryIndex). On the Jobl server, in the environment with scikit-learn 1.10:

```bash
nice .venv-new/bin/python -u scripts/train_salary.py --test                 # scores it on ads since 15 November, about 30 minutes
nice .venv-new/bin/python -u scripts/train_salary.py --test --country DE    # one country
nice .venv-new/bin/python -u scripts/train_salary.py                        # writes models/salary/<country>.pkl, about 32 minutes; then restart the API
```

Training needs up to 10 GB of memory. Results: `DEV_PLAN.md`, D13.

**Old models (used without `SALARY_MODELS_DIR`):** `app/services/salary_predictor.py` reads `models/salary_<country>.pkl` from `INTELLIGENCE_MODELS_PATH`. Their training scripts are deleted.

---

## Keyword Taxonomy

1,391 normalized job titles (en + fr) generated by clustering 517K distinct job titles with k-means, naming clusters with Qwen2.5-72B, and reviewing with GPT. Each keyword has a `canonical_id` linking English and French variants, and a `category_id` for disambiguation.

```bash
# Generate taxonomy (GPU host with vLLM)
python -u ml/scripts/generate_taxonomy.py --model ml/models/base/qwen-72b-awq

# Deduplicate
python -u ml/scripts/dedup_taxonomy.py

# Review with OpenAI
python -u ml/scripts/review_taxonomy.py

# Load into database (generates biencoder embeddings)
# (--clear also deletes every match in job_keywords: never on the live database)
python -u scripts/load_keywords.py

# Assign active jobs to nearest keywords
python -u scripts/assign_keywords.py
```

Keyword matching at request time uses pgvector cosine distance, filtered by `language_code` and `category_id`. Jobs with no keyword within distance 0.5 return `keyword: null`.

---

## Manual Labelling

For higher-quality training data, jobs can be manually reviewed and corrected via a web UI. Labels are stored in the `job_labelling` table and exported with `generate_training_data_labelled.py`.

### 1. Populate the labelling table

Extracts a balanced sample of jobs (up to `--limit` per category, classes 1–22), cleans descriptions, and auto-assigns categories via `category_map` or heuristics:

```bash
python scripts/extract_labelling_data.py --limit 200 --countries=us,ca
```

Output per class:
```
  [ 4] inserted 198 (total for class: 198/200)
  [ 8] inserted 200 (total for class: 200/200)
  ...
Done. Total inserted: 4712
```

Re-running is safe — already-present jobs are skipped. To top up a class, run again; only the deficit is filled.

### 2. Review in the labelling UI

```bash
.venv/bin/python labelling/main.py
```

Opens at `http://<host>:8002/`. Features:
- Category dropdown in the top bar — jobs load dynamically per category
- Two-column table: original description (left) | cleaned description + category assignment (right)
- Dates highlighted in yellow, emails in blue in both columns
- Category dropdown per job — change saves instantly via Ajax, no submit button
- Auto-assigned / Reviewed badge tracks review status
- **⎘ Copy** button in each column header copies all visible descriptions (separated by `---`) to clipboard
- **Verify / ⏳ Pending** button (top and bottom of each right-hand cell) — toggles `verified = true/false` in the DB

**Evaluate-cycle mode** — set `VERIFIED_LABELLING=true` in `.env` to show only `verified = true` rows.
Use this after running `scripts/evaluate_cleaner_extractor.py` to review updated cleaning results.
Once satisfied, click **⏳ Pending** to reset `verified → false` for that job and move on.

### 3. Export training data

```bash
python scripts/generate_training_data.py --output data/
```

Exports all rows from `job_labelling` (all categories) to `data/categorizer_training.csv`. These rows trained `models/categorizer.pkl`; the new models use `category_labels` instead.

---

## Sync Worker

Pulls jobs from the Parser's export API (`GET /export/v1/all/jobs?market=…&after_id=…`, its
own token `PARSER_EXPORT_TOKEN`, the Parser's CA in `sync/parser-ca.pem`) into the PostgreSQL
`jobs` table. Tracks progress in `sync_state` (one row per market + destination pair); each run
starts 1,000 ids below its cursor, because the Parser's commits can land out of order, and the
upsert is idempotent.

```bash
# Sync every configured market
jobl-sync

# Sync specific markets only
jobl-sync --db americas --db australia

# Sync specific countries only
jobl-sync --country=us,ca

# Re-sync from the beginning (the cursor from 0)
jobl-sync --resync
jobl-sync --resync --country=us,ca

# Backfill language_code for existing jobs without one
jobl-sync-language-backfill
jobl-sync-language-backfill --batch-size 5000 --limit 50000 --from-id 0
jobl-sync-language-backfill --overwrite   # recompute even if already set
```

Markets are configured in the `source_countries` table (columns: `db_name`, the Parser's market
code; `country_code`, `currency`, `config`). `contract` holds the Parser's schema.org employment
type (`FULL_TIME`, `PART_TIME` …).

Each run first reads the Parser's market list (`/export/v1/all/markets`) and adds any market
missing from `source_countries`, with its country code and currency and no `config`. The log
says `new market added db=…`. No `config` is right for a market of one country; only one that
spans several countries (americas) needs `country_code_in_city` and `currency_in_job`, set by hand. Existing rows are never changed or removed; if the market list can't be read, the
run goes on with the known markets.

`--resync` behaviour:
- Resets `last_job_id` to 0 for all matched sources (jobs are re-fetched from the beginning)
- Uses `COALESCE(new_value, existing_value)` for `category`, so existing values are never overwritten with NULL

---

## Production Deployment

### 1. Install application

```bash
cd /home/webadmin
git clone git@github.com:iliagerash/Jobl.git
cd Jobl
python3 -m venv .venv
.venv/bin/pip install -e .
cp .env.example .env
$EDITOR .env   # set DATABASE_URL, model paths, etc.
```

### 2. Run database migrations and seed data

```bash
.venv/bin/alembic upgrade head
psql $DATABASE_URL < sql/seed_categories.sql
psql $DATABASE_URL < sql/seed_countries.sql
psql $DATABASE_URL < sql/seed_source_countries.sql
psql $DATABASE_URL -c "\copy category_map (original_category, category_id) FROM 'sql/category_map.csv' CSV HEADER"
```

### 3. Configure systemd

```bash
sudo cp deploy/jobl-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable jobl-api
sudo systemctl start jobl-api
sudo systemctl status jobl-api
```

The service runs as `webadmin` on `0.0.0.0:8001` with 4 Uvicorn workers (see `deploy/jobl-api.service`). It is enabled at boot and restarted automatically on failure (`Restart=on-failure`, 5s delay). The Parser and the job boards call it by IP address and port; there is no domain name.

### 4. Sync worker (cron or systemd timer)

```bash
mkdir -p /home/webadmin/Jobl/logs

# Example cron: run every 12 hours (00:00 and 12:00)
10 */12 * * * cd /home/webadmin/Jobl && .venv/bin/jobl-sync >> /home/webadmin/Jobl/logs/jobl-sync.log 2>&1

```

### Deploying updates / restarting

Production (`46.224.133.10`) runs the API only via the `jobl-api` systemd service: no pm2, supervisor or screen. The app directory is a git checkout of this repo.

```bash
cd /home/webadmin/Jobl
git pull
.venv/bin/pip install -e ".[ml]"      # only if dependencies changed
.venv/bin/alembic upgrade head        # only if there are new migrations
sudo systemctl restart jobl-api
sudo systemctl status jobl-api
sudo journalctl -u jobl-api -f        # watch startup / model loading
```

Other service commands:

```bash
sudo systemctl stop jobl-api
sudo systemctl start jobl-api
```

If you change `deploy/jobl-api.service`, copy it again and reload systemd before restarting:

```bash
sudo cp deploy/jobl-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl restart jobl-api
```

Changes to `.env` take effect only after a restart. Startup loads all models into every worker (about 13 GB in total with 4 workers), so the API takes a while before it answers requests.

### Logs

```bash
# API logs
sudo journalctl -u jobl-api -f

# Sync logs (cron)
tail -f /home/webadmin/Jobl/logs/jobl-sync.log
```


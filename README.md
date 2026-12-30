# api.jobl.ai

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
| Pay prediction | not measured | LightGBM, one model per country |
| Job title matching | DB query | Nearest title in `keywords` via pgvector |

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
  - [Hyperparameter Tuning](#2a-tune-hyperparameters-optional)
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
      │     ├─ Application email, masked as ***email_hidden***
      │     ├─ Category (LightGBM, 22 categories), unless the caller sends category_id
      │     ├─ Job title (nearest keyword of the category via pgvector)
      │     └─ Pay prediction (LightGBM per country), unless pay is stated
      │   Other languages: original_category passed through
      └─ Embedding (bi-encoder ONNX, 1024-dim vector)
```

```
POST /v1/embed
      │
      ├─ Embedding (bi-encoder ONNX, 1024-dim vector)
      └─ Job title (nearest keyword via pgvector)
```

The bi-encoder, the categorizer and the pay models are **optional**. Without one, the API still answers and its fields are `null`.

---

## Project Structure

```
api.jobl.ai/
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
│   │   └── salary_predictor.py  # LightGBM pay prediction
│   └── api/v1/                  # health.py, process.py, embed.py
├── sync/
│   ├── worker.py, main.py       # jobl-sync: the Parser's export API → jobs
│   └── language_backfill.py     # jobl-sync-language-backfill
├── alembic/versions/            # migrations (linear chain)
├── labelling/                   # labelling web app (port 8002)
├── scripts/                     # categorizer training, keywords, endpoint tests
├── ml/scripts/                  # pay model training, keyword taxonomy, ONNX export
├── sql/                         # seeds: categories (22), countries, source_countries, category_map.csv
├── ops/                         # the owner's runbooks
├── deploy/                      # systemd unit, nginx site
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
| `category_id` | int | no | Restricts keyword matching to this category |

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
| `keyword` | object \| null | `{canonical_id, title, distance}` — nearest normalized title within distance 0.5; null if no match |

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
| `original_category` | string | no | Source category label; passed through for non-EN/FR jobs |
| `country_code` | string | no | ISO 2-letter country code (`GB`, not `UK`); needed for the pay prediction |
| `city_title` | string | no | City name (improves the pay prediction) |
| `region_title` | string | no | Region/state name |
| `company_name` | string | no | Company name (not used yet) |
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
| `keyword` | object \| null | `{canonical_id, title, distance}` — nearest normalized job title; null if no match within distance 0.5 or category/embedding missing |
| `salary_prediction` | object \| null | `{salary_min, salary_max, salary_period}` — predicted salary range; null if salary already stated, country not supported (NZ, ZA), or model not loaded |

`category.confidence` is the model's softmax probability for the predicted class (0–1). It is `null` for non-EN/FR jobs where the model is not run.

For non-EN/FR jobs, `category` is `{"id": null, "title": "<original_category>", "confidence": null}` if `original_category` was provided.

`salary_prediction` is skipped when `salary_min > 0` is provided in the request (salary already stated). Supported countries: AU, CA, GB, SG, US. Period is `monthly` for SG, `yearly` for others.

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

### 4. Categorization (EN/FR only)

`app/services/categorizer.py` wraps a pickled artifact (TF-IDF vectorizer + native LightGBM booster) trained to classify into 22 categories.

Input text: `f"{title} {title} {title} {description_plain}"` — the raw title is repeated 3× to amplify its signal relative to the full description.

Returns `{"id": N, "title": "...", "confidence": 0.xx}` where `confidence` is the softmax probability of the winning class. Returns `None` when `CATEGORIZER_MODEL_PATH` is not set.

---

## Graceful Degradation

| Condition | Behaviour |
|---|---|
| `CATEGORIZER_MODEL_PATH` not set | `category: null` for EN/FR |
| `BIENCODER_MODEL_PATH` not set | `embedding: null`, `keyword: null` |
| `INTELLIGENCE_MODELS_PATH` not set | `salary_prediction: null` |
| Any model fails to load at startup | App starts; affected field is `null`; error logged |
| Non-EN/FR language detected | Description cleaned; `original_category` passed through if provided |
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
cd api.jobl.ai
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

### 1. Generate training data

Exports all rows from the `job_labelling` table (all categories) to a training CSV.

```bash
python scripts/generate_training_data.py --output data/
```

Output:
- `data/categorizer_training.csv` — columns: `title`, `original_category`, `description_plaintext`, `category_id`

```
Wrote 4800 rows to data/categorizer_training.csv
```

`DATABASE_URL` is read from `.env` automatically.

### 2. Train the model

```bash
python scripts/train_categorizer.py \
  --data data/categorizer_training.csv \
  --output models/categorizer.pkl
```

Pipeline: `TfidfVectorizer(max_features=20_000, ngram_range=(1,2), min_df=5, sublinear_tf=True)` → native `lgb.train()` with multiclass objective and early stopping.

The title is repeated 3× in the input text (`"{title} {title} {title} {description}"`) to amplify its signal relative to the full description, matching inference-time behaviour. The full description is used — no truncation.

Artifact format:
```python
{
    "tfidf": TfidfVectorizer,                     # fitted
    "booster": lgb.Booster,                       # trained native booster
    "id_to_category": {int: {"id": int, "title": str}},
    "num_classes": int,
}
```

Training prints validation loss every 10 rounds, stops automatically when it stops improving, then prints a per-class classification report:

```
[10]    val's multi_logloss: 0.761
[20]    val's multi_logloss: 0.610
Early stopping, best iteration is:
[23]    val's multi_logloss: 0.608

Evaluating on validation set ...
                                    precision    recall  f1-score   support

  Manufacturing & Industrial Prod.      0.923     0.900     0.911        40
                        Automotive      0.971     0.971     0.971        35
  ...
                         macro avg      0.924     0.918     0.921       480
                      weighted avg      0.927     0.921     0.924       480
```

### 2a. Tune hyperparameters (optional)

Run before training to find better LightGBM params via Optuna. Requires the `scripts` dependency scope.

```bash
pip install -e ".[scripts]"

python scripts/tune_categorizer.py \
  --data data/categorizer_training.csv \
  --n-trials 50
```

Uses the same text vectorization and train/val split as `train_categorizer.py`. Each trial varies `num_leaves`, `learning_rate`, `min_data_in_leaf`, `lambda_l1`, `lambda_l2`, `feature_fraction`, `bagging_fraction`, and `bagging_freq`.

Output:
```
Running 50 trials ...

Best validation accuracy: 0.9312
Best params (paste into train_categorizer.py):
    params = {
        "objective": "multiclass",
        "num_class": 22,
        "metric": "multi_logloss",
        "num_leaves": 127,
        "learning_rate": 0.047312,
        ...
    }
```

Paste the printed `params` dict into `train_categorizer.py`, then retrain.

### 3. Activate the model

Set `CATEGORIZER_MODEL_PATH=models/categorizer.pkl` in `.env` and restart the API.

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
| `scripts/label_sample.py test\|train` | Chooses the ads from `jobs`; `--dry-run` only counts |
| `scripts/label_ads.py test\|train` | Labels ads with Claude Haiku; `--estimate` prints the price, `--batch` halves it. Needs `ANTHROPIC_API_KEY` in `.env` |

All three can be stopped and started again.

---

## Pay prediction

LightGBM regression models — one per country — predicting `salary_min` and `salary_max` in the default period (yearly for AU/CA/GB/US, monthly for SG). NZ and ZA excluded due to insufficient data.

```bash
# Extract features (requires DATABASE_URL)
python -u ml/scripts/salary_features.py

# Train (with optional Optuna tuning)
python -u ml/scripts/train_salary.py
python -u ml/scripts/train_salary.py --tune --tune-trials 20

# Evaluate
python -u ml/scripts/eval_salary.py
```

Outputs: `models/salary_{CC}.pkl` per country.

Features: target-encoded title, city, region, category; country, work mode, contract type, description word count.

Set `INTELLIGENCE_MODELS_PATH=models` in `.env` and restart the API.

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

Exports all rows from `job_labelling` (all categories) to `data/categorizer_training.csv`. Train the model with `train_categorizer.py` as usual.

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
sudo mkdir -p /home/webadmin/Jobl/api.jobl.ai
# Copy repo to /home/webadmin/Jobl/api.jobl.ai
cd /home/webadmin/Jobl/api.jobl.ai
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

The service runs as `webadmin` on `0.0.0.0:8001` with 4 Uvicorn workers (see `deploy/jobl-api.service`). It is enabled at boot and restarted automatically on failure (`Restart=on-failure`, 5s delay). nginx proxies `api.jobl.ai` to `127.0.0.1:8001`.

### 4. Configure nginx + TLS

```bash
sudo cp deploy/nginx/api.jobl.ai /etc/nginx/sites-available/api.jobl.ai
sudo ln -s /etc/nginx/sites-available/api.jobl.ai /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx

# Obtain Let's Encrypt certificate
sudo certbot --nginx -d api.jobl.ai
sudo systemctl reload nginx
```

### 5. Sync workers (cron or systemd timer)

```bash
mkdir -p /home/webadmin/Jobl/logs

# Example cron: run every 12 hours (00:00 and 12:00)
10 */12 * * * cd /home/webadmin/Jobl/api.jobl.ai && .venv/bin/jobl-sync >> /home/webadmin/Jobl/logs/jobl-sync.log 2>&1

```

### Deploying updates / restarting

Production (`46.224.133.10`) runs the API only via the `jobl-api` systemd service: no pm2, supervisor or screen. The app directory is a git checkout of this repo.

```bash
cd /home/webadmin/Jobl/api.jobl.ai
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


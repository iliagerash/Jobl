# Jobl clean-up, five-language categories and job titles: development plan

Two releases:

1. **Retire what isn't needed:** revenue prediction, skills, the copy of resumes and unused endpoints, in Jobl, the Parser and the boards.
2. **New models for five languages (English, German, French, Spanish and Greek):** a separate categoriser per language, one shared list of job titles (the keywords), a retrained pay prediction, and Jobl switched on for Trabajo, UJob and JobDE.

Release 1 doesn't need the API key or any paid run, so it goes first.

**Two documents, split by who does the work:** this plan holds the reference (§1–§4) and my work (§5, steps D1, D2, …). Your work is in the runbook [ops/stage-categorizer.md](ops/stage-categorizer.md) (steps R1, R2, …). Where one waits for the other, the step says so.

**Stays exactly as it is** (owner, 30 December 2026)
- Application email, including the early call that decides between the email route and the other boards. An ad without an email then goes to the secondary boards, so that call isn't wasted work.
- Clean description and expiry date.
- Vectors for Workus, MyCarriera and empleos.io, and the model that makes them.

**Not in this plan**
- Portuguese, Danish, Swedish, Ukrainian, Indonesian, Polish, Czech and Romanian. The scripts take a language code, so they can follow later. Swedish, Indonesian, Polish, Czech and Romanian also need adding to language detection first.
- Changing categories already stored in `jobs`, or the rows of `category_map`.
- Email extraction for Greek, German and Spanish ads.

**Working rules**
- The owner commits, pushes, deploys, migrates the live database and sets `.env` values.
- `keywords`, `job_keywords` and `category_map` are only read, and no rows in `jobs` are changed. The migrations only drop columns from `jobs`. `load_keywords.py --clear` is never run.
- Long scripts show done/total, elapsed time and ETA, and continue where they stopped.
- No paid run without the owner's yes to its price.
- Heavy work on the Jobl server runs under `nice` on at most 12 of its 16 cores.

---

## 1. Facts (measured 29–30 December 2026)

### 1.1 Today's categoriser

- **Model:** TF-IDF and LightGBM, 22 categories. The README's 26 is out of date.
- **Training data:** 5,473 ads in `job_labelling`: 5,294 English, 179 French. Their ads are no longer in `jobs`, so the text exists only in that table.
- **Resources:** 1.7 ms per ad on one core, about 13 MB of memory per API process. The API runs 4 processes, and the server has 18 GB available.
- **Accuracy on 477 English ads** where Claude Opus and Claude Sonnet chose the same category:

| Confidence | Share of ads | Right |
| --- | ---: | ---: |
| 0.8 or more | 37% | 92% |
| 0.5 to 0.8 | 29% | 64% |
| Below 0.5 | 34% | 30% |
| All | 100% | 63% |

French has not been tested.

### 1.2 Claude Haiku 5.5 as the labeller

- On the same kind of test it chose the agreed category for 93% of German ads (266 of 287) and 94% of English ads (223 of 237).
- **Not tested:** French, Spanish and Greek, and labelling through the API with several ads per request. D8 tests both.
- **Price:** $0.10 per million tokens read and $0.50 per million written; half that in batch mode.

All three models are from the same family and used the same rules, so the scores may be a little flattering.

### 1.3 Ads available

| Language | Ads | Main countries |
| --- | ---: | --- |
| English | about 2.6 million | UK, US, Canada, Singapore, Australia, India |
| Spanish | about 412,000 | Peru, Colombia, Chile, Guatemala, Argentina, Mexico, Spain |
| German | about 356,000 | Germany; some from Austria and Switzerland |
| French | about 157,000 | France 77,000, Canada 72,000 |
| Greek | about 101,000 | Greece (`gr` in Jobl, not `el`) |

### 1.4 How categories reach the boards

- For English and French, `/v1/process` uses the `category_id` it is sent and skips the categoriser. The Parser sends one whenever `category_map` knows the source's label.
- For other languages it returns no category id, or 22 (Other) when the ad has no source label.
- The Parser stores the returned id only for destinations with JoblAI switched on. If the id is empty, it keeps the one from `category_map`.
- For English and French, the category also feeds title matching.
- Ads without a useful category from the source, saved in the last 3 days:

| Board | Source | Ads | No category | "Other" |
| --- | --- | ---: | ---: | ---: |
| jobde.org | XING | 2,828 | all | 0 |
| ujob.uk | Reed | 317 | all | 0 |
| mycarriera.gr | Jobfind | 590 | 0 | 550 |
| mycarriera.gr | Kariera | 265 | 0 | 212 |
| jobde.org | LinkedIn | 1,792 | 4 | 281 |

### 1.5 Where the revenue, pay and skills fields are used

| Field | Use today |
| --- | --- |
| Revenue: `predicted_revenue`, `predicted_rps`, `priority_tier` | **SnapJobSearch chooses its Facebook posts by `predicted_rps`. Without it, posting would stop with no error.** Nothing else reads them |
| Pay (stays, retrained): `predicted_salary_min`, `_max`, `_period` | Workus shows it as "Est." pay on ads without stated pay: 2,672 of 2,933 recent workus.org ads. The salary filter uses it on SnapJobSearch, JobRadars, JobSpire, JobsUA, MyCarriera and Workus |
| `skills` on ads | Stored, never read. The skills on candidates' resumes are separate and stay |

All seven columns are in the same six board repos (25 sites), the Parser and Jobl's `jobs`.

### 1.6 Job titles (keywords) today

- 1,391 titles in English, 1,341 in French and 1,321 in Greek, sharing one id per job. No German or Spanish.
- `/v1/process` matches titles only for English and French, so Greek ads get none although the Greek titles exist.
- Matching compares the vector of the whole ad with the titles of the ad's category. Its accuracy has never been measured.
- The boards use the title for search and search suggestions; Workus and MyCarriera also for resume search.

### 1.7 Trabajo, UJob and JobDE today

- None of them gets anything from Jobl. They save about 4,600 ads a day together (average of 30 days; JobDE 1,960, Trabajo 1,540, UJob 1,090), against about 25,000 calls a day in a normal week (6,000 to 15,000 over the holidays).
- **Trabajo** uses ordinary destinations, so its switch already exists in the Parser.
- **UJob and JobDE** are filled by their own runs (Reed, CV-Library, XING and LinkedIn), which never look at the switch. That needs Parser code.
- For LinkedIn ads, the switch also turns on the "is this ad still open?" check. This will be new for Trabajo.
- Cleaning an English ad replaces the application email with `***email_hidden***`. Only Workus has code that handles this text.

### 1.8 The UK country code

For LinkedIn and job-board ads the Parser sends `uk`, but Jobl's pay model expects `GB`, so 2,282 Workus UK ads in 3 days got no predicted pay.

### 1.9 Pay prediction: today and trial

Test: ads published since 15 November whose title and employer were not in the trial's training data, compared with the pay stated in the ad. Yearly equivalent, middle of the range.

| Country | Within 20%, today | Within 20%, trial | Off by more than half, today | Off by more than half, trial |
| --- | ---: | ---: | ---: | ---: |
| US | 29% | 68% | 30% | 4% |
| Canada | 37% | 77% | 22% | 2% |
| UK | 52% | 82% | 11% | 2% |
| Australia | 39% | 80% | 25% | 3% |
| Singapore | 42% | 64% | 22% | 6% |
| Germany | no model | 78% | no model | 3% |

Both models are scored on the same ads, except Germany. On all new test ads, including those without a stored prediction, the trial scores 67% in the US and 73% in the UK.

- **What's wrong today:** title, place and category averages mix all five countries (yearly pay in four, monthly in Singapore), a title counts only when it's exactly the same as one in training, and the ad's text isn't used.
- **The trial:** a linear model per country on words and parts of words in the title, place, category, contract, employer, and the ad's text with all numbers removed. Trained on up to 78,000 ads per country in 1–3 minutes.
- **Sure or not:** the model can also estimate its own error. On its surest half, 73% (US and Singapore) to 86% (Australia) are within 20%.
- **Limit of the test:** it only covers ads that state pay. Ads that don't may differ somewhat.

### 1.10 How good the sources' own categories are

70 recent ads from each active source, in English, Spanish, French and German. Opus and Sonnet labelled them without seeing the source's category and agreed on 406 of 420; only those count. The source's category is its label translated through Jobl's copy of `category_map`; Computrabajo has its own. Indeed is left out because it's no longer scraped.

| Source | Right, all ads | Says "Other" | Right when it names a category |
| --- | ---: | ---: | ---: |
| Employers' own sites | 60% (41 of 68) | 15 | 74% (39 of 53) |
| CV-Library | 60% (39 of 65) | 0 | 60% (39 of 65) |
| Computrabajo | 56% (39 of 70) | 8 | 61% (38 of 62) |
| MyCareersFuture | 54% (37 of 69) | 7 | 58% (36 of 62) |
| Workable | 42% (28 of 67) | 29 | 71% (27 of 38) |
| SmartRecruiters | 36% (24 of 67) | 13 | 44% (24 of 54) |
| All six | 51% (208 of 406) | 72 | 61% (203 of 334) |

- LinkedIn, from the earlier test: right on 51% of 99 ads.
- "Other" was right on 5 of 72 ads.
- **Typical mistakes:** labels too broad for one category ("Engineering" on building jobs, "Customer Service" on restaurant jobs), and company or team names used as labels on Workable.
- **Today's categoriser** on the 268 English and French ads where the source names a category: 58%, against 60% for the source. On the 95 where it's at least 0.8 confident: 79% against 71%. So today's model isn't good enough to replace the sources everywhere; the new one has to prove it.
- About 70 ads per source gives a margin of roughly 12 points either way.
- XING and Reed send no category. Jobfind and Kariera mostly have none or "Other".

The ads and labels are in `~/Work/SalaryIndex/salary/test-ads/`.

### 1.11 How precise the confidence is

Today's categoriser on 740 English and French ads with an agreed category, without Indeed:

| Confidence | Ads | Average confidence | Really right |
| --- | ---: | ---: | ---: |
| Below 0.3 | 131 | 21% | 19% |
| 0.3 to 0.5 | 139 | 40% | 42% |
| 0.5 to 0.7 | 128 | 60% | 63% |
| 0.7 to 0.8 | 76 | 76% | 62% |
| 0.8 to 0.9 | 98 | 85% | 74% |
| 0.9 to 0.95 | 57 | 93% | 86% |
| 0.95 or more | 111 | 98% | 95% |

On average the confidence is 5 points off. It's somewhat too sure between 0.7 and 0.95.

Against the source's category, on the 387 of these ads where the source names one:

- **0.5 or more** (249 ads): categoriser right on 75%, source on 64%.
- **Below 0.5** (138 ads): categoriser right on 30%, source on 49%.
- Categoriser alone 59%, source alone 58%, categoriser with the source as fallback below 0.5: 66%. That limit was picked on the same ads, so the 66% is slightly flattering.

So today the source helps only where the model is unsure. The new model should be unsure less often.

---

## 2. Decisions

| # | Decision | Why |
| --- | --- | --- |
| 1 | One model per language, not per country | Owner, 30 December 2026. Countries share most job words, and rare categories need every example. D10 scores each country separately; a language is split only if one country scores clearly worse |
| 2 | The category describes the work, not the employer's industry | Same rules as SalaryIndex. They move into this repo in D6 |
| 3 | Haiku labels the training ads | §1.2 |
| 4 | Test ads are labelled by Opus and Sonnet, and never used for training | Otherwise the score would only show how well the model copies Haiku |
| 5 | Training runs on the Jobl server's processor | The dev machine's GeForce 940MX wouldn't help: 1 GB of video memory is very little for this data, and 16 server cores need only minutes |
| 6 | The categoriser always answers, with its confidence. Below the limit in §3 the answer is "Other" | Replaces the earlier 90% rule for new languages, which was stricter than the sources themselves (36% to 60% right) |
| 7 | English and French are replaced only if the new model is better | §3 |
| 8 | Retire revenue prediction and skills in Jobl, the Parser and the six board repos | Owner, 30 December 2026 |
| 9 | SnapJobSearch's Facebook posts: newest ads with stated pay first, then the newest others | Owner, 30 December 2026 |
| 10 | LinkedIn ads: the categoriser replaces the LinkedIn map | Owner, 30 December 2026, if it proves better (§3) |
| 11 | The same rule for every source (owner, 30 December 2026). Source categories are dropped completely if the fallback adds less than 2 points (owner, 30 December 2026) | §1.10 and §1.11. They stay only as a fallback for unsure answers, and only if the test shows they help (§3) |
| 12 | One job-title list for SalaryIndex and the boards, in all five languages. This is Tasks 4 and 5 of the SalaryIndex brief | Owner, 30 December 2026 |
| 13 | The list lives in a new table, `job_titles`, and keeps today's ids. `keywords` stays untouched; the API no longer reads it (31 December 2026) | Owner, 30 December 2026. Boards store the ids and titles, so old ads and saved searches keep working |
| 14 | Greek ads get clean text (as now), a category and a title; no email extraction | Owner, 30 December 2026 |
| 15 | Trabajo, UJob and JobDE get clean text, category and title | Owner, 30 December 2026 |
| 16 | Delete the copy of resumes: the table (280,000 rows, 2.6 GB), 580 MB of XML files, the hourly import and the training scripts that need it | Owner, 30 December 2026. It trained the live vector model in June. No service reads it, the boards stopped sending resumes on 13 December, and it holds personal data. Only a retraining of the vector model would need such data again |
| 17 | Delete `/v1/classify`, `/v1/extract`, the document type in `/v1/embed`, the title normaliser, and the Parser's unused `/v1/embed` code | Owner, 30 December 2026. None of it is used |
| 18 | Keep the pay prediction and retrain it: one model per country for the US, Canada, UK, Australia and Singapore, plus Germany | Owner, 30 December 2026 (§1.9). Boards show an estimate only where the model is sure enough (§3) |

---

## 3. What counts as good enough

Measured on random test ads where both labelling models agree. Rare categories are over-represented in training, never in the test.

- **English and French:** the new model must be right more often than today's on the same ads. No country may be more than 2 points worse.
- **German, Spanish and Greek:** the categoriser must be right more often than the sources' own categories on the same ads. If it isn't, the language doesn't go live and I report why.
- **Confidence:** in every language, each confidence band with at least 50 test ads is at most 5 points away from how often it's really right.
- **Limit for "Other":** the confidence at which half of the answers are right. Below it, the ad goes to "Other".
- **Source categories:** compare the new categoriser alone with the same model using the source's category as fallback when unsure. If the fallback adds less than 2 points overall, source categories are dropped. If it adds more for some sources, I report which ones and ask.
- **Job titles:** at least 95% right on 200 random ads per language, the target in the SalaryIndex brief. Ads without a close enough title get none.
- **Pay prediction:** in each country at least 75% of the estimates shown are within 20% of the real pay, and at most 5% are off by more than half. Less sure estimates aren't returned. If that leaves fewer than 30% of a country's ads with an estimate, I report it and ask.
- **Haiku as labeller:** at least 90% in each language. If a language falls short, I stop there and ask.

---

## 4. Decisions for later

Nothing here is built without a separate yes.

1. **Jobl for more boards** beyond Trabajo, UJob and JobDE.
2. **New categories and titles for ads already on the boards.** Free, but category pages would change. Otherwise new ads replace the old ones as they expire.

---

## 5. My work

### Release 1: retire

#### D1. Boards

Six repos: SnapJobSearch, JobRadars, JobSpire, JobsUA, MyCarriera and Workus.

- Stop importing the three revenue fields and `skills`: `ops/lib/parser.mjs`, the importer and its types.
- **SnapJobSearch:** `/internal/social` chooses by the new order (decision 9), and `ops/social.mjs` stops printing `predicted_rps`.
- One D1 migration per repo drops the four columns. The `jobs_social` index on SnapJobSearch, JobRadars, JobSpire and JobsUA uses `predicted_rps`, so it goes first; only SnapJobSearch gets a new one.
- **Deploy first, migrate second:** the old importer writes to these columns. `deploy:all --migrate` does it the wrong way round for this change.

#### D2. Parser

- Stop reading, storing and exporting the four fields. A migration drops the columns.
- Send `GB` instead of `uk` to Jobl from the LinkedIn and job-board sources (§1.8). LinkedIn's own `uk` address and settings don't change. Workus UK then shows "Est." pay on LinkedIn ads, from today's model until release 2.
- Remove the unused code for calling `/v1/embed` (decision 17).
- Update the saved Jobl contract and the tests.

#### D3. Jobl

- Remove the revenue prediction and the skills from `/v1/process`, startup and the sync, with their models, training scripts and the ESCO skill files. Remove the Google Analytics export scripts if nothing else uses them.
- Migration: drop the four columns from `jobs`, and the `skills` and `skill_labels` tables.
- `INTELLIGENCE_MODELS_PATH` stays: the pay prediction uses it.
- Remove `/v1/classify`, `/v1/extract`, the document type in `/v1/embed` and the title normaliser (decision 17).
- Remove the resume import and the training scripts that need resumes. The migration also drops the `resumes` table (decision 16).
- README: what the service does now, and 22 categories instead of 26.

#### D4. Check before release 1

- Send 1,000 recent ads through the old and new code. Only the retired fields may differ, plus predicted pay on UK ads.
- Run each repo's checks, one repo at a time. Test each migration on a local copy, with an import afterwards.
- Finish the commands in the runbook.

#### D5. After release 1 (waits for R1; R2 waits for this)

- Check that new ads travel from Jobl through the Parser to the boards, that SnapJobSearch still finds ads to post, and the error logs.
- After R2: check that imports still run on all 25 sites.

### Release 2: categories and job titles

#### D6. Rules, tables and scripts

- `labelling/category-rules.md`: the rules from SalaryIndex, plus short examples for each language.
- Alembic migration for two new tables:
  - `category_labels`: one row per ad with its text, language, country, source, the source's category, training or test, and each model's category, second choice and rules version. The text is stored because ads are deleted from `jobs`.
  - `job_titles`: one row per job and language, with today's id, category, title, masculine and feminine forms, other names, and vector. French has separate wording for Canada and France where they differ.
- `scripts/label_sample.py`, `scripts/label_ads.py` (Haiku in batch mode, 20 ads per request) and `scripts/label_import.py` (test labels). Email addresses and phone numbers are removed before anything is sent.

#### D7. Choose the ads (waits for R4)

Runs on the Jobl server: `label_import.py` for the earlier test ads, then `label_sample.py test`, then `label_sample.py train`. About 6 minutes.

| Language | Training | Test |
| --- | ---: | ---: |
| English | 35,000: 5,000 from each of the six main countries and 5,000 from the others | the 448 existing ones that aren't from Indeed |
| German | 26,000, including every German ad SalaryIndex uses (16,200 without Indeed and repeats) | the 211 existing ones that aren't from Indeed, and 100 new ones |
| French | 25,000, half Canada and half France | 300 Canada, 300 France |
| Spanish | 25,000, balanced over the countries | 600 over the countries |
| Greek | 25,000 | 300 |

- About half of the training ads are random. The rest are picked by source label to fill rare categories: in 477 English test ads, only one was Food Manufacturing and one Consulting.
- One ad per title and employer. No training ad shares its title and employer with a test ad.
- Each language's test needs at least 200 LinkedIn ads for the comparison with the map. If one has fewer, I add some.
- The 420 ads from §1.10 join the test ads. Each of those six sources is topped up to 200.
- Indeed ads are left out of training and test, because Indeed is no longer scraped.
- German, Spanish and Greek source labels are translated with the categories the Parser stored on the ads: Jobl's `category_map` has only a few of them, and the stored ones agree 99% per label. Greek ads mostly have no label, so rare categories are found by known job titles in the ad's title.

#### D8. Test labels and Haiku trial (waits for R3)

1. Opus and Sonnet label the new test ads (about 2,500: the 1,500 in the table plus the top-ups) separately, inside Claude Code, so without API cost.
2. Haiku labels all test ads through the API. This costs well under $1 and gives its accuracy per language and the exact price per ad.
3. Report both. **Stop for the owner's yes to the price** (R5).

**Result, 30 December 2026:** all 3,433 test ads have a label from Opus and Sonnet; they agree on 95%. Haiku only passes with thinking on. Scores are against the ads where Opus and Sonnet agree, 20 ads per request unless stated; an ad without an answer counts as wrong.

| Haiku setting (the same 500 ads, 100 per language) | Right | Training ads in batch mode |
| --- | ---: | ---: |
| No thinking, 20 ads per request | 69% | $4.69 |
| No thinking, 5 ads | 73% | $7.07 |
| No thinking, 1 ad | 87% | $19.70 |
| No thinking, the job named before the category | 80% | $5.24 |
| Low effort | 85% | $5.72 |
| **Medium effort (chosen)** | **94%** | **$6.65** |
| Medium effort, 5 ads | 93% | $10.30 |

Checked on 1,000 other ads (200 per language), medium effort was right on 92%: English 90%, German 92%, French 92%, Spanish 93%, Greek 93%. English is exactly at the limit of §3. With 200 ads per language, each figure can be off by about 4 points. The trial cost $0.77.

#### D9. Label the training ads (waits for R5)

- 135,803 ads, with thinking at medium effort (D8). Price from the trial: **about $6.80 in batch mode**; the script starts only if its estimate is under $10.
- Batches usually finish within an hour; the limit is 24 hours.
- Check the result: number per category and language, and unreadable answers sent again.

#### D10. Train and score the categorisers

- First, upgrade scikit-learn (1.9.0 on the server; 1.10.0 is the newest on 30 December 2026) and pin the exact version in `pyproject.toml`, which now accepts anything from 1.5.0. The models are saved scikit-learn objects, so they must run on the version that trained them. Only after R4, because R4 installs from `pyproject.toml`.
  - Install it in a second environment on the server, `~/Jobl/.venv-new`, with every other package as in the live one. D10 and D13 train there; the live service keeps its environment until R7.
  - Run today's models in both environments on the same 1,000 ads. If any answer differs, the way back in R7 needs the old environment too.
- `scripts/train_categorizer.py` gets `--lang`, reads `category_labels` and saves `models/categorizer/<lang>.pkl`.
- For each language, compare today's method (LightGBM on words) with a linear model on words and parts of words. Parts of words should suit German compounds and Greek and Spanish endings. Keep the better one.
- Correct the confidence on a slice of ads the model wasn't trained on, so that 0.8 means right 8 times out of 10.
- Tune on a slice of the training ads, never on the test ads.
- Score per language, country and category against §3, next to today's model and each source's own category. Test whether French needs separate models for Canada and France.
- Results go into this plan.

**Result, 30 December 2026.** Share of right categories on the test ads where Opus and Sonnet agree:

| | New model | Today's model | Source's category, where there is one | New model, same ads |
| --- | ---: | ---: | ---: | ---: |
| English | 87.8% | 64.1% | 52.2% | 87.3% |
| German | 89.9% | 26.7% | 40.2% | 91.3% |
| French | 91.3% | 36.0% | 41.4% | 92.0% |
| Spanish | 90.5% | 28.7% | 52.2% | 89.7% |
| Greek | 86.3% | 27.2% | 36.4% | 83.2% |

The API uses today's model only for English and French.

- **Targets of §3:** English and French beat today's model in every country, and German, Spanish and Greek beat the sources. The confidence misses its 5-point limit in 3 of the 15 bands with at least 50 ads: English 0.7-0.8 (said 74%, right 84%) and 0.8-0.9 (85%, 91%), French 0.8-0.9 (86%, 92%). All three are too cautious, none too sure.
- **Method:** the linear model beat LightGBM in all languages (held-back ads: English 84.9% and 83.5%, German 85.6% and 80.4%, French 86.0% and 84.0%, Spanish 87.2% and 83.6%, Greek 89.4% and 86.6%). A mix of both was no better overall. A quarter of the vocabulary was enough: 17 MB per model.
- **Limit for "Other":** confidence 0.5. Between 3% and 7% of the ads are below it.
- **Source categories:** as fallback below the limit they add 1.2 points in English, 0.0 in German, 0.4 in French, 1.2 in Spanish and 0.0 in Greek. That's under 2 points everywhere, so they are dropped (§3).
- **French stays one model:** separate ones were worse for both Canada (83.9% against 84.9%) and France (85.5% against 86.8%).
- **scikit-learn 1.10.0** is pinned. Today's models gave the same category and pay for 1,000 ads on 1.9.0 and 1.10.0, so the way back in R7 needs no old version.
- **Weakest spots:** construction and energy jobs taken for manufacturing, above all in Greek.

#### D11. Job-title list

1. Start from today's 1,391 jobs and the 222 drafted for SalaryIndex. Add common titles missing from real ads, language by language. Merge duplicates within a category; the same title in several categories is intentional.
2. Write German and Spanish titles, and check the French and Greek ones. Two models work separately inside Claude Code, without API cost. Where they differ, the wording most used in real ads wins.
3. Check meanings against the official lists for Canada, Germany and the EU.
4. The list is proofread (R6) before anything uses it. The owner left this to Claude on 30 December.

**Result, 30 December 2026.** The list is `labelling/job-titles.csv`: 1,277 jobs in five languages. It was loaded into the live table `job_titles` the same day (7,308 rows); nothing uses the table before R7.

| | Titles |
| --- | ---: |
| Kept from today's 1,391 | 933 |
| Merged into another title of the same category | 146 |
| Dropped: wrong category (Physician in Retail) or not a job (Part-Time Staff) | 312 |
| New | 344 |

- **How:** job titles that at least 4 of the 139,236 labelled ads share in one category (3,599 wordings) were compared with today's list by Opus and Sonnet separately; Opus settled the differences. Merged and dropped ids are not used again. New ids start at 1392.
- **Coverage:** share of the ads behind those wordings that have a right title in their category, with today's titles and with the new list: English 66% and 87%, German 57% and 95%, French 62% and 90%, Spanish 73% and 97%, Greek 73% and 96%. The new list was made from these wordings, so D12 measures it on other ads. Most of the rest are not job titles or are too vague.
- **Languages:** Opus and Sonnet wrote every title separately and chose the same one in 68-79% of cases. Real ads settled 398 of the others (3.65 million ads counted). Opus decided the rest, mostly titles that ads hardly use. About half of today's French and Greek titles changed. Canada and France differ in 919 jobs.
- **Official lists:** Canada's NOC 2021, the German employment agency's list and the EU's ESCO (3,541 of 3,561 entries; the others couldn't be downloaded). In 257 cases an official list put a translation under another occupation; each was looked at again. In 30 jobs a language has no such job and gets the nearest name, marked in the note.
- **SalaryIndex:** 10 of its drafted jobs had no match and were added.
- **Files:** `labelling/job-title-wordings.csv` holds the wordings from ads with the job each belongs to; they become other names. `scripts/load_job_titles.py` checks both files and fills the table (about 18 minutes for the vectors). It was tested on a temporary table.
- **Proofreading:** five reviewers read every title in every language. 293 were corrected (English 49, German 40, French 99, Spanish 45, Greek 60), and 7 jobs were added that ads use but the list lacked. All merges and drops were confirmed.

#### D12. Title matching

- Compare on 200 ads per language: today's method, matching on the ad's title only, and both together, with several distance limits. Two models judge the matches.
- An ad without a category is matched against the whole list, with a stricter limit.
- If no free method reaches 95%, report it with the price of using Haiku instead.

**Result, 30 December 2026.** A free method reaches about 95%, but only by leaving about a quarter of the ads without a title. Measured on 2,000 ads (400 per language), for which Opus and Sonnet each named the right titles from the new list. 645 proposed titles on which they differed, or which neither had named, got a further decision (299 by Claude in the main session, 346 by an Opus judge that didn't know where they came from).

| Method, on the new list | Ads given a title | Titles that are right |
| --- | ---: | ---: |
| Today's: title and text as one vector, distance up to 0.5 | 84% | 65% |
| The same, limit chosen for about 95% | 8% | 96% |
| The ad's title only as a vector, limit chosen for about 95% | 12% | 97% |
| Trained score, learned from the 2,000 ads | 66% | 95% |
| **Chosen: the same, also learned from 120,000 ads labelled by Haiku** | **73%** | **95%** |

The first three rows were measured before the 346 decisions, so they may be slightly low.

- **The chosen method** compares the ad's title with every name of each job in the ad's category (vector, words, parts of words, level such as assistant or manager) and with the labelled ad titles: the 15 most similar ones vote. A small model turns this into a score. Adding the text's vector gives about 1 point more ads, so it's left out.
- **Haiku's labels** (owner's yes, 30 December): 120,320 ads for $3.57 in batch mode, plus $0.13 for a test on the judged ads, where its first title was right for 89%. Opus then judged 1,686 ads on which Haiku and the matcher differed, inside Claude Code without API cost; its answers replace Haiku's. Haiku's first title was right in 75% of these, the matcher's in 36%.
- **Checked on 800 other ads**, which got 584 titles, by two fresh judges:

| | Ads given a title | Right (Opus) | Right (Sonnet) |
| --- | ---: | ---: | ---: |
| English | 56% | 93% | 96% |
| German | 78% | 92% | 95% |
| French | 65% | 92% | 96% |
| Spanish | 73% | 94% | 96% |
| Greek | 94% | 96% | 96% |
| All | 73% | 93.7% | 95.7% |

- **Why not more:** about one English or French ad in six has no fitting title in the list. Most of these are vague (Manager, Technicien, Werkstudent) or rare; the only common gap found is Florist in German retail. Stronger models on the same data gained about 1 point.
- **No sure category** (110 of the 2,000 ads): compared with the whole list with a stricter limit; 30% get a title.
- **Ausbildung and dual study** get the title of the job they lead to. SalaryIndex must leave these ads out of its pay figures (its Task 6).
- **Files:** `app/services/job_titles.py`, `scripts/label_titles.py`, `scripts/train_job_titles.py`, `labelling/job-title-matches.csv` (the judged ads); the labels are in `category_labels.labels` under `titles` and `titles_opus`. The model is `models/job_titles.pkl` on the server: 16 ms per ad and about 400 MB per process. The API runs 4 processes, so D14 must load it once and share it, or accept about 1.6 GB.

**Correction, 31 December 2026.** The code that made vectors in batches read the padding of shorter texts instead of their last word. The vectors in `job_titles` and those used for the training were therefore slightly wrong (similarity to the right ones about 0.9). The API makes one vector at a time, so an ad's own vector was always right. The code is fixed, with a test. The same 2,000 ads again, each scored by a model that hadn't seen it:

| | Ads given a title | Titles that are right |
| --- | ---: | ---: |
| As tested on 30 December | 71.2% | 95.4% |
| Live now: right ad vectors, wrong list vectors | 71.4% | 95.5% |
| **Right vectors and trained again** | **73.5%** | **95.6%** |

So live answers weren't worse than measured. The new training mostly helps English (54% to 60% of ads given a title) and Spanish (67% to 73%). It is released in R9. The vectors in `keywords` were made with the same code, but the API no longer uses them.

#### D13. Pay prediction

- `scripts/train_salary.py` replaces the two old scripts. It trains on the cleaned pay in the `salary` schema (stated in the field or the text, never XING's estimates), one model per country.
- Compare the trial's linear model with LightGBM and with both combined. Train on all ads up to the test date, not the trial's sample. Use the new categories if they help.
- Each model also estimates its own error. That sets the limit in §3 and the width of the range shown.
- Test as in §1.9, on ads newer than the training data. Look by hand at the 50 worst misses per country.
- Germany's estimates are returned by the API, but showing them on JobDE is a separate decision.

**Result, 30 December 2026.** Every target in §3 is met in all six countries. Tested on ads published from 15 November, whose title and employer the model hadn't seen; it learned from the ads before that date.

| | Ads tested | Get an estimate | Within 20% of the real pay | Off by more than half | Today's model: within 20% | Today's: off by more than half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Australia | 4,013 | 100% | 82% | 2.6% | 39% | 25.1% |
| Canada | 18,520 | 100% | 81% | 1.3% | 37% | 21.9% |
| Germany | 3,567 | 99% | 80% | 2.1% | no model | no model |
| UK | 28,638 | 100% | 78% | 2.5% | 51% | 11.6% |
| US | 20,589 | 81% | 77% | 1.5% | 29% | 29.8% |
| Singapore | 40,203 | 65% | 77% | 2.0% | 42% | 22.5% |

Today's model is scored on those of the ads for which it had saved an estimate (3,373 in the UK). On the same ads the new one has 69–84% within 20%.

- **Three models compared** (all ads, within 20%):

| | AU | CA | DE | GB | US | SG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear only | 79% | 80% | 78% | 76% | 72% | 68% |
| LightGBM alone (tried on two) | 79% | | 80% | | | |
| **Both combined (chosen)** | **82%** | **81%** | **80%** | **78%** | **73%** | **69%** |

- **The limit** for giving an estimate is set on the newest 45 days of ads. A limit set on older ads left Singapore at 73%.
- **Range:** ±14–17% typically; the real middle is inside it for 65–68% of the ads.
- **New or stored categories** made no difference (tried on Germany). The new ones are used, because that's what the API will have.
- **The 50 worst misses per country**, read by hand: most are wrong or part-time pay in the ad itself (daily pay marked as hourly, pay for 3 days a week given per month, a super contribution or base pay only). Real mistakes of the model: some doctors and law jobs, interns and trainees, and the Hilton hotel in Mainz.
- **Ads without stated pay**, the ones that will get estimates: their real pay is unknown, so the figures above can't be checked on them. On about 3,100 recent ones the estimates look plausible; 82% get one in the US, 99–100% in Australia, Canada, Germany and the UK. In Singapore only 18 such ads were found, and 4 got one.
- **Speed and memory:** 5 ms per ad; about 140 MB per process for all six countries, so about 0.6 GB for the API's 4 processes.
- **Files:** `app/services/pay_predictor.py`, `scripts/train_salary.py` (test 30 minutes, final training 32 minutes), models in `models/salary/` on the server, trained on all ads up to 27 or 28 December. The three old scripts in `ml/scripts` are deleted; `app/services/salary_predictor.py` went too on 31 December; its model files go in R7.

#### D14. API

- Load the new pay models from `SALARY_MODEL_PATH`. Results come in the same fields, so the boards need no change.

- Load one categoriser per language from the folder in `CATEGORIZER_MODEL_PATH`, and always use the `job_titles` list. The old categoriser, title matching and pay models are removed: the owner wants no way back (31 December 2026). An English or French ad then gets no category if its model is missing.
- `/v1/process` has a mode in which the categoriser always decides. The source's category is accepted as a fallback only if D10 shows it's needed. Callers that send `category_id` as today get today's behaviour.
- All five languages get a category (above their confidence limit) and a title. Application email and expiry stay English and French only.
- `/v1/embed` uses the same title list, so employer jobs and resumes match the imported ads.
- Tests for each language, a missing model file, low confidence and both ways of sending a category.

**Result, 31 December 2026.** Built and tested; the live API is unchanged until R7.

- **Settings:** two folders, `CATEGORIZER_MODEL_PATH` and `SALARY_MODEL_PATH`. The switch `JOB_TITLES` and `INTELLIGENCE_MODELS_PATH` are gone. If one model file is missing or broken, only that language's category or that country's pay is left out, and the error is logged.
- **Letting the categoriser decide** needs no new field: a caller that leaves out `category_id` gets the model's category, one that sends it gets it back. The request and answer formats are unchanged, so the Parser's contract check still passes.
- **`distance`** of a title is now 0.8 × (1 − score), so between 0 and 0.4. MyCarriera hides titles above 0.42, and the other boards only store the number.
- **`/v1/embed`** finds the category itself when none is sent, which the boards' runner never does. Without it, most employer jobs and resumes would get no title.
- **Pay** is estimated in every language, because the models are per country. It needs no category.
- **Memory:** `app/services/model_file.py` stores the models so that all processes share their big arrays. A process with all new models needs about 2.6 GB of its own, the same as a live one today, plus about 0.4 GB shared by all. The job-title model no longer costs 1.6 GB.
- **Time:** about 0.3 seconds more per ad, for the vector of the title alone. Live, a long ad takes about 2 seconds, nearly all of it for its vector.
- **Checked** next to the live API on 36 recent ads in six languages: clean text, email, expiry date and vector are the same as live. 24 of the 30 ads in the five languages got a title, against 10 today. 25 new tests.
- **Still to do for the boards:** MyCarriera shows a title only if its own `keywords` table has it, and Workus looks names up there too. Without the 344 new jobs in these tables, ads with a new title would show none. Added to D16.

#### D15. Parser

- For boards with Jobl on: take Jobl's category instead of the source's. Boards without Jobl keep using `category_map`.
- Add a Jobl switch for UJob's and JobDE's own runs. Trabajo needs only its existing switch (R8).
- If Jobl doesn't answer after 3 tries, the ad is saved with the map's category, as now. This is only a safety net: from 30 November to 29 December, none of the 158,527 ads on boards that really use Jobl was saved without it.
- telecommut.com's own run ignores the switch too: it's on for Canada, but none of its 1,280 ads in that time went through Jobl. The new switch must leave Telecommut as it is.

**Result, 31 December 2026.** Built in the Parser repo; not deployed (R7).

- **Category:** the Parser no longer sends the source's category, so Jobl picks one. Its answer is saved, "Other" included. The map's category stays when Jobl doesn't answer or has no model for the language. Boards without Jobl keep using the map.
- **Order:** the Parser must be released after Jobl has its new settings. Before that, English and French ads would be categorised by the old model.
- **UJob and JobDE:** five new rows in the admin panel's Destinations: `ujob.uk` for uk.linkedin.com, reed.co.uk and cv-library.co.uk, and `jobde.org` for de.linkedin.com and xing.com. They are added switched off, by migration `0011`. The per-city quotas don't change. In the day before, these runs saved 968 and 1,446 ads.
- **Telecommut** ignores its switch, as before.
- **Two manual maintenance jobs** needed a change. `category_update` puts the map's categories back on saved ads; it now leaves the ads of boards with Jobl alone. `process` checks saved ads' pages; it leaves out UJob and JobDE, as before.
- **Tests:** 9 new ones, plus one of the migration on a real PostgreSQL 17, also as a user without special rights.

#### D16. Trabajo, UJob and JobDE

- Import and store the job title's id, name and distance: one D1 migration per repo.
- Use the title in search and search suggestions, as the six other repos do. The search index has to be rebuilt with an extra column, so a script refills it from the ads already on the site.
- MyCarriera and Workus: fill their `keywords` tables from the new list, so that the new titles are shown and can be searched (D14). Before the boards get the first new titles, so ahead of Jobl in R7.
- Turn `***email_hidden***` into readable text, and do the same on the other boards that receive cleaned English ads and don't handle it yet.

**Result, 31 December 2026.** Built in seven board repos, deployed and checked the same day (R7, step 1).

- **Trabajo, UJob, JobDE:** the title's id, name and distance are imported (migrations 0029, 0026, 0026). The search finds an ad by its title too, and the suggestions list Jobl's titles first.
- **Search index:** the migration makes it again, empty. `pnpm jobs:reindex` refills it, newest ads first, with progress; it can be repeated or continued. Until it has run, the search finds only ads imported since. Active ads on 31 December: 38,207 (Trabajo), 23,103 (UJob), 58,170 (JobDE).
- **MyCarriera** (migration 0058): its list gets the 344 new titles and 66 older ones it lacked, and 621 rows get their new name or category. Live ads and CVs with a renamed title are renamed too. Row ids stay.
- **Workus** (migration 0050): the whole list again, with the titles' own ids. This also fixes an older bug: a title picked from the suggestions searched for a different one ("Store Manager" found Solution Architect jobs). On the UK board, all 7,366 ads whose title id was in the old table were affected.
- **`***email_hidden***`** becomes "(email hidden)", or the same in the board's language, when an ad is imported: Trabajo, UJob, JobDE, MyCarriera, JobRadars and SnapJobSearch. Up to 14% of the newest ads had the marker (JobRadars New Zealand). Ads already on the boards keep it until they expire. JobSpire, JobsUA and JobLocator get no such ads; Workus handled it already.
- **Checked:** type checks and tests of all seven repos; import, suggestions, search and refill on local copies of the three boards.
- **Open, owner's decision:** whether JobDE shows pay estimates. Not built.

#### D17. Check before release 2

- Send 1,000 recent ads through the old and new code. List what changes per language and board. **This is the last stop before live boards are affected.**
- Measure memory and speed. Expected for the categorisers: 20–50 MB per model and process, so up to about 1 GB in total. Measured in D14: no more per process than today, plus about 0.4 GB shared. Also about 4,600 more ads a day.
- Run the checks of the Parser and the changed board repos, one at a time. Finish the runbook.

**Result, 31 December 2026.** 1,114 ads of the last 48 hours went through the new code. The old side is what the Parser saved for the same ads. Nothing found that stops the release.

| Board | Ads | Category changes | In Other or without category, old → new | With a job title, old → new | Pay estimate, old → new (ads without stated pay) |
| --- | --- | --- | --- | --- | --- |
| Workus UK | 110 | 54% | 10 → 10 | 75 → 77 | 37 → 103 (103) |
| Workus US | 100 | 52% | 16 → 7 | 54 → 71 | 93 → 79 (93) |
| Workus CA | 90 | 48% | 1 → 11 | 72 → 59 | 82 → 82 (82) |
| Workus AU | 70 | 61% | 11 → 5 | 44 → 43 | 69 → 69 (69) |
| Workus SG | 60 | 45% | 7 → 4 | 44 → 40 | 4 → 0 (4) |
| Workus NZ, ZA | 42 | 48% | 2 → 2 | 30 → 30 | 0 → 0 (42) |
| SnapJobSearch | 100 | 54% | 2 → 9 | 68 → 70 | 92 → 75 (92) |
| JobRadars | 68 | 44% | 1 → 5 | 56 → 44 | 34 → 41 (53) |
| MyCarriera | 120 | 76% | 84 → 3 | 28 → 102 | 0 → 0 (116) |
| JobDE (from R8) | 120 | 85% | 75 → 8 | 0 → 92 | 0 → 106 (106) |
| UJob (from R8) | 110 | 86% | 75 → 5 | 0 → 77 | 0 → 69 (69) |
| Trabajo (from R8) | 124 | 44% | 6 → 7 | 0 → 87 | 0 → 0 (83) |

- **Text:** the cleaned text is the same as today's for every ad of the boards that use Jobl.
- **Categories:** 670 of 1,114 change. The old ones mostly name the employer's industry. In a random 50, read by Claude, about 45 changes were right or no worse; clear mistakes were rare ("PPC Deputy Director" to Transport).
- **Titles:** 135 ads lose the title they have today. In a random 30, many of the old titles were wrong ("Kennel Assistant" had Veterinary Assistant, "Apprentice Catering Equipment Technician" had Cleaning Technician). Some were useful, such as Store Manager for a deputy store manager. One wording to fix some day: Canadian practical nurses get the American "Licensed Vocational Nurse".
- **Pay:** the US and SnapJobSearch show fewer estimates, because unsure ones are left out (D13). The level stays about the same, but in Australia it drops by about 20% (median).
- **Speed:** 2.3 s for an ad with its vector, 1.9–2.0 s today.
- **Memory:** about 2.6 GB of its own per process, today 2.7. All new models are loaded by each process but shared.
- **Capacity, 4 workers:** 80 to 105 ads a minute at most, with the processor as the limit, so more workers wouldn't help. The busiest hour after R8 needs about 62 a minute. Enough, with little reserve at the peaks; D19 adds it.
- **Repo checks:** Parser 253 passed, Jobl 48 passed; the board repos were checked in D16 and haven't changed since.

#### D18. After release 2 (waits for R8)

- Check live answers for each language, the error logs and memory, and new ads on Trabajo, UJob, JobDE and MyCarriera.
- Categorise and match all SalaryIndex ads in the `salary` schema, and report how many still need Haiku. SalaryIndex continues with Task 6.

**So far, 31 December 2026**

- **Live check, first 45 minutes after R8:** no errors in Jobl's log, 2.8 GB per worker. New ads on Trabajo, MyCarriera, Workus and UK Job Desk have the new categories and titles. Ads for UJob and JobDE that went through Jobl haven't come in yet, so German and French live answers are still to be checked.
- **SalaryIndex:** `SalaryIndex/salary/scripts/04-run.sh` gives every kept ad its category and title, free, into `salary.ad_jobs` and `salary.title_matches`. A trial on 2,000 ads worked: 93 to 98% had a sure category and 61 to 81% a title, depending on the country. All 929,339 ads (521,008 different titles) take about 5 hours. It waits for R9, so that it uses the newly trained model.

#### D19. Vectors only where they are used (waits for R7; released in R9)

Owner, 31 December 2026. Jobl makes a vector for every ad, from the time when its own database was meant to serve the jobs. Today only Workus and MyCarriera use the vectors that come with imported ads. empleos.io doesn't use Jobl in the Parser: its own runner asks `/v1/embed`.

**Measured, 24 to 31 December 2026**

- Of about 63,000 calls to `/v1/process` in seven days, only about 21,000 (a third) ended as a saved ad on Workus or MyCarriera. The others went to boards without vectors, or the ad was dropped after the call.
- So choosing by board alone isn't enough: Jobl is often called before the board is known, to look for the application email. The vector has to come last, when the ad is about to be saved.
- The same ads with 2 workers on the live server, with 4 and 8 calls at once: 64 and 94 a minute with the vector, 360 and 460 without. The small vector of the title alone, which title matching needs, is included in both.
- With a third of the ads needing a vector, that makes about 200 ads a minute (calculated) instead of about 100.

**Jobl**

- `/v1/process` gets a field `with_vector`, true if left out, so other callers see no change. With false, `embedding` is null and everything else stays the same.
- `/v1/embed` gets a field `with_title`, true if left out. The Parser sends false, because it already has the title. It also omits the country, as `/v1/process` does, so the vector is made from the same text. The boards' runners don't change.

**Parser**

- `/v1/process` is always asked without the vector.
- After the last check, just before the ad is saved, an ad for a `workus.org` or `mycarriera.gr` board gets its vector from `/v1/embed`. The boards are a short list in `publish/destinations.py`, next to the one for UJob and JobDE.
- That call is tried once. If it fails, the ad is saved without a vector. The runners of Workus and MyCarriera already fetch missing vectors every few minutes.
- New saved contract with `/v1/embed` in it.

**Boards:** nothing to change.

**Drop `jobs.embedding` in the `jobl` database** (owner, 31 December 2026)

- About 36% of the 3.9 million rows still hold an old vector of 4 KB, about 6 GB of the table's 21 GB. New ads have had none since July: the sync doesn't copy them.
- Nothing uses its contents, and no index, view or function depends on it. `jobl-sync` names it in its update statement, so the new code must be pulled before the column is dropped. `keywords.embedding` and `job_titles.embedding` stay.
- A migration drops the column. The field goes from `app/models/job.py`.
- `scripts/assign_keywords.py` and `scripts/test_keywords.py` are deleted: they match titles by this column, which `job_titles` replaces. `job_keywords` itself isn't touched.
- SalaryIndex doesn't need it: D18 matches by the ad's title, with vectors made on the spot. Two of its finished trial scripts (`03-probe.py`, `03-predict.py`) and the scan queries read the column and can't be repeated afterwards; their results are in the reports.
- Dropping the column doesn't free the disk space. For that the table is rewritten with `VACUUM FULL`, which locks it. Only the sync is affected, since the API doesn't read `jobs`. There is room: 138 GB free.
- The migration is tried up and down on a throwaway PostgreSQL. Going down brings back the empty column, not the vectors.

**Checks**

- Tests in both repos: with and without the field, each kind of board, the early call for the email, a failed vector call.
- 200 recent ads the old and new way: category, title, pay, text and email must be identical. The vectors must be practically the same (cosine similarity at least 0.99 for every ad); they may differ slightly where an email address was hidden in the text.
- The speed test again with the real mix.

**Result, 31 December 2026.** Built in both repos, not released yet.

- **200 recent ads, old and new way:** category, title, pay, text and email are identical for all 200. 194 vectors are exactly the same and 198 are above 0.99. The other two are at 0.985 and 0.982, below the limit set above. Both calls detect the same language there; the exact cause wasn't traced. Leaving out the language label alone changes a vector more than that, so it's accepted.
- **Speed with the real mix** (every third ad also asks for its vector), only 2 workers and other work on the server: 153 ads a minute with 6 at once, 195 with 12. The busiest hour needs about 62. The slowest call took 11.5 s; the Parser waits 30.
- **Tests:** Jobl 53 passed; Parser 264 passed, 15 skipped. The migration ran up, down and up on a throwaway PostgreSQL with the live structure, and the sync's insert and update work without the column.

**After R9:** check that new ads on Workus and MyCarriera have vectors, that the runners' queues don't grow, and the calls and processor load at the busiest hour.

---

## 6. Time and cost

| Part | Time |
| --- | --- |
| D1–D4 (release 1) | about 2–3 hours, across eight repos |
| D6–D8 | about 1–2 hours |
| D9 | about 1 hour, 24 at most (Anthropic's queue) |
| D10–D13 | about 3–4 hours, plus the owner's look at the titles |
| D14–D17 | about 2–3 hours |

Total cost: about $11: $0.77 for the trial, $6.64 for the training ads' categories and $3.70 for their job titles (D12).

## 7. Built so far

**D1–D4 (release 1), 30 December 2026.** Released the same day (R1 and R2).

- **Boards:** the six repos no longer import the four fields, and SnapJobSearch's Facebook posts use the new order. Migrations: SnapJobSearch 0028, JobRadars 0037, JobSpire 0036, JobsUA 0030, MyCarriera 0057, Workus 0049. SnapJobSearch needed no new index: the existing one on status and date serves the query.
- **Parser:** the fields and the unused `/v1/embed` code are gone, the UK is sent as `GB`, migration 0010, new saved contract.
- **Jobl:** revenue, skills, `/v1/classify`, `/v1/extract`, the document type, the title normaliser and the resume import are gone. Migration `b7d8e9f0a1c2`.
- **Also removed in Jobl:** all scripts that trained the vector model, the reranker and the extractor, because they need the resumes, and two one-off scripts that filled the retired columns from the Parser's old MariaDB. They stay in git history (last commit with them: `0d0a3e0`). `export_onnx.py` stays, for the vector model only.

**Checks**

- 1,000 recent ads through the old and new Jobl code: the only differences are the retired fields and predicted pay on 203 UK ads that had none before (all UK ads without stated pay). The vector model was replaced by a stand-in for this run, with the texts sent to it compared: all 1,200 the same. 40 of the ads also went through the real model: same vectors.
- Without the skills step, everything except the vector took about 77 seconds for the 1,000 ads instead of more than 275.
- Each board's import code ran in an isolated Workers runtime, before and after its migration, also with an ad that still carries the old fields. The Facebook order is right.
- The Parser's and Jobl's migrations ran up, down and up again on a throwaway PostgreSQL, Jobl's on the live table structure.
- All repos' own checks pass.

**D5, 30 December 2026.** All 25 sites, the Parser and Jobl run the new code without the old columns.

- Imports, Facebook posts in the new order and the first LinkedIn run (Canada) worked, without errors in the logs.
- 20 UK LinkedIn ads sent through the live Parser code all got predicted pay; sent as `uk`, none of 5 did.
- The migration failed on Workus UK, the Workus board with the most ads, with an internal Cloudflare error (code 7500). Dropping the columns one at a time worked.

**D6, 30 December 2026.** Committed; R4 is next, which also moves the repo from `~/Jobl/api.jobl.ai` to `~/Jobl` and renames it to `Jobl`. `EXPORT_DESTINATION=jobl.ai` stays: it is the name under which the sync remembers how far it has read.

- `labelling/category-rules.md` (rules version 1, with examples in four more languages), migration `c1e2f3a4b5d6`, and `scripts/label_sample.py`, `label_ads.py` and `label_import.py` with their shared `labelling_common.py`.
- Checked on a throwaway PostgreSQL with the live table structure and about 55,000 real ads: the migration up, down and up; import, selection, storing labels, and starting again after a stop.
- The selection also ran on the live data without storing anything: every language reaches its number of ads.
- `label_ads.py` ran against a stand-in for Anthropic's API, with refused, cut-off, unreadable and expired answers and an interrupted batch. No real call has been made yet.

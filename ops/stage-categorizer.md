# Jobl clean-up, categories and job titles: your steps

The plan and my steps are in [DEV_PLAN.md](../DEV_PLAN.md). Steps marked draft get their final commands in D17.

# Release 1: retire revenue prediction, skills and unused parts

## R1. Release

In this order. Nothing is deleted from a database yet.

1. **Six board repos:** SnapJobSearch, JobRadars, JobSpire, JobsUA, MyCarriera and Workus. Commit and push, then in each:

   ```
   pnpm deploy:all
   ```

   **Without `--migrate`, until R2:** the old importer writes to the columns the new migration drops.

2. **Parser:** commit, push, then on the Parser server:

   ```
   cd ~/Parser && git pull && ~/.local/bin/uv sync --frozen --no-dev
   sudo systemctl restart parser-web parser-sched
   date -u
   ```

   Keep the time that `date` prints: R2 needs it.

3. **Resume import:** on the Jobl server, delete the `jobl-sync-resumes` line with `crontab -e`. This comes before the next step, because the new code no longer has that command.

4. **Jobl:** commit, push, then on the Jobl server:

   ```
   cd ~/Jobl/api.jobl.ai && git pull
   sudo systemctl restart jobl-api
   ```

Then tell me, and I check the release (D5).

**Way back:** revert the commit and deploy again. Until R2 all old columns and tables are still there.

## R2. Drop the old columns and data (waits for D5)

This deletes the stored revenue predictions, the skills and the copy of resumes **for good**.

1. **Boards:** in each of the six repos:

   ```
   pnpm db:migrate --all --remote
   ```

2. **Parser:** a run keeps the code it started with, and an old one still writes to these columns. On the Parser server, list the runs with their start times:

   ```
   systemctl show 'parser-run@*' -p Id -p ActiveEnterTimestamp --state=active
   ```

   When none of them started before the time from R1:

   ```
   cd ~/Parser && ~/.local/bin/uv run --no-dev alembic upgrade head
   ```

3. **Jobl:** on the Jobl server, not around 00:10 or 12:10 UTC, when the sync runs:

   ```
   cd ~/Jobl/api.jobl.ai && .venv/bin/alembic upgrade head
   ```

   If 2 or 3 stops with `lock timeout`, the table was busy and nothing was changed: run it again.

4. **Files:** on the Jobl server:

   ```
   rm -r ~/Jobl/data/resumes ~/Jobl/api.jobl.ai/data/esco
   rm ~/Jobl/api.jobl.ai/models/profitability_*
   ```

5. **Settings, optional:** these lines in Jobl's `.env` no longer do anything: `MODEL_DIR`, `NUM_BEAMS`, `MAX_NEW_TOKENS`, `MAX_INPUT_LENGTH`, `RESUME_XML_FEEDS_DIR`.

# Release 2: categories and job titles

## R3. Anthropic API key

You can do this at any time before D8.

1. Create a key in the Claude Console and set a monthly spend limit of $20 there.
2. On the Jobl server, add it to `~/Jobl/api.jobl.ai/.env`:

   ```
   ANTHROPIC_API_KEY=
   ```

Please don't paste the key into the chat. The API service doesn't use it; only the labelling script does.

## R4. New tables

Commit and push, then on the Jobl server:

```
cd ~/Jobl/api.jobl.ai && git pull
.venv/bin/pip install -e '.[scripts]'
.venv/bin/alembic upgrade head
```

This adds two empty tables and the `anthropic` package. The API doesn't use either yet, so it needs no restart, and no existing table changes.

Then tell me, and I choose the ads (D7).

## R5. Approve the labelling price (waits for D8)

I report the exact price from the trial. The full run starts only after your yes.

## R6. Look through the job titles (waits for D11)

I give you the list as a file, with new, merged and dropped titles marked.

## R7. Release (draft, waits for D17)

Read the list of changes from D17, then release in this order:

1. **Jobl:** commit, push, `git pull` on the Jobl server, add these to `.env`, then `sudo systemctl restart jobl-api`:

   ```
   CATEGORIZER_MODEL_DIR=models/categorizer
   JOB_TITLES=true
   SALARY_MODELS_DIR=models/salary
   ```

2. **Trabajo, UJob and JobDE:** commit, then `pnpm deploy:all --migrate`, then refill the search index (command added in D17). Deploy any other board repo that D16 changed.
3. **Parser:** commit, push, then as in R1.

**Way back:** remove the three lines from `.env` and restart Jobl.

## R8. Switch Jobl on for the three boards (draft, waits for R7)

- **Trabajo:** in the Parser's admin panel, turn on the Jobl switch (`process`) for the `trabajo.bz` destinations (24 rows).
- **UJob and JobDE:** steps added in D15.

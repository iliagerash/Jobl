# Jobl clean-up, categories and job titles: your steps

The plan and my steps are in [DEV_PLAN.md](../DEV_PLAN.md). Steps marked draft get their final commands in D17.

# Release 1: retire revenue prediction, skills and unused parts

Done on 30 December 2026. The paths below are the ones from before R4.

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

1. Create a key in the Claude Console and set a monthly spend limit of $20 for its organization or workspace; a single key can't have one. Max includes $100 of API credit a month once the organization is linked in Claude.ai under Settings > Billing.
2. On the Jobl server, add it to `~/Jobl/.env`:

   ```
   ANTHROPIC_API_KEY=
   ```

Please don't paste the key into the chat. The API service doesn't use it; only the labelling script does.

## R4. Move the repo up to ~/Jobl, and add the new tables

Not around 00:10 or 12:10 UTC, when the sync runs. Jobl is away only for the few seconds of the restart in step 5. Until then it keeps running from the old folder.

1. **GitHub:** in the settings of `iliagerash/api.jobl.ai`, rename the repo to `Jobl`. On the laptop:

   ```
   cd ~/Work/Jobl
   git remote set-url origin git@github.com:iliagerash/Jobl.git
   ```

   Then commit and push.

2. **New Python environment:** on the Jobl server. It gets exactly the package versions of the old one, because another scikit-learn could change what the models answer. This takes about 2 minutes and changes nothing that is running.

   ```
   cd ~/Jobl
   api.jobl.ai/.venv/bin/pip freeze --exclude-editable > /tmp/jobl-packages.txt
   python3 -m venv .venv
   .venv/bin/pip install -r /tmp/jobl-packages.txt
   ```

3. **Move the repo:** everything except the old environment, which the running service still uses.

   ```
   cd ~/Jobl
   git -C api.jobl.ai remote set-url origin git@github.com:iliagerash/Jobl.git
   git -C api.jobl.ai pull
   rmdir data
   find api.jobl.ai -mindepth 1 -maxdepth 1 ! -name .venv -exec mv -t . {} +
   .venv/bin/pip install -e '.[scripts]'
   ```

   `rmdir` only removes the folder if it's empty. If it complains, stop and tell me.

4. **Paths:** in `~/Jobl/.env`, set

   ```
   INTELLIGENCE_MODELS_PATH=models
   ```

   and change the sync's line in the crontab:

   ```
   crontab -l | sed 's#/home/webadmin/Jobl/api.jobl.ai#/home/webadmin/Jobl#' | crontab -
   crontab -l | grep jobl-sync
   ```

   The line should now start its command with `cd /home/webadmin/Jobl &&`. The log file stays where it is.

5. **Switch over, and add the tables:**

   ```
   sudo cp ~/Jobl/deploy/jobl-api.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl restart jobl-api
   cd ~/Jobl && .venv/bin/alembic upgrade head
   ```

   The migration adds two empty tables and changes no existing one.

6. **Check:** the service loads its models for up to a minute, then this answers `{"status":"ok"}`:

   ```
   curl -s localhost:8001/v1/health
   ```

   Then tell me. I check that it answers from the new folder and that the sync can start, and choose the ads (D7).

7. **Clean up, after my check:** the old folder then holds only the old environment.

   ```
   ls -A ~/Jobl/api.jobl.ai
   rm -r ~/Jobl/api.jobl.ai
   ```

**Way back, before step 7:** move everything back and restore the service file:

```
cd ~/Jobl
find . -mindepth 1 -maxdepth 1 ! -name .venv ! -name api.jobl.ai ! -name logs -exec mv -t api.jobl.ai {} +
sudo sed -i 's#/home/webadmin/Jobl#/home/webadmin/Jobl/api.jobl.ai#' /etc/systemd/system/jobl-api.service
sudo systemctl daemon-reload && sudo systemctl restart jobl-api
crontab -l | sed 's#cd /home/webadmin/Jobl &&#cd /home/webadmin/Jobl/api.jobl.ai \&\&#' | crontab -
```

## R5. Approve the labelling price (waits for D8)

The trial's price for the 135,803 training ads: about $6.80 in batch mode. The full run starts only after your yes.

Commit and push, then on the Jobl server (no restart needed, only the labelling script changed):

```
cd ~/Jobl && git pull
```

Then I start the run and check the result (D9).

## R6. Look through the job titles (done 30 December, by Claude)

You left this to me. Every title was proofread and the list is loaded; the result is in `DEV_PLAN.md`, D11. If you ever see a wrong title, tell me which one, or correct it in `labelling/job-titles.csv` and tell me it's done.

## R7. Release

Release in this order:

1. **Boards** (done and checked 31 December). This step doesn't wait for D17. In each repo commit, push, and run:

   | Repo | Command |
   | --- | --- |
   | MyCarriera, Workus | `pnpm deploy:all --migrate` |
   | JobRadars, SnapJobSearch | `pnpm deploy:all` |
   | Trabajo | `pnpm deploy:all --migrate && pnpm jobs:reindex --board trabajo --remote` |
   | UJob | `pnpm deploy:all --migrate && pnpm jobs:reindex --board ujob --remote` |
   | JobDE | `pnpm deploy:all --migrate && pnpm jobs:reindex --board jobde --remote` |

   `jobs:reindex` refills the search index and shows its progress. Until it finishes, the search on that board misses older ads, so run it straight after the deploy. If it stops, run it again.

   For Trabajo, UJob and JobDE also run `git pull` in the repo on rekrut: the import there has to pass the titles on.
2. **Jobl:** the list of changes is in the plan, D17. On the Jobl server:

   ```
   cd ~/Jobl && git pull
   .venv/bin/pip install scikit-learn==1.10.0
   ```

   In `~/Jobl/.env`, **before the restart**:

   - Change this line (it was `models/categorizer.pkl`):

     ```
     CATEGORIZER_MODEL_PATH=models/categorizer
     ```

   - Replace `INTELLIGENCE_MODELS_PATH=models` with:

     ```
     SALARY_MODEL_PATH=models/salary
     ```

   With the old lines Jobl would start, but give no categories and no pay estimates.

   Then restart. Answers stop for about 20 seconds. Ads the Parser handles in that time are saved without Jobl, with the source's text and category.

   ```
   sudo systemctl restart jobl-api
   ```

   There is no migration to run.
3. **Parser**, only after step 2, on the Parser server (the code is pushed):

   ```
   cd ~/Parser && git pull && ~/.local/bin/uv sync --frozen --no-dev
   ~/.local/bin/uv run --no-dev alembic upgrade head
   sudo systemctl restart parser-web parser-sched
   ```

   The migration comes before the restart. It only adds five rows, switched off.

**No way back** (your decision, 31 December): the old categoriser, title matching and pay models are out of the code. After step 2 works, delete their files on the Jobl server:

```
cd ~/Jobl/models && rm categorizer.pkl salary_??.pkl salary_categories.json salary_metrics.json
```

## R8. Switch Jobl on for the three boards (waits for R7)

- **Trabajo:** in the Parser's admin panel, turn on the Jobl switch (`process`) for the `trabajo.bz` destinations (24 rows).
- **UJob and JobDE:** on the same page (Destinations), turn on `process` in the market `uk` for the three `ujob.uk` rows, and in `germany` for the two `jobde.org` rows. The rows were added in R7, step 3.

**Way back:** turn the switch off again. It counts from the next ad on.

## R9. Vectors only where they are used

1. **Jobl** first. Nothing changes yet, because the new fields are optional. Answers stop for about 20 seconds.

   ```
   cd ~/Jobl && git pull && sudo systemctl restart jobl-api
   ```

2. **Parser** second. From then on only ads for Workus and MyCarriera get a vector. There is no migration.

   ```
   cd ~/Parser && git pull && sudo systemctl restart parser-web parser-sched
   ~/.local/bin/uv run --no-dev parser joblai check
   ```

   The last command must say that it matches the saved contract. Imports that are already running finish with the old code.
3. **Train the title matching again**, after step 1. The vectors of the title list were slightly wrong (DEV_PLAN.md D12, correction). The API keeps answering with the old model until the restart at the end. The first command takes about 18 minutes, the second about 5; both show their progress.

   ```
   cd ~/Jobl
   nice .venv/bin/python scripts/load_job_titles.py
   nice .venv/bin/python scripts/train_job_titles.py --output models/job_titles.new.pkl
   ```

   In the last lines, `all` must say about 73% given, of them about 95% right. Then:

   ```
   mv models/job_titles.new.pkl models/job_titles.pkl && sudo systemctl restart jobl-api
   ```
4. **Jobl's database**, after step 1. This deletes the old vectors in `jobs` **for good**.

   ```
   cd ~/Jobl && .venv/bin/alembic upgrade head
   ```

   If it stops with `lock timeout`, the table was busy and nothing was changed: run it again.
5. **Free the disk space** (about 6 GB). This rewrites `jobs` and locks it meanwhile. Not around 00:10 or 12:10 UTC, when the sync runs, and not while the SalaryIndex script runs (step 6). The API keeps answering. It prints a line every 10 seconds; the indexes come after the table.

   ```
   DB=$(grep '^DATABASE_URL=' ~/Jobl/.env | cut -d= -f2- | tr -d '"' | sed -E 's/\+psycopg2?//')
   psql "$DB" -c 'VACUUM (FULL, ANALYZE) jobs' &
   while kill -0 $! 2>/dev/null; do sleep 10; psql "$DB" -At -F ' · ' -c "SELECT date_trunc('second', now() - a.query_start), p.phase, round(100.0 * heap_blks_scanned / nullif(heap_blks_total, 0)) || '% of the table read', index_rebuild_count || ' indexes done' FROM pg_stat_progress_cluster p JOIN pg_stat_activity a USING (pid)"; done
   psql "$DB" -c "SELECT pg_size_pretty(pg_total_relation_size('jobs'))"
   ```

6. **SalaryIndex**, after steps 3 and 5, on the laptop. It gives the 929,339 SalaryIndex ads a category and a job title, about 5 hours, free. It runs on the Jobl server with low priority and goes on when the window is closed. Run it again to see the progress; after a stop it continues where it was. `./04-run.sh stop` stops it.

   ```
   cd ~/Work/SalaryIndex/salary/scripts && ./04-run.sh
   ```

**Way back:** put the Parser back to the commit before. Jobl can stay as it is. The dropped vectors can't be brought back, and nothing needs them.

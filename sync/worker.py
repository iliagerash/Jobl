import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import httpx
from sqlalchemy import create_engine, text

from app.services.language import detect_language_code

logger = logging.getLogger("jobl.sync")

# Each run starts this far below its cursor: the Parser gives ids at insert and commits can
# land out of order, so a job committed late would otherwise be skipped; the upsert into
# `jobs` is idempotent (the Parser's MIGRATION_PLAN.md §3.10).
OVERLAP = 1000
ATTEMPTS = 4


@dataclass
class SyncResult:
    fetched: int
    marked_exported: int  # kept for the log line: the Parser keeps no export marker any more
    upserted: int


class ExportApi:
    """The Parser's /export/v1/all routes: its markets, and every job of a market above a cursor,
    oldest first."""

    def __init__(self, base_url: str, token: str, ca_file: str) -> None:
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            verify=ca_file,
            timeout=120,
        )

    def page(self, market: str, after_id: int, limit: int) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(ATTEMPTS):
            try:
                r = self.client.get(
                    "/export/v1/all/jobs", params={"market": market, "after_id": after_id, "limit": limit}
                )
                if r.status_code in (401, 403, 404, 422):
                    r.raise_for_status()  # no retry: the token, the allowlist or the market is wrong
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 403, 404, 422):
                    raise
                last = e
            except httpx.HTTPError as e:
                last = e
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"export API unreachable for {market}: {last}")

    def markets(self) -> list[dict[str, Any]]:
        """Every Parser market: code, country_code, currency, enabled."""
        r = self.client.get("/export/v1/all/markets")
        r.raise_for_status()
        return list(r.json()["markets"])

    def close(self) -> None:
        self.client.close()


class SyncWorker:
    def __init__(
        self,
        export_url: str,
        export_token: str,
        ca_file: str,
        target_database_url: str,
        export_destination: str,
    ) -> None:
        self.export_url = export_url
        self.export_token = export_token
        self.ca_file = ca_file
        self.target_database_url = target_database_url
        self.export_destination = export_destination  # the cursor's key in sync_state

    def run_once(
        self,
        batch_size: int,
        only_dbs: set[str] | None = None,
        only_countries: set[str] | None = None,
        resync: bool = False,
    ) -> SyncResult:
        logger.info("sync iteration started batch_size=%s source=%s", batch_size, self.export_url)
        logger.info("target_db=%s", self._redact_url(self.target_database_url))
        api = ExportApi(self.export_url, self.export_token, self.ca_file)
        self._add_new_markets(api)
        source_countries = self._load_source_countries()
        if only_dbs:
            source_countries = [c for c in source_countries if str(c["db_name"]) in only_dbs]
        if only_countries:
            normalised = {c.strip().upper() for c in only_countries}
            source_countries = [
                c for c in source_countries if self._normalize_country_code(c.get("country_code")) in normalised
            ]
        logger.info("source countries loaded count=%s", len(source_countries))

        total_fetched = 0
        total_upserted = 0
        target_engine = create_engine(self.target_database_url, pool_pre_ping=True)
        try:
            for country in source_countries:
                db_name = str(country["db_name"])  # the Parser's market code
                config = country.get("config")
                cursor = 0 if resync else self._get_last_job_id(target_engine=target_engine, source_db=db_name)
                after_id = max(0, cursor - OVERLAP)
                fetched = upserted = skipped = batches = 0
                try:
                    while True:
                        page = api.page(db_name, after_id, batch_size)
                        jobs = page.get("jobs") or []
                        if not jobs:
                            break
                        rows, skip = self._filter_rows_for_country_code_requirement(
                            jobs, self.country_code_in_city_enabled(config)
                        )
                        payload = self._build_jobs_payload(
                            rows=rows,
                            source_db=db_name,
                            default_country_code=self._normalize_country_code(country.get("country_code")),
                            default_currency=self._normalize_currency(country.get("currency")),
                            currency_in_job=self.currency_in_job_enabled(config),
                        )
                        self._upsert_jobs(target_engine=target_engine, payload=payload)
                        after_id = int(page.get("last_id") or jobs[-1]["id"])
                        if after_id > cursor:
                            cursor = after_id
                            self._set_last_job_id(target_engine=target_engine, source_db=db_name, last_job_id=cursor)
                        batches += 1
                        fetched += len(jobs)
                        upserted += len(payload)
                        skipped += skip
                        logger.info(
                            "batch progress db=%s batch=%s fetched=%s totals(fetched=%s, upserted=%s, skipped=%s)",
                            db_name, batches, len(jobs), fetched, upserted, skipped,
                        )
                    logger.info(
                        "country sync completed db=%s fetched=%s upserted=%s skipped=%s cursor=%s",
                        db_name, fetched, upserted, skipped, cursor,
                    )
                    total_fetched += fetched
                    total_upserted += upserted
                except Exception:
                    logger.exception("country sync failed db=%s", db_name)
        finally:
            api.close()
            target_engine.dispose()
        return SyncResult(fetched=total_fetched, marked_exported=0, upserted=total_upserted)

    def _add_new_markets(self, api: ExportApi) -> None:
        """Adds the Parser's markets that source_countries lacks, with its country and currency and
        no config: right for a market of one country. Only a market of many countries (americas)
        needs one, set by hand. Rows are never changed or removed here."""
        try:
            markets = api.markets()
        except Exception:
            logger.exception("market list failed; syncing the known markets only")
            return
        engine = create_engine(self.target_database_url, pool_pre_ping=True)
        try:
            with engine.begin() as conn:
                for m in markets:
                    added = conn.execute(
                        text(
                            """
                            INSERT INTO source_countries (db_name, country_code, currency, config)
                            VALUES (:db_name, :country_code, :currency, NULL)
                            ON CONFLICT (db_name) DO NOTHING
                            """
                        ),
                        {
                            "db_name": m["code"],
                            "country_code": self._normalize_country_code(m.get("country_code")),
                            "currency": self._normalize_currency(m.get("currency")),
                        },
                    ).rowcount
                    if added:
                        logger.warning(
                            "new market added db=%s country_code=%s currency=%s config=NULL "
                            "(set country_code_in_city and currency_in_job if it spans several countries)",
                            m["code"], m.get("country_code"), m.get("currency"),
                        )
        finally:
            engine.dispose()

    def _load_source_countries(self) -> list[dict[str, object | None]]:
        engine = create_engine(self.target_database_url, pool_pre_ping=True)
        try:
            with engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT db_name, country_code, currency, config
                        FROM source_countries
                        ORDER BY db_name
                        """
                    )
                ).mappings()
                return [
                    {
                        "db_name": row["db_name"],
                        "country_code": row["country_code"],
                        "currency": row["currency"],
                        "config": row["config"],
                    }
                    for row in rows
                ]
        finally:
            engine.dispose()

    def _get_last_job_id(self, target_engine, source_db: str) -> int:
        query = text(
            """
            SELECT last_job_id
            FROM sync_state
            WHERE source_db = :source_db
              AND destination = :destination
            """
        )
        with target_engine.connect() as conn:
            row = conn.execute(
                query,
                {"source_db": source_db, "destination": self.export_destination},
            ).first()
            if not row:
                return 0
            return int(row[0] or 0)

    def _set_last_job_id(self, target_engine, source_db: str, last_job_id: int) -> None:
        query = text(
            """
            INSERT INTO sync_state (source_db, destination, last_job_id)
            VALUES (:source_db, :destination, :last_job_id)
            ON CONFLICT (source_db, destination)
            DO UPDATE SET
                last_job_id = EXCLUDED.last_job_id,
                updated_at = NOW()
            """
        )
        with target_engine.begin() as conn:
            conn.execute(
                query,
                {
                    "source_db": source_db,
                    "destination": self.export_destination,
                    "last_job_id": last_job_id,
                },
            )

    def _filter_rows_for_country_code_requirement(
        self, rows: list[dict[str, Any]], require_country_code_from_city: bool
    ) -> tuple[list[dict[str, Any]], int]:
        """americas: a job whose city names no country is skipped, as before."""
        if not require_country_code_from_city:
            return rows, 0
        kept = [r for r in rows if self._normalize_country_code(r.get("country_code")) is not None]
        return kept, len(rows) - len(kept)

    def _build_jobs_payload(
        self,
        rows: list[dict[str, Any]],
        source_db: str,
        default_country_code: str | None,
        default_currency: str | None,
        currency_in_job: bool,
    ) -> list[dict[str, object | None]]:
        """The export API's canonical fields as Jobl's `jobs` columns."""
        payload: list[dict[str, object | None]] = []
        now = datetime.now(timezone.utc)
        for row in rows:
            country_code = self._normalize_country_code(row.get("country_code")) or default_country_code
            job_currency = self._normalize_currency(row.get("salary_currency")) if currency_in_job else None
            expires_at = _when(row.get("valid_through"))
            payload.append(
                {
                    "source_db": source_db,
                    "source_job_id": row["id"],
                    "site_id": row["site_id"],
                    "external_id": row["external_id"],
                    "title": row["title"],
                    "description": row["description_html"],
                    "company_id": row["company_id"],
                    "company_name": row["company_name"],
                    "site_title": row["site_name"],
                    "url": row["apply_url"],
                    "city_id": row.get("city_id"),
                    "city_title": row.get("city_name"),
                    "region_id": row.get("region_id"),
                    "region_title": row.get("region_name"),
                    "country_code": country_code,
                    "language_code": detect_language_code(
                        title=row.get("title"),
                        description=row.get("description_html"),
                        country_code=country_code,
                        source_db=source_db,
                    ).language_code,
                    "salary_min": _num(row.get("salary_min")),
                    "salary_max": _num(row.get("salary_max")),
                    "salary_period": row.get("salary_period"),
                    "salary_currency": job_currency or default_currency,
                    "contract": row.get("employment_type"),  # the schema.org type (FULL_TIME …)
                    "experience": row.get("experience"),
                    "education": row.get("education"),
                    "published_at": _when(row.get("posted_at")),
                    "expires_at": expires_at,
                    "is_remote": self._is_remote(row.get("subcategory")),
                    "is_active": expires_at is None or expires_at >= now,
                    "category": str(row["category"]).strip() or None if row.get("category") else None,
                    "category_id": int(row["category_id"]) if row.get("category_id") else None,
                    "destination": str(row["destination"]).strip() or None if row.get("destination") else None,
                    "destination_job_id": int(row["destination_job_id"]) if row.get("destination_job_id") else None,
                    "predicted_salary_min": _float(row.get("predicted_salary_min")),
                    "predicted_salary_max": _float(row.get("predicted_salary_max")),
                    "predicted_salary_period": str(row["predicted_salary_period"]).strip() or None
                    if row.get("predicted_salary_period")
                    else None,
                    "predicted_revenue": _float(row.get("predicted_revenue")),
                    "predicted_rps": _float(row.get("predicted_rps")),
                    "priority_tier": str(row["priority_tier"]).strip() or None if row.get("priority_tier") else None,
                    "keyword_id": int(row["keyword_id"]) if row.get("keyword_id") else None,
                    "keyword_title": str(row["keyword_title"]).strip() or None if row.get("keyword_title") else None,
                    "keyword_distance": _float(row.get("keyword_distance")),
                }
            )
        return payload

    def _upsert_jobs(self, target_engine, payload: list[dict[str, object | None]]) -> None:
        if not payload:
            return
        query = text(
            """
            WITH cleanup AS (
                DELETE FROM jobs
                WHERE source_db = :source_db
                  AND source_job_id = :source_job_id
                  AND (site_id <> :site_id OR external_id <> :external_id)
            )
            INSERT INTO jobs (
                source_db, source_job_id, site_id, external_id,
                title, description, company_id, company_name, site_title, url,
                city_id, city_title, region_id, region_title,
                country_code, language_code,
                salary_min, salary_max, salary_period, salary_currency,
                contract, experience, education,
                published_at, expires_at, is_remote, is_active,
                category, category_id, destination, destination_job_id,
                predicted_salary_min, predicted_salary_max, predicted_salary_period,
                predicted_revenue, predicted_rps, priority_tier,
                keyword_id, keyword_title, keyword_distance
            ) VALUES (
                :source_db, :source_job_id, :site_id, :external_id,
                :title, :description, :company_id, :company_name, :site_title, :url,
                :city_id, :city_title, :region_id, :region_title,
                :country_code, :language_code,
                :salary_min, :salary_max, :salary_period, :salary_currency,
                :contract, :experience, :education,
                :published_at, :expires_at, :is_remote, :is_active,
                :category, :category_id, :destination, :destination_job_id,
                :predicted_salary_min, :predicted_salary_max, :predicted_salary_period,
                :predicted_revenue, :predicted_rps, :priority_tier,
                :keyword_id, :keyword_title, :keyword_distance
            )
            ON CONFLICT ON CONSTRAINT uq_jobs_source_external
            DO UPDATE SET
                source_job_id = EXCLUDED.source_job_id,
                site_id = EXCLUDED.site_id,
                external_id = EXCLUDED.external_id,
                title = EXCLUDED.title,
                description = EXCLUDED.description,
                company_id = EXCLUDED.company_id,
                company_name = EXCLUDED.company_name,
                site_title = EXCLUDED.site_title,
                url = EXCLUDED.url,
                city_id = EXCLUDED.city_id,
                city_title = EXCLUDED.city_title,
                region_id = EXCLUDED.region_id,
                region_title = EXCLUDED.region_title,
                country_code = EXCLUDED.country_code,
                language_code = EXCLUDED.language_code,
                salary_min = EXCLUDED.salary_min,
                salary_max = EXCLUDED.salary_max,
                salary_period = EXCLUDED.salary_period,
                salary_currency = EXCLUDED.salary_currency,
                contract = EXCLUDED.contract,
                experience = EXCLUDED.experience,
                education = EXCLUDED.education,
                published_at = EXCLUDED.published_at,
                expires_at = EXCLUDED.expires_at,
                is_remote = EXCLUDED.is_remote,
                is_active = EXCLUDED.is_active,
                category = COALESCE(EXCLUDED.category, jobs.category),
                category_id = COALESCE(EXCLUDED.category_id, jobs.category_id),
                destination = COALESCE(EXCLUDED.destination, jobs.destination),
                destination_job_id = COALESCE(EXCLUDED.destination_job_id, jobs.destination_job_id),
                predicted_salary_min = COALESCE(EXCLUDED.predicted_salary_min, jobs.predicted_salary_min),
                predicted_salary_max = COALESCE(EXCLUDED.predicted_salary_max, jobs.predicted_salary_max),
                predicted_salary_period = COALESCE(EXCLUDED.predicted_salary_period, jobs.predicted_salary_period),
                predicted_revenue = COALESCE(EXCLUDED.predicted_revenue, jobs.predicted_revenue),
                predicted_rps = COALESCE(EXCLUDED.predicted_rps, jobs.predicted_rps),
                priority_tier = COALESCE(EXCLUDED.priority_tier, jobs.priority_tier),
                keyword_id = COALESCE(EXCLUDED.keyword_id, jobs.keyword_id),
                keyword_title = COALESCE(EXCLUDED.keyword_title, jobs.keyword_title),
                keyword_distance = COALESCE(EXCLUDED.keyword_distance, jobs.keyword_distance),
                embedding = COALESCE(jobs.embedding, EXCLUDED.embedding),
                skills = COALESCE(jobs.skills, EXCLUDED.skills)
            """
        )
        with target_engine.begin() as conn:
            conn.execute(query, payload)

    @staticmethod
    def _normalize_country_code(value: object | None) -> str | None:
        if value is None:
            return None
        text_value = str(value).strip().upper()
        if len(text_value) != 2:
            return None
        return text_value

    @staticmethod
    def _is_remote(subcategory: object | None) -> bool:
        if subcategory is None:
            return False
        return "remote" in str(subcategory).lower()

    @staticmethod
    def country_code_in_city_enabled(config: object | None) -> bool:
        if not isinstance(config, dict):
            return False
        value = config.get("country_code_in_city", 0)
        return value in (1, True, "1", "true", "True")

    @staticmethod
    def currency_in_job_enabled(config: object | None) -> bool:
        if not isinstance(config, dict):
            return False
        value = config.get("currency_in_job", 0)
        return value in (1, True, "1", "true", "True")

    @staticmethod
    def _normalize_currency(value: object | None) -> str | None:
        if value is None:
            return None
        text_value = str(value).strip().upper()
        if len(text_value) != 3:
            return None
        return text_value

    @staticmethod
    def _redact_url(url: str) -> str:
        if "@" not in url:
            return url
        left, right = url.split("@", 1)
        if "://" not in left:
            return f"***@{right}"
        scheme, _ = left.split("://", 1)
        return f"{scheme}://***@{right}"


def _when(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _num(value: Any) -> Decimal | None:
    return None if value is None or value == "" else Decimal(str(value))


def _float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)

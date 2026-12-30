"""Shared by label_sample.py, label_ads.py and label_import.py (DEV_PLAN.md D6)."""

import hashlib
import re
import sys
import time
import unicodedata
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RULES_FILE = ROOT / "labelling" / "category-rules.md"
RULES = RULES_FILE.read_text(encoding="utf-8")
RULES_VERSION = int(re.search(r"^Rules version: (\d+)$", RULES, re.M)[1])
LANGUAGES = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "gr": "Greek"}
TEXT_LENGTH = 6000  # stored per ad; the labellers read less

_EMAIL_RE = re.compile(r"\S+@\S+")
# 9 or more digits with the usual separators. A pay range such as "60.000 - 80.000" has more than one space around its dash.
_PHONE_RE = re.compile(r"(?<![\w.,])(?:\+|\(|00)?\d(?:[ ./()\-]{0,2}\d){8,14}(?!\w)")


def connect(write: bool = False) -> psycopg.Connection:
    from app.core.config import settings

    url = re.sub(r"\+\w+(?=://)", "", settings.database_url)
    return psycopg.connect(url, options="" if write else "-c default_transaction_read_only=on")


def scrub(text: str) -> str:
    return _PHONE_RE.sub("[phone]", _EMAIL_RE.sub("[email]", text))


def plain_text(description: str | None) -> str:
    """The text the categoriser gets in /v1/process, without email addresses and phone numbers."""
    from bs4 import BeautifulSoup

    from app.services.cleaner import clean_job_description

    html = clean_job_description(description or "").html
    text = re.sub(r"\s+", " ", BeautifulSoup(html, "lxml").get_text(separator=" ")).strip()
    return scrub(text)[:TEXT_LENGTH]


def fold(text: str) -> str:
    """Lower case, no accents, single spaces."""
    text = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def dedupe_key(title: str, company: str) -> bytes:
    return hashlib.md5(f"{fold(title)}\n{fold(company)}".encode()).digest()


# The category the source itself gave an ad `j`. English and French labels are translated by category_map. For the other
# languages the Parser translates them and Jobl's copy of the map lacks most, so its answers stored with the ads are
# used (99% of the German, Spanish and Greek ads agree per label). Computrabajo sends a category without a label.
KNOWN_LABELS = """
    known AS MATERIALIZED (
      SELECT language_code, category, mode() WITHIN GROUP (ORDER BY category_id) AS category_id
        FROM jobs WHERE language_code IN ('de', 'es', 'gr') AND category IS NOT NULL AND category_id IS NOT NULL GROUP BY 1, 2
    )"""
SOURCE_CATEGORY = """
    CASE WHEN j.category IS NOT NULL THEN coalesce(m.category_id, k.category_id)
         WHEN j.site_title LIKE '%%.computrabajo.com' THEN j.category_id END"""
SOURCE_JOINS = """
    LEFT JOIN category_map m ON m.original_category = j.category
    LEFT JOIN known k ON k.language_code = j.language_code AND k.category = j.category"""


class Progress:
    """`done/total · elapsed · ETA`, at most every `every` seconds."""

    def __init__(self, label: str, total: int, every: float = 5) -> None:
        self.label, self.total, self.every = label, total, every
        self.start = self.last = time.monotonic()

    def show(self, done: int, extra: str = "", force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.every and done < self.total:
            return
        self.last = now
        passed = now - self.start
        eta = f" · ETA {_clock(passed / done * (self.total - done))}" if done else ""
        print(f"{self.label} {done:,}/{self.total:,} · {_clock(passed)}{eta}{f' · {extra}' if extra else ''}", flush=True)


def _clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


# The label that counts: a test ad needs Opus and Sonnet to agree, a training ad takes Haiku's.
UPDATE_CATEGORY = """
    UPDATE category_labels SET category_id = CASE
        WHEN split = 'train' THEN (labels->'haiku'->>'category')::smallint
        WHEN labels->'opus'->>'category' = labels->'sonnet'->>'category' THEN (labels->'opus'->>'category')::smallint
      END
    WHERE id = ANY(%s)
"""


def save_labels(conn: psycopg.Connection, by: str, rows: list[tuple[int, int, int | None]], rules: int = RULES_VERSION) -> None:
    """rows: (category_labels.id, category, second choice or None)."""
    from psycopg.types.json import Jsonb

    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "UPDATE category_labels SET labels = labels || %s WHERE id = %s",
            [(Jsonb({by: {"category": c, "second": s, "rules": rules}}), i) for i, c, s in rows],
        )
        cur.execute(UPDATE_CATEGORY, ([r[0] for r in rows],))

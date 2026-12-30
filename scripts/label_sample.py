"""Choose the ads for the categorisers' training and test sets (DEV_PLAN.md D7) and store them in category_labels.

    nice .venv/bin/python scripts/label_sample.py test  [--lang fr] [--dry-run]
    nice .venv/bin/python scripts/label_sample.py train [--lang de] [--dry-run]

Run `test` for every language first: a training ad never shares its title and employer with a test ad.
Always picks the same ads, and can be stopped and started again: it only adds what is missing.
Only reads jobs. --dry-run chooses the ads and prints the numbers without storing anything.
"""

import argparse
import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass
from multiprocessing import Pool

import psycopg

from labelling_common import KNOWN_LABELS, LANGUAGES, SOURCE_CATEGORY, SOURCE_JOINS, Progress, connect, dedupe_key, fold, plain_text

MIN_TEXT = 200
CHUNK = 500
OTHER = 22

EN = ("GB", "US", "CA", "AU", "SG", "IN")
ES = ("PE", "CO", "CL", "GT", "AR", "MX", "ES")
ES_SMALL = ("EC", "VE", "CR", "PA", "UY")

# (country or None for all others, ads); about half are random, the rest fill rare categories
TRAIN = {
    "en": [(c, 5000) for c in EN] + [(None, 5000)],
    "de": [("AT", 1000), ("CH", 1000), ("DE", 7800)],  # on top of the 16,200 German ads SalaryIndex uses (without Indeed and repeats)
    "fr": [("CA", 12500), ("FR", 12500)],
    "es": [(c, 3000) for c in ES] + [(c, 800) for c in ES_SMALL],
    "gr": [("GR", 25000)],
}
# New random test ads, next to the earlier ones from label_import.py (without its Indeed ads, German has only 211)
TEST = {
    "de": [("DE", 100)],
    "fr": [("CA", 300), ("FR", 300)],
    "es": [(c, 70) for c in ES] + [(c, 22) for c in ES_SMALL],
    "gr": [("GR", 300)],
}
TEST_LINKEDIN = 200  # at least, in every language: the comparison with the LinkedIn map
TEST_SOURCES = {  # at least 200 each: the comparison with the sources' own categories (DEV_PLAN.md 1.10)
    "ats": ("en", "fr"),
    "cv-library.co.uk": ("en",),
    "%.computrabajo.com": ("es",),
    "mycareersfuture.gov.sg": ("en",),
    "workable.com": ("en", "fr"),
    "smartrecruiters.com": ("en", "fr", "de"),
}
TEST_SOURCE_ADS = 200


@dataclass
class Ad:
    id: int
    title: str
    company: str
    lang: str
    country: str | None
    site: str
    label: str | None
    source_cat: int | None
    hint: int | None
    key: bytes
    picked: str = ""
    text: str = ""


CANDIDATES = f"""
    WITH {KNOWN_LABELS}, c AS (
      SELECT j.id, j.title, j.company_name, j.language_code, j.country_code, j.site_title, j.category,
             {SOURCE_CATEGORY} AS source_cat,
             j.category_id, md5(j.id::text || 'labels') AS h
        FROM jobs j {SOURCE_JOINS}
       WHERE j.language_code = ANY(%(langs)s) AND coalesce(j.site_title, '') NOT LIKE '%%indeed%%' {{where}}
    ), h AS (
      SELECT *, coalesce(nullif(source_cat, 22), nullif(category_id, 22)) AS hint FROM c
    ), n AS (
      SELECT *, row_number() OVER (ORDER BY h) AS rn, row_number() OVER (PARTITION BY hint ORDER BY h) AS rc FROM h
    )
    SELECT id, title, coalesce(company_name, ''), language_code, country_code, coalesce(site_title, ''), category, source_cat, hint
      FROM n WHERE rn <= %(random)s OR (hint IS NOT NULL AND rc <= %(rare)s) ORDER BY h
"""


class Sampler:
    def __init__(self, conn: psycopg.Connection, split: str, dry_run: bool) -> None:
        self.conn, self.split, self.dry_run = conn, split, dry_run
        self.pool = Pool(10)
        self.titles: dict[str, dict[str, int]] = {}
        self.seen: set[bytes] = set()
        # (split, lang, country, site, picked) of everything stored or, in a dry run, chosen
        self.have: Counter[tuple[str, str, str | None, str, str]] = Counter()
        if conn.execute("SELECT to_regclass('category_labels')").fetchone()[0]:
            for key, *rest in conn.execute("SELECT dedupe_key, split, language_code, country_code, site, picked FROM category_labels"):
                self.seen.add(key)
                self.have[tuple(rest)] += 1
        elif not dry_run:
            raise SystemExit("The table category_labels is missing: run `alembic upgrade head` first (R4).")

    def count(self, lang: str | None = None, countries=None, not_countries=(), site=None, picked=None) -> int:
        return sum(
            n for (split, la, cc, st, pi), n in self.have.items()
            if split == self.split and lang in (None, la) and (countries is None or cc in countries)
            and cc not in not_countries and (site is None or _like(st, site)) and picked in (None, pi)
        )

    def candidates(self, langs, random: int, rare: int, where: str = "", **params) -> list[Ad]:
        rows = self.conn.execute(CANDIDATES.format(where=where), {"langs": list(langs), "random": random, "rare": rare, **params})
        ads = [Ad(*r, key=dedupe_key(r[1], r[2])) for r in rows]
        for ad in ads:
            if ad.hint is None:
                ad.hint = self.title_hint(ad)
        return ads

    def title_hint(self, ad: Ad) -> int | None:
        """The category of the longest known job title found in the ad's title: Greek sources send no category names."""
        if ad.lang not in self.titles:
            rows = self.conn.execute("SELECT title, category_id FROM keywords WHERE language_code = %s ORDER BY id", (ad.lang,))
            self.titles[ad.lang] = {fold(t): c for t, c in rows}
        known = self.titles[ad.lang]
        if not known:
            return None
        words = "".join(c if c.isalnum() else " " for c in fold(ad.title)).split()
        for size in range(min(5, len(words)), 0, -1):
            for i in range(len(words) - size + 1):
                cat = known.get(" ".join(words[i:i + size]))
                if cat and cat != OTHER:
                    return cat
        return None

    def fresh(self, ads: list[Ad]) -> list[Ad]:
        """Without ads whose title and employer are already used, one ad each."""
        out, keys = [], set()
        for ad in ads:
            if ad.key not in self.seen and ad.key not in keys:
                keys.add(ad.key)
                out.append(ad)
        return out

    def store(self, name: str, ads: list[Ad], quotas: dict[str, int]) -> None:
        """Fetches the texts and stores ads until each `picked` quota is full; ads with hardly any text are left out."""
        left = Counter({p: q for p, q in quotas.items() if q > 0})
        total, stored = sum(left.values()), 0
        progress = Progress(f"  {name}", total)
        for i in range(0, len(ads), CHUNK):
            batch = [a for a in ads[i:i + CHUNK] if left[a.picked] > 0]
            if not batch:
                continue
            html = dict(self.conn.execute("SELECT id, description FROM jobs WHERE id = ANY(%s)", ([a.id for a in batch],)))
            texts = self.pool.map(plain_text, [html.get(a.id) for a in batch], chunksize=25)
            good = []
            for ad, text in zip(batch, texts):
                if len(text) >= MIN_TEXT and left[ad.picked] > 0:
                    ad.text = text
                    left[ad.picked] -= 1
                    good.append(ad)
            if not self.dry_run:
                insert(self.conn, self.split, good)
            for ad in good:
                self.seen.add(ad.key)
                self.have[(self.split, ad.lang, ad.country, ad.site, ad.picked)] += 1
            stored += len(good)
            progress.show(stored)
        if stored < total:
            progress.show(stored, extra=f"{total - stored:,} short", force=True)

    def random_and_rare(self, lang: str, country: str | None, n: int, main: tuple[str, ...]) -> None:
        where = "AND j.country_code = %(cc)s" if country else "AND j.country_code <> ALL(%(main)s)"
        area = {"countries": (country,)} if country else {"not_countries": main}
        need = {"random": (n + 1) // 2 - self.count(lang, picked="random", **area), "rare": n // 2 - self.count(lang, picked="rare", **area)}
        if max(need.values()) <= 0:
            print(f"  {lang} {country or 'other'}: already there")
            return
        ads = self.fresh(self.candidates([lang], random=5 * n, rare=n // 3, where=where, cc=country, main=list(main)))
        spare = lambda q: q + q // 10 + 20 if q > 0 else 0  # for ads without text
        first = ads[: spare(need["random"])]
        for ad in first:
            ad.picked = "random"
        rare = fill_rare(ads[len(first):], spare(need["rare"]), Counter(a.hint for a in first))
        for ad in rare:
            ad.picked = "rare"
        by_hint = Counter(a.hint for a in rare)
        self.store(f"{lang} {country or 'other'}", first + rare, need)
        print("    rare, by the source's category: " + (" ".join(f"{c or '-'}:{n}" for c, n in sorted(by_hint.items(), key=lambda x: x[0] or 99)) or "none"))

    def simple(self, name: str, langs, n: int, picked: str, where: str, **params) -> None:
        if n <= 0:
            print(f"  {name}: already there")
            return
        ads = self.fresh(self.candidates(langs, random=5 * n + 100, rare=0, where=where, **params))
        for ad in ads:
            ad.picked = picked
        self.store(name, ads, {picked: n})


def _like(value: str, pattern: str) -> bool:
    return value.endswith(pattern[1:]) if pattern.startswith("%") else value == pattern


def fill_rare(ads: list[Ad], n: int, counts: Counter) -> list[Ad]:
    """n ads, always from the category with the fewest so far; ads without a known category only when the rest run out."""
    by_cat: dict[int, list[Ad]] = defaultdict(list)
    unknown = []
    for ad in reversed(ads):
        (by_cat[ad.hint] if ad.hint and ad.hint != OTHER else unknown).append(ad)
    heap = [(counts[c], c) for c in by_cat]
    heapq.heapify(heap)
    out: list[Ad] = []
    while heap and len(out) < n:
        have, cat = heapq.heappop(heap)
        out.append(by_cat[cat].pop())
        if by_cat[cat]:
            heapq.heappush(heap, (have + 1, cat))
    while unknown and len(out) < n:
        out.append(unknown.pop())
    return out


def insert(conn: psycopg.Connection, split: str, ads: list[Ad]) -> None:
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO category_labels (job_id, dedupe_key, language_code, country_code, site, source_label, source_category_id,
                                            title, company, text, split, picked)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            [(a.id, a.key, a.lang, a.country, a.site, a.label, a.source_cat, a.title, a.company, a.text, split, a.picked) for a in ads],
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("split", choices=["test", "train"])
    p.add_argument("--lang", choices=LANGUAGES)
    p.add_argument("--dry-run", action="store_true", help="choose and count only, store nothing")
    args = p.parse_args()
    langs = [args.lang] if args.lang else list(LANGUAGES)

    with connect(write=not args.dry_run) as conn:
        conn.autocommit = True
        s = Sampler(conn, args.split, args.dry_run)
        if args.split == "test":
            for lang in langs:
                for country, n in TEST.get(lang, []):
                    n -= s.count(lang, (country,), picked="random")
                    s.simple(f"{lang} {country}", [lang], n, "random", "AND j.country_code = %(cc)s", cc=country)
                n = TEST_LINKEDIN - s.count(lang, site="%linkedin.com")
                s.simple(f"{lang} LinkedIn", [lang], n, "linkedin", "AND j.site_title LIKE '%%linkedin.com'")
            for site, site_langs in TEST_SOURCES.items():
                if not args.lang:
                    s.simple(site, site_langs, TEST_SOURCE_ADS - s.count(site=site), "source", "AND j.site_title LIKE %(site)s", site=site)
        else:
            if not args.dry_run and not any(split == "test" for split, *_ in s.have):
                raise SystemExit("There are no test ads yet: run `label_sample.py test` first.")
            for lang in langs:
                if lang == "de":
                    wanted = "AND j.id IN (SELECT job_id FROM salary.ads WHERE country = 'DE' AND reason IS NULL)"
                    ads = s.fresh(s.candidates(["de"], random=10**9, rare=0, where=wanted))
                    for ad in ads:
                        ad.picked = "salaryindex"
                    s.store("de SalaryIndex", ads, {"salaryindex": len(ads)})
                cells = TRAIN[lang]
                main_countries = tuple(c for c, _ in cells if c)
                for country, n in cells:
                    s.random_and_rare(lang, country, n, main_countries)
        print(f"\n{'Would store' if args.dry_run else 'Stored'}, {args.split}:")
        for lang in langs:
            by = Counter()
            for (split, la, _cc, _st, picked), n in s.have.items():
                if split == args.split and la == lang:
                    by[picked] += n
            print(f"  {LANGUAGES[lang]:<8} {sum(by.values()):>7,}   {', '.join(f'{k} {v:,}' for k, v in by.most_common())}")


if __name__ == "__main__":
    main()

"""Put the reviewed job-title list into job_titles (DEV_PLAN.md D11).

    load_job_titles.py --check     only check the files
    load_job_titles.py             check, compute the vectors and replace the table's contents in one transaction

Reads labelling/job-titles.csv (rows marked kept or new) and labelling/job-title-wordings.csv (wordings common in real
ads, stored as other names). French: one row with France's wording, and one more for CA where Canada's differs.
keywords and job_keywords are not touched.
"""

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

from labelling_common import connect, fold

FOLDER = Path(__file__).resolve().parent.parent / "labelling"
# language, country, title column, other names column; the feminine column is the title's plus _feminine
VERSIONS = [
    ("en", None, "en", "other_en"),
    ("de", None, "de", "other_de"),
    ("fr", None, "fr_fr", "other_fr"),
    ("fr", "CA", "fr_ca", "other_fr"),
    ("es", None, "es", "other_es"),
    ("gr", None, "gr", "other_gr"),
]
BATCH = 32


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table_rows(titles: list[dict[str, str]], wordings: list[dict[str, str]]) -> tuple[list[dict], list[str]]:
    """The rows for job_titles, and what's wrong with the files."""
    errors: list[str] = []
    status = {t["title_id"]: t["status"] for t in titles}
    if len(status) != len(titles):
        errors.append("a title_id appears twice")
    category = {t["title_id"]: t["category_id"] for t in titles}
    for t in titles:
        if t["status"] not in ("kept", "new", "merged", "dropped"):
            errors.append(f"{t['title_id']}: unknown status {t['status']!r}")
        into = t["merged_into"]
        if t["status"] == "merged" and (status.get(into) not in ("kept", "new") or category.get(into) != t["category_id"]):
            errors.append(f"{t['title_id']} {t['en']}: merged into {into or 'nothing'}, which isn't in the list or is in another category")

    merged = {t["title_id"]: t["merged_into"] for t in titles if t["status"] == "merged"}
    from_ads = defaultdict(list)
    for w in wordings:
        from_ads[merged.get(w["title_id"], w["title_id"]), w["language_code"]].append(w["wording"])

    rows = []
    used: dict[tuple, str] = {}
    for t in titles:
        if t["status"] not in ("kept", "new"):
            continue
        for lang, country, column, others in VERSIONS:
            title = t[column].strip()
            if not title:
                errors.append(f"{t['title_id']} {t['en']}: {column} is empty")
                continue
            if country and title == t["fr_fr"].strip():
                continue
            key = (lang, country, t["category_id"], title)
            if key in used:
                errors.append(f"{t['title_id']} {t['en']}: {column} {title!r} is also the title of {used[key]} in category {t['category_id']}")
            used[key] = t["title_id"]
            feminine = t.get(f"{column}_feminine", "").strip()
            names, seen = [], {fold(title), fold(feminine)}
            for name in [n.strip() for n in t[others].split(";")] + from_ads[t["title_id"], lang]:
                if name and fold(name) not in seen:
                    seen.add(fold(name))
                    names.append(name)
            rows.append({
                "title_id": int(t["title_id"]), "lang": lang, "country": country, "category": int(t["category_id"]), "title": title,
                "masculine": title if feminine else None, "feminine": feminine or None, "names": names,
            })
    return rows, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--biencoder-path", default="models/biencoder-onnx")
    args = parser.parse_args()

    rows, errors = table_rows(read_csv(FOLDER / "job-titles.csv"), read_csv(FOLDER / "job-title-wordings.csv"))
    print(f"{len({r['title_id'] for r in rows}):,} jobs, {len(rows):,} rows, {sum(len(r['names']) for r in rows):,} other names")
    if errors:
        sys.exit("\n".join(errors))
    if args.check:
        return

    from app.services.biencoder import BiEncoder

    encoder = BiEncoder(args.biencoder_path)
    start = time.time()
    for i in range(0, len(rows), BATCH):
        batch = rows[i : i + BATCH]
        for row, vector in zip(batch, encoder.encode_batch([f"[lang={r['lang']}][country=XX][type=job] {r['title']}" for r in batch])):
            row["vector"] = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"
        done, elapsed = i + len(batch), time.time() - start
        print(f"\rvectors {done:,}/{len(rows):,}, {elapsed:.0f}s, about {elapsed / done * (len(rows) - done):.0f}s left  ", end="", flush=True)
    print()

    with connect(write=True) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM job_titles")
        cur.executemany(
            """INSERT INTO job_titles (title_id, language_code, country_code, category_id, title, title_masculine, title_feminine, other_names, embedding)
               VALUES (%(title_id)s, %(lang)s, %(country)s, %(category)s, %(title)s, %(masculine)s, %(feminine)s, %(names)s, %(vector)s::vector)""",
            rows,
        )
    print(f"stored {len(rows):,} rows")


if __name__ == "__main__":
    main()

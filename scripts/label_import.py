"""Test ads and their labels from Opus and Sonnet, made inside Claude Code (DEV_PLAN.md D7 and D8).

    label_import.py ads FILE.csv…                       store earlier test ads (columns id, country, site, title, company, text …)
    label_import.py export --by opus --out DIR          the test ads this model has not labelled, as numbered text files
    label_import.py labels FILE.csv… [--by opus]        store labels: columns id, cat, alt; or id and one column per model
    label_import.py status

`id` is jobs.id everywhere. Labelling files hold only title, employer and text, never the source's category.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from labelling_common import KNOWN_LABELS, LANGUAGES, RULES_VERSION, SOURCE_CATEGORY, SOURCE_JOINS, connect, dedupe_key, plain_text, save_labels, scrub

MODELS = ("opus", "sonnet")
TEXT_SHOWN = 1200


def read_csv(path: str) -> list[dict[str, str]]:
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def import_ads(conn, files: list[str]) -> None:
    from app.services.language import detect_language_code

    rows = [r for f in files for r in read_csv(f)]
    jobs = {
        r[0]: r[1:]
        for r in conn.execute(
            f"""WITH {KNOWN_LABELS}
                SELECT j.id, j.language_code, j.country_code, coalesce(j.site_title, ''), j.category, {SOURCE_CATEGORY}, j.description
                FROM jobs j {SOURCE_JOINS} WHERE j.id = ANY(%s)""",
            ([int(r["id"]) for r in rows],),
        )
    }
    result: Counter[str] = Counter()
    for r in rows:
        job_id = int(r["id"])
        lang, country, site, label, source_cat, html = jobs.get(job_id, (None, None, "", None, None, None))
        text = plain_text(html) if html else scrub(r["text"].strip())  # the ad may have been deleted since
        lang = lang or r.get("lang") or detect_language_code(title=r["title"], description=r["text"], country_code=None, source_db=None).language_code
        if lang not in LANGUAGES or "indeed" in (site or r["site"]):
            result["left out (other language or Indeed)"] += 1
            continue
        done = conn.execute(
            """INSERT INTO category_labels (job_id, dedupe_key, language_code, country_code, site, source_label, source_category_id,
                                            title, company, text, split, picked)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'test', %s) ON CONFLICT DO NOTHING""",
            (job_id, dedupe_key(r["title"], r["company"]), lang, country or r.get("country"), site or r["site"],
             label or r.get("source_category") or r.get("label") or None, source_cat or r.get("source_cat") or None,
             r["title"], r["company"], text, "source" if "source_cat" in r else "earlier"),
        ).rowcount
        result["stored" if done else "already there, or same title and employer"] += 1
    print(", ".join(f"{k}: {v}" for k, v in result.items()))


def import_labels(conn, files: list[str], by: str | None) -> None:
    ids = dict(conn.execute("SELECT job_id, id FROM category_labels WHERE split = 'test'"))
    for path in files:
        rows = read_csv(path)
        columns = {by: ("cat", "alt")} if by else {m: (m, f"{m}_second") for m in MODELS if m in rows[0]}
        if not columns or any(cat not in rows[0] for cat, _ in columns.values()):
            raise SystemExit(f"{path}: needs the columns id, cat, alt with --by, or id and {' / '.join(MODELS)}")
        for model, (cat, alt) in columns.items():
            good, unknown = [], 0
            for r in rows:
                if not r[cat].strip():
                    continue
                c, a = int(r[cat]), int(r.get(alt) or 0) or None
                if not (1 <= c <= 22 and (a is None or 1 <= a <= 22)):
                    raise SystemExit(f"{path}: ad {r['id']} has a category outside 1-22")
                if int(r["id"]) in ids:
                    good.append((ids[int(r["id"])], c, a))
                else:
                    unknown += 1
            save_labels(conn, model, good)
            print(f"{path}: {len(good)} {model} labels stored" + (f", {unknown} for ads that are not in the test" if unknown else ""))


def export(conn, by: str, out: Path, size: int, langs: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        ads = conn.execute(
            """SELECT job_id, title, company, text FROM category_labels
               WHERE split = 'test' AND language_code = %s AND coalesce((labels->%s->>'rules')::int, 0) <> %s ORDER BY md5(job_id::text)""",
            (lang, by, RULES_VERSION),
        ).fetchall()
        for n, i in enumerate(range(0, len(ads), size), 1):
            part = "\n\n".join(f"### {j}\nTitle: {scrub(t)}\nEmployer: {c or '-'}\n{x[:TEXT_SHOWN]}" for j, t, c, x in ads[i:i + size])
            (out / f"{lang}-{n:02d}.txt").write_text(part + "\n", encoding="utf-8")
        print(f"{LANGUAGES[lang]}: {len(ads)} ads without a label from {by}")


def status(conn) -> None:
    print("Language  Country   Ads  Opus Sonnet Haiku  Agreed")
    for lang, country, *n in conn.execute(
        """SELECT language_code, coalesce(country_code, '-'), count(*), count(labels->'opus'), count(labels->'sonnet'), count(labels->'haiku'), count(category_id)
           FROM category_labels WHERE split = 'test' GROUP BY 1, 2 ORDER BY 1, 3 DESC"""
    ):
        print(f"{LANGUAGES[lang]:<9} {country:<6} {n[0]:>6} {n[1]:>5} {n[2]:>6} {n[3]:>5} {n[4]:>7}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ads")
    a.add_argument("files", nargs="+")
    a = sub.add_parser("labels")
    a.add_argument("files", nargs="+")
    a.add_argument("--by", choices=MODELS)
    a = sub.add_parser("export")
    a.add_argument("--by", choices=MODELS, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--size", type=int, default=50, help="ads per file")
    a.add_argument("--lang", choices=LANGUAGES, action="append", dest="langs")
    sub.add_parser("status")
    args = p.parse_args()
    with connect(write=args.cmd in ("ads", "labels")) as conn:
        conn.autocommit = True
        if args.cmd == "ads":
            import_ads(conn, args.files)
        elif args.cmd == "labels":
            import_labels(conn, args.files, args.by)
        elif args.cmd == "export":
            export(conn, args.by, args.out, args.size, args.langs or list(LANGUAGES))
        else:
            status(conn)


if __name__ == "__main__":
    main()

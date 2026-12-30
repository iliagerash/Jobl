"""Score the per-language categorizers on the test ads, where Opus and Sonnet agree (DEV_PLAN.md D10).

    .venv/bin/python scripts/score_categorizer.py [--models models/categorizer] [--today models/categorizer.pkl]

Next to today's model and to the category each source gave the ad. Reads only.
"""

import argparse
import sys
from collections import Counter

import numpy as np

from labelling_common import LANGUAGES, ROOT, connect

sys.path.insert(0, str(ROOT))
from app.services.categorizer import JobCategorizer, LanguageCategorizer  # noqa: E402

BANDS = (0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01)
OTHER = 22


def share(ok: list[bool]) -> str:
    n = len(ok)
    p = sum(ok) / n
    return f"{p:6.1%} ±{196 * (p * (1 - p) / n) ** 0.5:3.1f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", default=str(ROOT / "models" / "categorizer"))
    p.add_argument("--today", default=str(ROOT / "models" / "categorizer.pkl"))
    p.add_argument("--limit", type=float, default=0.0, help="below this confidence an ad goes to Other, or to its source's category")
    p.add_argument("--lang", choices=LANGUAGES, action="append", dest="langs")
    args = p.parse_args()
    today = JobCategorizer(args.today)
    with connect() as conn:
        for lang in args.langs or LANGUAGES:
            ads = conn.execute(
                """SELECT title, text, country_code, site, picked, category_id, source_category_id, (labels->'haiku'->>'category')::int
                   FROM category_labels WHERE split = 'test' AND language_code = %s AND category_id IS NOT NULL ORDER BY id""",
                (lang,),
            ).fetchall()
            new = LanguageCategorizer.load(f"{args.models}/{lang}.pkl").predict_many([(a[0], a[1]) for a in ads])
            old = [today.predict(a[0], a[1])["id"] for a in ads]
            y = [a[5] for a in ads]
            ok, was = [n[0] == c for n, c in zip(new, y)], [o == c for o, c in zip(old, y)]
            print(f"\n== {LANGUAGES[lang]}: {len(ads):,} test ads\nnew model {share(ok)} | today's model {share(was)}")

            groups = {f"country {c or '-'}": [i for i, a in enumerate(ads) if a[2] == c] for c, n in Counter(a[2] for a in ads).most_common(8) if n >= 20}
            groups |= {f"picked {k}": [i for i, a in enumerate(ads) if a[4] == k] for k in sorted({a[4] for a in ads})}
            for name, g in groups.items():
                print(f"  {name:<18} {len(g):>4} ads: new {share([ok[i] for i in g])} | today {share([was[i] for i in g])}")

            src = [i for i, a in enumerate(ads) if a[6]]
            if src:
                print(f"with a source category: {len(src)} ads, source {share([ads[i][6] == y[i] for i in src])} | new {share([ok[i] for i in src])}")
            for site, n in Counter(ads[i][3] for i in src).most_common(8):
                if n >= 30:
                    g = [i for i in src if ads[i][3] == site]
                    print(f"  {site or '-':<28} {n:>4} ads: source {share([ads[i][6] == y[i] for i in g])} | new {share([ok[i] for i in g])}")

            conf = np.array([n[1] for n in new])
            right = np.array(ok)
            print("confidence: " + " | ".join(
                f"{a:.1f}-{min(b, 1):.1f}: {m.sum()} said {conf[m].mean():.0%} right {right[m].mean():.0%}"
                for a, b in zip(BANDS, BANDS[1:]) if (m := (conf >= a) & (conf < b)).any()
            ))  # fmt: skip
            low = conf < args.limit
            other = [(OTHER if lo else n[0]) == c for n, c, lo in zip(new, y, low)]
            fallback = [((a[6] or OTHER) if lo else n[0]) == a[5] for n, a, lo in zip(new, ads, low)]
            print(f"below {args.limit}: {low.sum()} ads. As Other {share(other)} | with the source's category {share(fallback)}")
            wrong = Counter((c, n[0]) for n, c in zip(new, y) if n[0] != c)
            print("most common mistakes: " + ", ".join(f"{a} as {b}: {n}" for (a, b), n in wrong.most_common(8)))


if __name__ == "__main__":
    main()

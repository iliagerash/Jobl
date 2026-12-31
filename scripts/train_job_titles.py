"""Train the matching of ads to the job-title list (DEV_PLAN.md D12).

    train_job_titles.py            test with cross-validation, then train on everything and write models/job_titles.pkl
    train_job_titles.py --test     only test

Reads the list from job_titles (run load_job_titles.py first) and labelling/job-title-wordings.csv. Learns from two sets:
the training ads whose titles Haiku chose (label_titles.py; for 1,686 where Haiku and the matcher differed, Opus's
answer counts, stored as titles_opus) and the 2,000 ads of labelling/job-title-matches.csv, for which Opus and Sonnet
named every right title. The limits and the test use only the 2,000. An ad is compared with the
jobs of its category, or with the whole list when the category isn't sure, and with the titles of all labelled ads.
About 25 minutes, 5 when the ads' vectors are saved from an earlier run.
"""

import argparse
import csv
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from labelling_common import LANGUAGES, Progress, connect

from app.services.job_titles import SURE_CATEGORY, WHOLE_LIST, Example, Job, JobTitleMatcher, LanguageTitles, mean_score, vector_text
from app.services.model_file import save_model

FOLDER = Path(__file__).resolve().parent.parent / "labelling"
TARGET = 0.95
# With few ads the limit would follow single lucky ads, so it isn't set lower than this.
LOWEST_LIMIT = 0.5
FOLDS = 5
HAIKU_ADS = 2500  # per language; all of Haiku's ads vote, these also train the score
JUDGED_WEIGHT = 3


def read_csv(name: str) -> list[dict[str, str]]:
    with open(FOLDER / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_list() -> dict[str, list[Job]]:
    merged = {t["title_id"]: t["merged_into"] for t in read_csv("job-titles.csv") if t["status"] == "merged"}
    ads: Counter = Counter()
    for w in read_csv("job-title-wordings.csv"):
        if w["title_id"]:  # the others aren't job titles
            ads[w["language_code"], int(merged.get(w["title_id"], w["title_id"]))] += int(w["ads"])
    jobs: dict[tuple[str, int], list[dict]] = defaultdict(list)
    with connect() as conn:
        for r in conn.execute(
            """SELECT language_code, title_id, country_code, category_id, title, title_feminine, other_names, embedding::text
                 FROM job_titles ORDER BY language_code, title_id, country_code NULLS FIRST"""
        ):
            jobs[r[0], r[1]].append({
                "country": r[2], "category": r[3], "title": r[4], "main": [r[4], *([r[5]] if r[5] else [])], "others": r[6] or [],
                "vector": np.array(r[7].strip("[]").split(","), dtype=np.float32),
            })
    result: dict[str, list[Job]] = {lang: [] for lang in LANGUAGES}
    for (lang, title_id), rows in jobs.items():
        english = jobs["en", title_id]
        main = [n for r in rows for n in r["main"]]
        english_main = [n for r in english for n in r["main"]]
        result[lang].append(Job(
            title_id=title_id, category_id=rows[0]["category"], title=rows[0]["title"],
            title_by_country={r["country"]: r["title"] for r in rows if r["country"]},
            names=main + [n for r in rows for n in r["others"]],
            english_names=english_main + [n for r in english for n in r["others"]],
            main_names=main + english_main,
            vectors=np.stack([r["vector"] for r in rows]), english_vectors=np.stack([r["vector"] for r in english]),
            ads=ads[lang, title_id],
        ))
    return result


def ad_vectors(ads: list[dict[str, str]], path: str, saved: Path) -> np.ndarray:
    """The vectors of the ads' titles, kept in `saved` for the next run."""
    texts = [vector_text(a["ad_title"], a["language_code"]) for a in ads]
    known = {}
    if saved.exists():
        with np.load(saved) as f:
            known = dict(zip(f["texts"].tolist(), f["vectors"]))
    missing = [t for t in dict.fromkeys(texts) if t not in known]
    if missing:
        from app.services.biencoder import BiEncoder

        encoder, progress = BiEncoder(path), Progress("vectors", len(missing))
        for i in range(0, len(missing), 32):
            known |= zip(missing[i : i + 32], encoder.encode_batch(missing[i : i + 32]))
            progress.show(min(i + 32, len(missing)))
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(saved, texts=np.array(list(known)), vectors=np.array(list(known.values()), dtype=np.float32))
    return np.array([known[t] for t in texts], dtype=np.float32)


def find_limit(score: np.ndarray, right: np.ndarray, target: float = TARGET) -> float:
    """The lowest score from which `target` of the titles are right."""
    order = np.argsort(-score)
    share = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(share >= target)
    good = good[good >= 19]
    return max(LOWEST_LIMIT, float(score[order[good[-1]]])) if len(good) else 1.0


def read_examples() -> dict[str, list[Example]]:
    examples: dict[str, list[Example]] = {lang: [] for lang in LANGUAGES}
    with connect() as conn:
        for lang, title, category, titles in conn.execute(
            """SELECT language_code, title, category_id, coalesce(labels->'titles_opus', labels->'titles') FROM category_labels
                WHERE split = 'train' AND labels ? 'titles' ORDER BY md5(id::text)"""
        ):
            examples[lang].append(Example(title, category, titles))
    return examples


def make_features(job: tuple) -> tuple:
    """Rows for some ads of one language: numbers, right or not, to be used or not, ad, title id."""
    titles, ads = job
    x, y, sure, ad_of, title_ids = [], [], [], [], []
    for i, title, category, vector, skip, right, unsure in ads:
        rows, features = titles.features(title, category, vector, skip)
        ids = titles.title_id[rows]
        x.append(features.astype(np.float32))
        y.append(np.isin(ids, right))
        sure.append(~np.isin(ids, unsure))
        ad_of.append(np.full(len(rows), i))
        title_ids.append(ids)
    return np.vstack(x), *(np.concatenate(c) for c in (y, sure, ad_of, title_ids))


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> list:
    from sklearn.ensemble import HistGradientBoostingClassifier

    trees = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=16, min_samples_leaf=60, l2_regularization=5, early_stopping=False, random_state=0
    )
    return [trees.fit(x, y, sample_weight=weight)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--biencoder-path", default="models/biencoder-onnx")
    parser.add_argument("--vectors", type=Path, default=Path("data/job_title_vectors.npz"), help="kept between runs")
    parser.add_argument("--haiku-ads", type=int, default=HAIKU_ADS, help="per language, for training the score")
    parser.add_argument("--picks", type=Path, help="write the closest title of every judged ad to this file")
    parser.add_argument("--output", default="models/job_titles.pkl")
    args = parser.parse_args()

    judged = read_csv("job-title-matches.csv")
    examples, lists = read_examples(), read_list()
    print(f"{sum(map(len, examples.values())):,} ads labelled by Haiku, {len(judged):,} judged", flush=True)

    # (language, title, category or None, position among the examples, right titles, unsure titles); the judged ads first
    ads = [
        (a["language_code"], a["ad_title"], int(a["category_id"]) if float(a["confidence"]) >= SURE_CATEGORY else None, None,
         *([int(t) for t in a[c].split()] for c in ("right_titles", "unsure_titles")))
        for a in judged
    ]
    for lang in LANGUAGES:
        ads += [(lang, e.title, e.category_id, i, e.title_ids, []) for i, e in enumerate(examples[lang][: args.haiku_ads])]
    vectors = ad_vectors([{"ad_title": a[1], "language_code": a[0]} for a in ads], args.biencoder_path, args.vectors)

    languages = {lang: LanguageTitles(lists[lang], examples[lang]) for lang in LANGUAGES}
    jobs = []
    for lang in LANGUAGES:
        mine = [(i, title, category, vectors[i], *rest) for i, (l, title, category, *rest) in enumerate(ads) if l == lang]
        jobs += [(languages[lang], mine[i : i + 500]) for i in range(0, len(mine), 500)]
    progress, parts = Progress("features, blocks of 500 ads", len(jobs)), []
    with get_context("fork").Pool(5) as pool:
        for part in pool.imap_unordered(make_features, jobs):
            parts.append(part)
            progress.show(len(parts))
    x, y, sure, ad_of, title_ids = (np.concatenate(p) for p in zip(*parts))

    lang = np.array([a["language_code"] for a in judged])
    known = np.array([float(a["confidence"]) >= SURE_CATEGORY for a in judged])
    is_judged = ad_of < len(judged)
    weight = np.where(is_judged, JUDGED_WEIGHT, 1.0)

    # Every judged ad is scored by models that haven't seen it.
    score = np.zeros(len(y))
    fold = np.random.default_rng(0).permutation(len(judged)) % FOLDS
    fold_of = np.where(is_judged, fold[np.minimum(ad_of, len(judged) - 1)], -1)
    start = time.time()
    for f in range(FOLDS):
        train, test = (fold_of != f) & sure, fold_of == f
        score[test] = mean_score(fit(x[train], y[train], weight[train]), x[test])
        print(f"test {f + 1}/{FOLDS}, {time.time() - start:.0f}s", flush=True)
    order = np.lexsort((-score, ad_of))
    first = order[np.r_[True, np.diff(ad_of[order]) > 0]]
    best = first[ad_of[first] < len(judged)]
    top, right = score[best], y[best]

    limits = {k: find_limit(top[known & (lang == k)], right[known & (lang == k)]) for k in LANGUAGES}
    limits[WHOLE_LIST] = find_limit(top[~known], right[~known])
    limit = np.array([limits[k] for k in lang])
    limit = np.where(known, limit, np.maximum(limit, limits[WHOLE_LIST]))
    print("limits", {k: round(v, 3) for k, v in limits.items()})
    for name, part in [*((LANGUAGES[k], lang == k) for k in LANGUAGES), ("no sure category", ~known), ("all", lang != "")]:
        given = part & (top >= limit)
        print(
            f"{name:17}{part.sum():5} ads, closest title right {right[part].mean():.0%};"
            f" given {given.sum() / part.sum():.0%}, of them right {right[given].mean():.1%}"
        )
    if args.picks:
        with open(args.picks, "w", encoding="utf-8") as out:
            for i, b in enumerate(best):
                state = "right" if y[b] else "wrong" if sure[b] else "unsure"
                out.write(f"{judged[i]['ad_id']}\t{title_ids[b]}\t{score[b]:.3f}\t{state}\n")
    if args.test:
        return

    models = fit(x[sure], y[sure], weight[sure])
    save_model(args.output, {"languages": languages, "models": models, "limits": limits})
    matcher = JobTitleMatcher.load(args.output)
    start = time.time()
    for ad, vector in zip(judged[::10], vectors[::10]):
        matcher.match(ad["ad_title"], ad["language_code"], int(ad["category_id"]), float(ad["confidence"]), vector)
    size, ms = Path(args.output).stat().st_size / 1e6, (time.time() - start) / len(judged[::10]) * 1000
    print(f"wrote {args.output}, {size:.0f} MB, {ms:.0f} ms per ad")


if __name__ == "__main__":
    main()

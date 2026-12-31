"""Train the pay prediction, one model per country (DEV_PLAN.md D13).

    train_salary.py --test                       train on ads before the test date, score on newer ones, write nothing
    train_salary.py                              train on everything and write models/salary/<country>.pkl
    train_salary.py --country US --country DE    only these

Reads the cleaned pay in salary.ads (stated in the field or the text; never XING's estimates; built by the SalaryIndex
scripts) and the ads in jobs. Ads are tested only if their title and employer are not in the training data.
"""

import argparse
import time
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from labelling_common import LANGUAGES, ROOT, connect
from scipy import sparse

from app.services.categorizer import LanguageCategorizer
from app.services.model_file import save_model
from app.services.pay_predictor import BLOCKS, CATEGORICAL, PayModel, count_words, dense, facts, make_ad, weigh

COUNTRIES = ["US", "CA", "GB", "AU", "SG", "DE"]
TEST_FROM = pd.Timestamp("2026-11-15")
PER_YEAR = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
WITHIN_20, OFF_BY_HALF = 0.75, 0.05  # DEV_PLAN.md section 3
MARGIN = 0.01  # aimed higher than that
NEWEST = pd.Timedelta(days=45)  # the limit is set on these ads, by a model trained on the older ones
FOLDS = 4
WORKERS = 6
ALPHA = 1.0
START = time.time()


def log(*text: object) -> None:
    print(f"[{time.time() - START:5.0f}s]", *text, flush=True)


SQL = """SELECT a.job_id, a.title, coalesce(a.company, '') company, j.city_title, j.region_title, j.category_id, j.contract,
                coalesce(a.reason, '') = 'remote' remote, trim(a.lang) lang, a.published_on, a.period, a.pay_min::float8 low, a.pay_max::float8 high,
                j.site_title site, left(j.description, 8000) description,
                j.predicted_salary_min::float8 old_low, j.predicted_salary_max::float8 old_high, j.predicted_salary_period old_period
           FROM salary.ads a JOIN jobs j ON j.id = a.job_id
          WHERE a.country = %s AND (a.reason IS NULL OR a.reason = 'remote') AND a.job_id %% %s = %s"""


def read_part(job: tuple[str, int, bool, int | None]) -> tuple[pd.DataFrame, dict[str, sparse.csr_matrix]]:
    """Some of the ads, and their words counted; the texts themselves would take too much memory."""
    country, part, new_categories, every = job
    with connect() as conn, conn.cursor(name="ads") as cur:
        cur.itersize = 2000
        cur.execute(SQL + (f" AND a.job_id %% {every} < 6" if every else ""), (country, WORKERS, part))
        rows, columns = [], None
        for row in cur:
            columns = columns or [c.name for c in cur.description]
            r = dict(zip(columns, row))
            r["ad"] = make_ad(r["title"], r.pop("description"), r["company"], r.pop("city_title"), r.pop("region_title"), r["category_id"], r.pop("contract"), r.pop("remote"))
            rows.append(r)
    df = pd.DataFrame(rows)
    if new_categories:
        for lang in set(df.lang) & set(LANGUAGES):
            path = ROOT / "models" / "categorizer" / f"{lang}.pkl"
            path = path if path.exists() else Path("models/categorizer") / f"{lang}.pkl"
            model, rows_ = LanguageCategorizer.load(str(path)), np.flatnonzero(df.lang == lang)
            for i in range(0, len(rows_), 500):
                block = rows_[i : i + 500]
                for k, (category, sure) in zip(block, model.predict_many([(df.title[k] or "", df.ad[k].text) for k in block])):
                    df.at[k, "ad"] = df.ad[k]._replace(category_id=category if sure >= 0.5 else 0)
    counts = stack([count_words(list(df.ad[i : i + 2000])) for i in range(0, len(df), 2000)])
    df["length"] = [len(a.text) for a in df.ad]
    df["ad"] = [a._replace(text="") for a in df.ad]
    return df, counts


def stack(parts: list[dict[str, sparse.csr_matrix]]) -> dict[str, sparse.csr_matrix]:
    return {name: sparse.vstack([p.pop(name) for p in parts], format="csr") for name in BLOCKS}


def read_ads(country: str, new_categories: bool, every: int | None) -> tuple[pd.DataFrame, dict[str, sparse.csr_matrix]]:
    with get_context("fork").Pool(WORKERS) as pool:
        parts = pool.map(read_part, [(country, i, new_categories, every) for i in range(WORKERS)])
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    counts = stack([p[1] for p in parts])
    df["y"] = np.log((df.low + df.high) / 2 * df.period.map(PER_YEAR))
    df["published_on"] = pd.to_datetime(df.published_on)
    df["key"] = df.title.fillna("").str.lower() + "|" + df.company.str.lower()
    city = [a.city for a in df.ad]
    df = df.assign(city=city).sort_values(["published_on", "job_id"]).drop_duplicates(["key", "city", "y"])
    counts = {name: counts.pop(name)[df.index.to_numpy()] for name in BLOCKS}
    return df.reset_index(drop=True), counts


def idf(counts: dict[str, sparse.csr_matrix]) -> dict[str, np.ndarray]:
    """Weight by word; words of fewer than 3 ads get none."""
    result = {}
    for name, x in counts.items():
        seen = np.bincount(x.indices, minlength=x.shape[1])
        result[name] = np.where(seen >= 3, np.log((1 + x.shape[0]) / (1 + seen)) + 1, 0).astype(np.float32)
    return result


SHARED: dict[str, np.ndarray | sparse.csr_matrix] = {}  # read by the forked workers, so the big matrix exists only once


def linear(fold: int) -> tuple[float, np.ndarray]:
    """Ridge regression by conjugate gradients on all ads outside the fold (-1: all). Weight 0 instead of a copy without them."""
    x, y = SHARED["x"], SHARED["y"]
    weight = np.where(SHARED["fold"] == fold, 0, SHARED["weight"]).astype(np.float32)
    mean = float(np.average(y, weights=weight))
    coef = np.zeros(x.shape[1], dtype=np.float32)
    rest = x.T @ (weight * (y - mean).astype(np.float32))
    direction, size = rest.copy(), float(rest @ rest)
    first = size
    for _ in range(120):
        step = x.T @ (weight * (x @ direction)) + ALPHA * direction
        a = size / float(direction @ step)
        coef += a * direction
        rest -= a * step
        size, before = float(rest @ rest), size
        if size < first * 1e-6:
            break
        direction = rest + size / before * direction
    return mean, coef


def boost(x: np.ndarray, y: np.ndarray, weight: np.ndarray, objective: str, rounds: int) -> lgb.Booster:
    columns = x.shape[1]
    extra = columns - boost.base if boost.base else 0  # the error model has the correction as its last column
    params = {
        "objective": objective, "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 60, "feature_fraction": 0.7, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambda_l2": 5, "cat_smooth": 50, "num_threads": 8, "verbosity": -1, "seed": 0,
    }
    data = lgb.Dataset(x, y, weight=weight, categorical_feature=[columns - extra + c for c in CATEGORICAL])
    return lgb.train(params, data, rounds)


boost.base = 0


def make_lists(ads: pd.Series) -> dict[str, dict[str, int]]:
    """Regions and contracts with at least 20 ads."""
    return {
        name: {v: i for i, v in enumerate(sorted(pd.Series([getattr(a, name) for a in ads]).value_counts().loc[lambda c: c >= 20].index))}
        for name in ("region", "contract")
    }


def split(df: pd.DataFrame, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Ads before the day, and one ad for each title and employer that is new since then."""
    old = np.flatnonzero(df.published_on < day)
    new = np.flatnonzero((df.published_on >= day) & ~df.key.isin(set(df.key.iloc[old])) & ~df.key.duplicated(keep="last"))
    return old, new


def take(counts: dict[str, sparse.csr_matrix], rows: np.ndarray) -> dict[str, sparse.csr_matrix]:
    return {name: m[rows] for name, m in counts.items()}


def estimate(artifact: dict, df: pd.DataFrame, counts: dict[str, sparse.csr_matrix]) -> tuple[np.ndarray, np.ndarray]:
    """Expected error, and the real one. Empties counts."""
    pay, error = PayModel(artifact).estimate_counted(counts, facts(list(df.ad), list(df.length), artifact["lists"]), threads=8)
    return error, np.abs(pay / np.exp(df.y.to_numpy()) - 1)


def train(df: pd.DataFrame, counts: dict[str, sparse.csr_matrix]) -> dict:
    """The artifact for PayModel. Empties counts."""
    old, new = split(df, df.published_on.max() - NEWEST)
    log(f"  limit: from {len(new):,} new ads")
    new_counts = take(counts, new)
    error, off = estimate(fit(df.iloc[old], take(counts, old)), df.iloc[new], new_counts)
    order = np.argsort(error)
    n = np.arange(1, len(order) + 1)
    good = np.flatnonzero((np.cumsum(off[order] <= 0.2) / n >= WITHIN_20 + MARGIN) & (np.cumsum(off[order] > 0.5) / n <= OFF_BY_HALF))
    shown = good[-1] + 1 if len(good) else 0
    # When every ad is sure enough, only those less sure than any seen here are left out
    limit = float(error[order[shown - 1]]) if shown else 0.0
    # Width of the range by expected error: holds the real middle in 2 of 3 cases
    bands = np.array_split(order[: max(100, shown)], 10)
    width = np.maximum.accumulate([min(0.4, max(0.05, float(np.quantile(off[b], 2 / 3)))) for b in bands])
    return fit(df, counts) | {"limit": limit, "width": ([float(error[b].mean()) for b in bands], width.tolist())}


def fit(df: pd.DataFrame, counts: dict[str, sparse.csr_matrix]) -> dict:
    """The three models. Each step learns from ads that the step before hasn't seen. Empties counts."""
    key, y = df.key.reset_index(drop=True), df.y.to_numpy()
    weight = 1 / np.sqrt(key.map(key.value_counts()).to_numpy())
    fold = pd.util.hash_pandas_object(key, index=False).to_numpy() % FOLDS
    lists, weights = make_lists(df.ad), idf(counts)
    fact = facts(list(df.ad), list(df.length), lists)
    x, known = weigh(counts, weights)
    SHARED.update(x=x, y=y, weight=weight, fold=fold.astype(int))
    with get_context("fork").Pool(FOLDS + 1) as pool:
        *by_fold, (mean, coef) = pool.map(linear, [*range(FOLDS), -1], chunksize=1)
    features = None
    for f, (fold_mean, fold_coef) in enumerate(by_fold):
        outside = np.flatnonzero(fold == f)
        part = dense(x[outside], fold_coef, known[outside], fact[outside])
        part[:, 0] += fold_mean - mean
        if features is None:
            features = np.zeros((len(y), part.shape[1]), dtype=np.float32)
            boost.base = part.shape[1]
        features[outside] = part
    SHARED.clear()
    log("  linear model trained")

    rest = y - mean - features[:, 0]
    correction = np.zeros(len(y))
    for f in range(FOLDS):
        correction[fold == f] = boost(features[fold != f], rest[fold != f], weight[fold != f], "huber", 300).predict(features[fold == f])
    correct = boost(features, rest, weight, "huber", 300)
    off = np.abs(np.exp(correction - rest) - 1)
    features2 = np.column_stack([features, correction])
    error_model = boost(features2, np.minimum(off, 1), weight, "l2", 200)
    log("  correction and error models trained")
    return {
        "idf": weights, "coef": coef, "mean": mean, "lists": lists, "correct": correct.model_to_string(), "error": error_model.model_to_string(),
    }


def score(off: np.ndarray) -> str:
    return f"{len(off):7,} ads, within 20%: {np.mean(off <= 0.2):4.0%}, off by more than half: {np.mean(off > 0.5):5.1%}, typical error {np.median(off):4.0%}"


def test(country: str, df: pd.DataFrame, counts: dict, args: argparse.Namespace) -> None:
    old, new = split(df, TEST_FROM)
    log(f"{country}: {len(old):,} ads to train, {len(new):,} to test")
    new_counts = take(counts, new)
    artifact = train(df.iloc[old], {k: counts.pop(k)[old] for k in list(counts)})
    t = df.iloc[new]
    x, _ = weigh(take(new_counts, np.arange(len(new))), artifact["idf"])
    line = artifact["mean"] + x @ artifact["coef"]
    ads = list(t.ad)
    pay, error = PayModel(artifact).estimate_counted(new_counts, facts(ads, list(t.length), artifact["lists"]), threads=8)
    real = np.exp(t.y.to_numpy())
    off = np.abs(pay / real - 1)
    print(f"  linear only      {score(np.abs(np.exp(line) / real - 1))}")
    print(f"  all              {score(off)}")
    before = (t.old_low > 0).to_numpy()
    if before.sum() > 100:
        old_pay = (t.old_low + t.old_high) / 2 * np.where(t.old_period == "monthly", 12, 1)
        print(f"  today, its ads   {score((np.abs(old_pay / real - 1))[before])}\n  new, same ads    {score(off[before])}")
    shown = error <= artifact["limit"]
    print(f"  shown {shown.mean():4.0%}       {score(off[shown])}")
    width = np.interp(error, *artifact["width"])
    print(f"  the real middle is in the range shown for {np.mean(off[shown] <= width[shown]):.0%}, typical range ±{np.median(width[shown]):.0%}")
    for site, n in t.site.value_counts().head(5).items():
        s = (t.site == site).to_numpy()
        if n >= 100:
            print(f"    {site:24} shown {np.mean(shown[s]):4.0%} {score(off[s & shown])}")
    if args.misses:
        out = t.assign(pay=pay.round(), real=real.round(), off=off, error=error, category=[a.category_id for a in ads])[shown]
        out = out.sort_values("off", ascending=False).head(50)
        out[["job_id", "title", "company", "city", "site", "category", "low", "high", "period", "real", "pay", "off", "error"]].to_csv(args.misses / f"{country}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--country", choices=COUNTRIES, action="append")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--stored-categories", action="store_true", help="use the category saved with the ad, not the new categorisers")
    parser.add_argument("--sample", type=int, help="about this percentage of the ads, for a quick try")
    parser.add_argument("--misses", type=Path, help="with --test: folder for the 50 worst shown estimates per country")
    parser.add_argument("--output", type=Path, default=Path("models/salary"))
    args = parser.parse_args()
    countries = args.country or COUNTRIES
    for n, country in enumerate(countries, 1):
        log(f"country {n}/{len(countries)}: {country}")
        df, counts = read_ads(country, not args.stored_categories, 600 // args.sample if args.sample else None)
        log(f"  {len(df):,} ads read")
        if args.test:
            test(country, df, counts, args)
            continue
        artifact = train(df, counts)
        artifact["trained_until"] = str(df.published_on.max().date())
        save_model(args.output / f"{country}.pkl", artifact)
        log(f"  wrote {args.output / country}.pkl, {(args.output / f'{country}.pkl').stat().st_size / 1e6:.0f} MB, limit {artifact['limit']:.2f}")
    log("done")


if __name__ == "__main__":
    main()

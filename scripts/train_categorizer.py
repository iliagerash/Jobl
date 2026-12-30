"""Train one language's categorizer on the ads labelled by Haiku (DEV_PLAN.md D10).

    nice .venv/bin/python scripts/train_categorizer.py --lang de        writes models/categorizer/de.pkl

A linear model on words and parts of words (3-5 letters), which suits German compounds and Spanish and Greek endings.
2,500 random ads are held back: they give the score printed at the end and turn the model's scores into a confidence.
Test ads are never read here; scripts/score_categorizer.py uses them.
"""

import argparse
import os
import pickle
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.svm import LinearSVC

from labelling_common import LANGUAGES, ROOT, RULES_VERSION, connect

sys.path.insert(0, str(ROOT))
from app.services.categorizer import LanguageCategorizer, ad_parts, top_share  # noqa: E402

HELD_BACK = 2500
C = 0.15
BANDS = (0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01)


def vectorizers() -> list[tuple[str, TfidfVectorizer, float]]:
    k = {"sublinear_tf": True, "dtype": np.float32}
    # Vocabularies four times this size were no better (DEV_PLAN.md D10).
    return [
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25_000, **k), 1.5),
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=37_500, **k), 1.0),
        ("title", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=37_500, **k), 1.5),
        ("parts", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=50_000, **k), 1.0),
    ]


def fit_confidence(scores: np.ndarray, right: np.ndarray, y: np.ndarray) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
    """Softmax temperature, then a rising curve from the best class's share to how often it is right."""
    def loss(t: float) -> float:
        s = scores * t
        return float(np.mean(np.log(np.exp(s - s.max(1, keepdims=True)).sum(1)) + s.max(1) - s[np.arange(len(y)), y]))

    temperature = float(min(np.arange(0.5, 10, 0.1), key=loss))
    share = top_share(scores, temperature)
    # Groups of 100 ads keep the curve from following single ads.
    order = np.array_split(np.argsort(share), max(2, len(share) // 100))
    x, r = np.array([share[g].mean() for g in order]), np.array([right[g].mean() for g in order])
    return temperature, (x, IsotonicRegression(y_min=0, y_max=1).fit(x, r).predict(x))


def bands(confidence: np.ndarray, right: np.ndarray) -> str:
    out = []
    for a, b in zip(BANDS, BANDS[1:]):
        m = (confidence >= a) & (confidence < b)
        if m.any():
            out.append(f"    {a:.1f}-{min(b, 1):.1f}: {m.sum():>5} ads, said {confidence[m].mean():.0%}, right {right[m].mean():.0%}")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", choices=LANGUAGES, required=True)
    p.add_argument("--out", default=None, help="default: models/categorizer/<lang>.pkl")
    args = p.parse_args()
    started = time.time()

    def step(text: str) -> None:
        print(f"{args.lang} [{time.time() - started:4.0f}s] {text}", flush=True)

    with connect() as conn:
        rows = conn.execute(
            """SELECT title, text, picked, category_id FROM category_labels
               WHERE split = 'train' AND language_code = %s AND category_id IS NOT NULL ORDER BY md5(id::text)""",
            (args.lang,),
        ).fetchall()
    random = [i for i, r in enumerate(rows) if r[2] == "random"][:HELD_BACK]
    held = set(random)
    train, back = [r for i, r in enumerate(rows) if i not in held], [rows[i] for i in random]
    step(f"1/5 {len(train):,} ads to train on, {len(back):,} held back")

    parts, y = [ad_parts(r[0], r[1]) for r in train], np.array([r[3] for r in train])
    features, columns = [], []
    for n, (name, v, weight) in enumerate(vectorizers(), 1):
        columns.append(v.fit_transform([a[name] for a in parts]) * weight)
        features.append((name, v, weight))
        step(f"2/5 vocabulary {n} of 4: {columns[-1].shape[1]:,}")
    x = sp.hstack(columns).tocsr()
    step(f"3/5 training on {x.shape[1]:,} features")
    model = LinearSVC(C=C).fit(x, y)

    artifact = {
        "language": args.lang, "rules_version": RULES_VERSION, "sklearn": sklearn.__version__, "trained_on": len(train),
        "features": features, "coef": model.coef_.T.astype(np.float32), "intercept": model.intercept_.astype(np.float32),
        "classes": model.classes_, "temperature": 1.0, "calibration": (np.array([0, 1]), np.array([0, 1])),
    }  # fmt: skip
    categorizer = LanguageCategorizer(artifact)
    step("4/5 confidence")
    index = {c: i for i, c in enumerate(model.classes_)}
    back = [r for r in back if r[3] in index]
    s, yb = categorizer.scores([(r[0], r[1]) for r in back]), np.array([index[r[3]] for r in back])
    right = (s.argmax(1) == yb).astype(float)
    checked = np.zeros(len(yb))  # each fifth checked with a curve made from the others
    for a, b in KFold(5, shuffle=True, random_state=0).split(s):
        t, curve = fit_confidence(s[a], right[a], yb[a])
        checked[b] = np.interp(top_share(s[b], t), *curve)
    artifact["temperature"], artifact["calibration"] = fit_confidence(s, right, yb)

    out = args.out or str(ROOT / "models" / "categorizer" / f"{args.lang}.pkl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(out + ".tmp", out)
    step(f"5/5 saved {out}, {os.path.getsize(out) / 1e6:.0f} MB; same category as Haiku on held-back ads: {right.mean():.1%}")
    print(bands(checked, right), flush=True)


if __name__ == "__main__":
    main()

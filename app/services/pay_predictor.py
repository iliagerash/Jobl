"""Estimates the pay of ads that don't state it, one model per country (DEV_PLAN.md D13).

Trained by scripts/train_salary.py on ads with stated pay. A linear model reads the words of the ad; a LightGBM on top
corrects it, and a second one estimates how far off the answer is. Estimates that aren't sure enough are not given.
"""

import logging
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from app.services.model_file import load_model

logger = logging.getLogger("jobl.api.pay_predictor")

MONTHLY = {"SG"}  # the boards show these per month, all others per year
TEXT_LENGTH = 4000

_TAG = re.compile(r"<[^>]+>|&\w+;")
_NUMBER = re.compile(r"\S*[\d$£€]\S*")
# Said next to stated pay, so the model would learn them from ads that don't need an estimate
_PAY_WORDS = re.compile(
    r"\b(?:(?:per|an?|pro|je|/)\s*(?:hour|hr|annum|year|month|week|day|stunde|jahr|monat)|hourly|annually|yearly|monthly|p\.?a\.?|p\.?h\.?"
    r"|gross|brutto\w*|salary|salaries|pay|paid|wage\w*|gehalt\w*|stundenlohn|compensation|remuneration|range|depending on experience|doe)\b",
    re.I,
)
_CONTRACT = re.compile(r"[-_ /]")


class Ad(NamedTuple):
    title: str
    text: str
    company: str
    city: str
    region: str
    category_id: int
    contract: str
    remote: bool


class Pay(NamedTuple):
    low: float
    high: float
    period: str
    error: float  # expected distance from the real middle, 0.15 = 15%


def make_ad(
    title: str, text: str | None, company: str | None, city: str | None, region: str | None, category_id: int | None, contract: str | None, remote: bool
) -> Ad:
    """The text may be HTML."""
    clean = _PAY_WORDS.sub(" ", _NUMBER.sub(" ", _TAG.sub(" ", (text or "")[: TEXT_LENGTH * 2])))
    return Ad(
        _PAY_WORDS.sub(" ", _NUMBER.sub(" ", title or "")), re.sub(r"\s+", " ", clean)[:TEXT_LENGTH], (company or "").strip().lower(),
        (city or "").strip().lower(), (region or "").strip().lower(), int(category_id or 0), _CONTRACT.sub("", (contract or "").lower()), bool(remote),
    )


def _vectorizer(bits: int, **options: Any) -> HashingVectorizer:
    return HashingVectorizer(n_features=2**bits, alternate_sign=False, norm=None, dtype=np.float32, **options)


# name: (what is read, vectorizer, weight). Hashed, so a model is a few arrays and needs no dictionary in memory.
BLOCKS = {
    "words": (lambda a: a.title, _vectorizer(18, ngram_range=(1, 2)), 1.0),
    "parts": (lambda a: a.title, _vectorizer(18, analyzer="char_wb", ngram_range=(3, 5)), 1.0),
    "text": (lambda a: a.text, _vectorizer(20, ngram_range=(1, 2)), 1.0),
    "company": (lambda a: [a.company] if a.company else [], _vectorizer(17, analyzer=lambda x: x), 0.7),
    "city": (lambda a: [f"{a.region}|{a.city}"], _vectorizer(15, analyzer=lambda x: x), 0.5),
    "region": (lambda a: [a.region], _vectorizer(12, analyzer=lambda x: x), 0.5),
    "kind": (lambda a: [f"category {a.category_id}", f"contract {a.contract}", f"remote {a.remote}"], _vectorizer(12, analyzer=lambda x: x), 0.5),
}


OFFSETS = dict(zip(BLOCKS, np.cumsum([0] + [v.n_features for _, v, _ in BLOCKS.values()])))


def count_words(ads: list[Ad]) -> dict[str, sparse.csr_matrix]:
    return {name: vectorizer.transform([read(a) for a in ads]) for name, (read, vectorizer, _) in BLOCKS.items()}


def weigh(counts: dict[str, sparse.csr_matrix], idf: dict[str, np.ndarray]) -> tuple[sparse.csr_matrix, np.ndarray]:
    """One matrix of all words, and per ad how many known words each block has and how rare its rarest one is. Empties counts."""
    blocks, known = [], []
    for name in BLOCKS:
        x = counts.pop(name)
        x.data = (1 + np.log(x.data)) * idf[name][x.indices]
        x.eliminate_zeros()
        if name in ("words", "text", "company", "city"):
            size = np.diff(x.indptr)
            rare = np.zeros(len(size))
            filled = np.flatnonzero(size)
            if len(filled):
                rare[filled] = np.maximum.reduceat(idf[name][x.indices], x.indptr[filled])
            known += [size, rare]
        normalize(x, copy=False)
        x.data *= np.float32(BLOCKS[name][2])
        blocks.append(x)
    return sparse.hstack(blocks, format="csr", dtype=np.float32), np.column_stack(known).astype(np.float32)


def facts(ads: list[Ad], lengths: list[int], lists: dict[str, dict[str, int]]) -> np.ndarray:
    return np.array([
        [len(a.title), n, a.remote, a.category_id, lists["region"].get(a.region, np.nan), lists["contract"].get(a.contract, np.nan)]
        for a, n in zip(ads, lengths)
    ], dtype=np.float32)


CATEGORICAL = [-3, -2, -1]  # category, region, contract: the last columns of facts


def dense(x: sparse.csr_matrix, coef: np.ndarray, known: np.ndarray, fact: np.ndarray) -> np.ndarray:
    """What the LightGBM models read: the linear model's answer, whole and by block, and how much is known about the ad."""
    row = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
    block = np.searchsorted(list(OFFSETS.values()), x.indices, side="right") - 1
    parts = np.bincount(row * len(BLOCKS) + block, x.data * coef[x.indices], x.shape[0] * len(BLOCKS)).reshape(-1, len(BLOCKS))
    return np.column_stack([parts.sum(1), parts, known, fact]).astype(np.float32)


class PayModel:
    """One country. Numbers inside are logarithms of yearly pay."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        import lightgbm as lgb

        self.artifact = artifact
        self._correct = lgb.Booster(model_str=artifact["correct"])
        self._error = lgb.Booster(model_str=artifact["error"])

    def estimate(self, ads: list[Ad]) -> tuple[np.ndarray, np.ndarray]:
        """Pay per year and the expected error, for every ad, sure or not."""
        return self.estimate_counted(count_words(ads), facts(ads, [len(a.text) for a in ads], self.artifact["lists"]))

    def estimate_counted(self, counts: dict[str, sparse.csr_matrix], fact: np.ndarray, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
        x, known = weigh(counts, self.artifact["idf"])
        features = dense(x, self.artifact["coef"], known, fact)
        correction = self._correct.predict(features, num_threads=threads)
        error = self._error.predict(np.column_stack([features, correction]), num_threads=threads)
        return np.exp(self.artifact["mean"] + features[:, 0] + correction), np.maximum(error, 0.02)


class PayPredictor:
    def __init__(self, folder: str) -> None:
        self._models: dict[str, PayModel] = {}
        for path in sorted(Path(folder).glob("*.pkl")):
            try:
                self._models[path.stem] = PayModel(load_model(path))
            except Exception:
                logger.exception("pay model %s failed to load", path)
        logger.info("pay models loaded: %s", sorted(self._models))

    def is_ready(self) -> bool:
        return bool(self._models)

    def predict(self, country: str | None, ad: Ad) -> Pay | None:
        """None for a country without a model and for ads the model isn't sure about."""
        model = self._models.get((country or "").upper())
        if model is None:
            return None
        (pay,), (error,) = model.estimate([ad])
        if error > model.artifact["limit"]:
            return None
        width = float(np.interp(error, *model.artifact["width"]))
        months = 12 if country.upper() in MONTHLY else 1
        step = 50 if months == 12 else 500
        low, high = (round(pay * f / months / step) * step for f in (1 - width, 1 + width))
        return Pay(float(low), float(high), "monthly" if months == 12 else "yearly", float(error))

import logging
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.services.model_file import load_model

logger = logging.getLogger("jobl.api.categorizer")

# If the model's top confidence for these category IDs falls below the threshold,
# the prediction is downgraded to Other (id=22) to avoid confident mislabels.
_CONFIDENCE_THRESHOLDS: dict[int, float] = {
    1:  0.5,  # Manufacturing & Engineering — 54% low-conf rate in production
    17: 0.5,  # Energy & Natural Resources — low F1 (0.296)
}


class JobCategorizer:
    def __init__(self, model_path: str) -> None:
        self._ready = False
        try:
            with open(model_path, "rb") as f:
                artifact = pickle.load(f)
            self._tfidf = artifact["tfidf"]
            self._booster = artifact["booster"]
            self._id_to_category = artifact["id_to_category"]
            self._ready = True
            logger.info("categorizer loaded from %s", model_path)
        except Exception as exc:
            raise RuntimeError(f"failed to load categorizer from {model_path}") from exc

    def is_ready(self) -> bool:
        return self._ready

    def predict(self, title: str, desc_plain: str) -> dict:
        text = f"{title} {title} {title} {desc_plain}"
        X = self._tfidf.transform([text])
        probs = self._booster.predict(X)[0]        # shape (num_classes,)
        pred_class = int(np.argmax(probs))         # 0-based
        confidence = float(probs[pred_class])
        category_id = pred_class + 1

        min_conf = _CONFIDENCE_THRESHOLDS.get(category_id)
        if min_conf is not None and confidence < min_conf:
            masked = probs.copy()
            masked[pred_class] = 0.0
            pred_class = int(np.argmax(masked))
            confidence = float(probs[pred_class])
            category_id = pred_class + 1

        return {**self._id_to_category[category_id], "confidence": confidence}


CATEGORIES = {
    1: "Manufacturing & Engineering", 2: "Automotive", 3: "Food & Beverage Manufacturing", 4: "IT & Telecommunications",
    5: "Construction & Infrastructure", 6: "Consulting & Advisory", 7: "Human Resources", 8: "Transportation & Logistics",
    9: "Healthcare & Medical Services", 10: "Aerospace & Defense", 11: "Financial Services & Banking",
    12: "Real Estate & Architecture", 13: "Marketing, Advertising & Media", 14: "Hospitality & Restaurants",
    15: "Retail, Wholesale & Customer Service", 16: "Education & Science", 17: "Energy & Natural Resources",
    18: "Nonprofit & Government", 19: "Arts, Entertainment & Recreation", 20: "Legal Services",
    21: "Security & Surveillance", 22: "Other",
}  # as in sql/seed_categories.sql
OTHER = 22
SURE_CATEGORY = 0.5  # confidence below which an ad goes to Other (DEV_PLAN.md section 3)

_EMAIL_RE = re.compile(r"\S+@\S+")
# 9 or more digits with the usual separators. A pay range such as "60.000 - 80.000" has more than one space around its dash.
_PHONE_RE = re.compile(r"(?<![\w.,])(?:\+|\(|00)?\d(?:[ ./()\-]{0,2}\d){8,14}(?!\w)")


def scrub(text: str) -> str:
    return _PHONE_RE.sub("[phone]", _EMAIL_RE.sub("[email]", text))


def category_text(plain: str) -> str:
    """An ad's plain text the way the per-language models read it, in training and in the API."""
    return scrub(re.sub(r"\s+", " ", plain).strip())


# How much of an ad the per-language models read. Training and answering must use the same.
WORDS_FROM_TEXT = 3000
PARTS_FROM_TEXT = 1200


def ad_parts(title: str, text: str) -> dict[str, str]:
    """The pieces of an ad that the vectorizers of a LanguageCategorizer read, by name."""
    return {"title": title, "words": text[:WORDS_FROM_TEXT], "parts": text[:PARTS_FROM_TEXT]}


class LanguageCategorizer:
    """One language's categorizer, trained by scripts/train_categorizer.py: a linear model on words and parts of words.

    `confidence` is the share of ads with such a score that were right on ads the model was not trained on.
    """

    def __init__(self, artifact: dict[str, Any]) -> None:
        self.artifact = artifact
        self._features = artifact["features"]  # [(part of the ad, fitted vectorizer, weight)]
        self._coef = artifact["coef"]  # (features, classes)
        self._intercept = artifact["intercept"]
        self._classes = artifact["classes"]  # category ids

    @classmethod
    def load(cls, path: str) -> "LanguageCategorizer":
        return cls(load_model(path))

    def scores(self, ads: list[tuple[str, str]]) -> np.ndarray:
        """ads: (title, plain text). One row per ad, one column per class."""
        parts = [ad_parts(title, text) for title, text in ads]
        total = np.tile(self._intercept, (len(ads), 1))
        start = 0
        for name, vectorizer, weight in self._features:
            x = vectorizer.transform([p[name] for p in parts])
            total += (x @ self._coef[start:start + x.shape[1]]) * weight
            start += x.shape[1]
        return total

    def confidence(self, scores: np.ndarray) -> np.ndarray:
        return np.interp(top_share(scores, self.artifact["temperature"]), *self.artifact["calibration"])

    def predict_many(self, ads: list[tuple[str, str]]) -> list[tuple[int, float]]:
        s = self.scores(ads)
        return [(int(self._classes[i]), float(c)) for i, c in zip(s.argmax(1), self.confidence(s))]


def top_share(scores: np.ndarray, temperature: float) -> np.ndarray:
    """The best class's share after softmax."""
    e = np.exp((scores - scores.max(1, keepdims=True)) * temperature)
    return 1 / e.sum(1)


def load_categorizers(folder: str) -> dict[str, LanguageCategorizer]:
    """By language. A file that can't be read is left out, and that language works as without these models."""
    models = {}
    for path in sorted(Path(folder).glob("*.pkl")):
        try:
            models[path.stem] = LanguageCategorizer.load(str(path))
        except Exception:
            logger.exception("categorizer %s failed to load", path)
    if not models:
        logger.error("no categorizers in %s", folder)
    return models

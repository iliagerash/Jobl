"""Category, job title and pay of an ad by the new models (DEV_PLAN.md D14), for /v1/process and /v1/embed.

Each function answers None when its model isn't there or fails; the caller then does what it did without it.
"""

import logging
from typing import Any, NamedTuple

from sqlalchemy import text as sa_text

from app.services.categorizer import OTHER, SURE_CATEGORY, category_text
from app.services.job_titles import vector_text
from app.services.pay_predictor import Pay, make_ad

logger = logging.getLogger("jobl.api.ad_models")

DISTANCE_PER_SCORE = 0.8  # the boards hide titles further away than 0.42; the lowest score given is 0.5
PAY_TEXT = 8000  # characters of the HTML read, as in training


class Category(NamedTuple):
    id: int
    confidence: float

    @property
    def sure(self) -> bool:
        return self.confidence >= SURE_CATEGORY

    @property
    def shown(self) -> int:
        return self.id if self.sure else OTHER


class Title(NamedTuple):
    id: int
    title: str
    distance: float


def categorize(models: Any, language: str | None, title: str, plain: str) -> Category | None:
    model = (getattr(models, "categorizers", None) or {}).get(language)
    if model is None:
        return None
    try:
        return Category(*model.predict_many([(title, category_text(plain))])[0])
    except Exception:
        logger.exception("categorizer %s failed", language)
        return None


def knows_titles(models: Any, language: str | None) -> bool:
    matcher = getattr(models, "job_titles", None)
    return matcher is not None and language in matcher.languages


def job_title(models: Any, language: str, title: str, category: Category | None, country: str | None) -> Title | None:
    """From the reviewed list. The matcher compares the ad's title alone, so it needs its own vector."""
    try:
        vector = models.biencoder.encode(vector_text(title, language))
        found = models.job_titles.match(
            title, language, category.id if category else None, category.confidence if category else 0.0, vector, (country or "").upper()
        )
    except Exception:
        logger.exception("job title matching failed")
        return None
    return Title(found.title_id, found.title, round((1 - found.confidence) * DISTANCE_PER_SCORE, 4)) if found else None


def nearest_keyword(embedding: list[float], language: str, category_id: int | None) -> Title | None:
    """The old way: the nearest row of keywords by the vector of title and text."""
    from app.db.session import SessionLocal

    try:
        with SessionLocal() as db:
            row = db.execute(sa_text(f"""
                SELECT k.canonical_id, k.title, CAST(:vec AS vector) <=> k.embedding AS distance
                  FROM keywords k
                 WHERE k.language_code = :lang {"AND k.category_id = :cat_id" if category_id else ""} AND k.embedding IS NOT NULL
                 ORDER BY CAST(:vec AS vector) <=> k.embedding
                 LIMIT 1
            """), {"vec": "[" + ",".join(f"{x:.6f}" for x in embedding) + "]", "lang": language, "cat_id": category_id}).first()
    except Exception:
        logger.exception("keyword matching failed")
        return None
    return Title(row.canonical_id, row.title, round(float(row.distance), 4)) if row and row.distance <= 0.5 else None


def pay(models: Any, country: str | None, title: str, html: str, category: Category | None, **ad: Any) -> Pay | None:
    """ad: company, city, region, contract, remote."""
    try:
        return models.pay_predictor.predict(
            country, make_ad(title, html[:PAY_TEXT], category_id=category.id if category and category.sure else 0, **ad)
        )
    except Exception:
        logger.exception("pay prediction failed")
        return None

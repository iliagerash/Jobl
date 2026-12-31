"""Category, job title and pay of an ad by the models (DEV_PLAN.md D14), for /v1/process and /v1/embed.

Each function answers None when its model isn't there or fails; the caller then leaves that field out.
"""

import logging
from typing import Any, NamedTuple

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


def pay(models: Any, country: str | None, title: str, html: str, category: Category | None, **ad: Any) -> Pay | None:
    """ad: company, city, region, contract, remote."""
    try:
        return models.pay_predictor.predict(
            country, make_ad(title, html[:PAY_TEXT], category_id=category.id if category and category.sure else 0, **ad)
        )
    except Exception:
        logger.exception("pay prediction failed")
        return None

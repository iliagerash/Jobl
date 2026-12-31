import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import settings

logger = logging.getLogger("jobl.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.categorizer = None
    app.state.categorizers = {}
    app.state.biencoder = None
    app.state.job_titles = None
    app.state.salary_predictor = None
    app.state.pay_predictor = None

    # One categorizer per language; the old one only for English or French without a new one
    if settings.categorizer_model_dir:
        from app.services.categorizer import load_categorizers
        app.state.categorizers = load_categorizers(settings.categorizer_model_dir)
    if settings.categorizer_model_path and not {"en", "fr"} <= set(app.state.categorizers):
        try:
            from app.services.categorizer import JobCategorizer
            app.state.categorizer = JobCategorizer(settings.categorizer_model_path)
        except Exception:
            logger.exception("categorizer failed to load")

    # Bi-encoder (ONNX)
    if settings.biencoder_model_path:
        try:
            from app.services.biencoder import BiEncoder
            app.state.biencoder = BiEncoder(settings.biencoder_model_path)
        except Exception:
            logger.exception("biencoder failed to load")

    # Job titles from the reviewed list; they need the bi-encoder. Without them, keywords is searched as before.
    if settings.job_titles and app.state.biencoder:
        try:
            from app.services.job_titles import JobTitleMatcher
            app.state.job_titles = JobTitleMatcher.load(settings.job_titles_path)
        except Exception:
            logger.exception("job titles failed to load")

    # Pay prediction: the new models if there are any, else the old ones
    if settings.salary_models_dir:
        try:
            from app.services.pay_predictor import PayPredictor
            predictor = PayPredictor(settings.salary_models_dir)
            app.state.pay_predictor = predictor if predictor.is_ready() else None
            if not app.state.pay_predictor:
                logger.error("no pay models in %s", settings.salary_models_dir)
        except Exception:
            logger.exception("pay models failed to load")
    if settings.intelligence_models_path and not app.state.pay_predictor:
        try:
            from app.services.salary_predictor import SalaryPredictor
            app.state.salary_predictor = SalaryPredictor(settings.intelligence_models_path)
        except Exception:
            logger.exception("salary predictor failed to load")

    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.include_router(api_router, prefix=settings.api_prefix)

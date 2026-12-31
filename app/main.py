import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import settings

logger = logging.getLogger("jobl.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.categorizers = {}
    app.state.biencoder = None
    app.state.job_titles = None
    app.state.pay_predictor = None

    # One categorizer per language
    if settings.categorizer_model_path:
        from app.services.categorizer import load_categorizers
        app.state.categorizers = load_categorizers(settings.categorizer_model_path)

    # Bi-encoder (ONNX)
    if settings.biencoder_model_path:
        try:
            from app.services.biencoder import BiEncoder
            app.state.biencoder = BiEncoder(settings.biencoder_model_path)
        except Exception:
            logger.exception("biencoder failed to load")

    # Job titles from the reviewed list; they need the bi-encoder
    if app.state.biencoder:
        try:
            from app.services.job_titles import JobTitleMatcher
            app.state.job_titles = JobTitleMatcher.load(settings.job_titles_path)
        except Exception:
            logger.exception("job titles failed to load")

    # Pay prediction: one model per country
    if settings.salary_model_path:
        try:
            from app.services.pay_predictor import PayPredictor
            predictor = PayPredictor(settings.salary_model_path)
            app.state.pay_predictor = predictor if predictor.is_ready() else None
            if not app.state.pay_predictor:
                logger.error("no pay models in %s", settings.salary_model_path)
        except Exception:
            logger.exception("pay models failed to load")

    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.include_router(api_router, prefix=settings.api_prefix)

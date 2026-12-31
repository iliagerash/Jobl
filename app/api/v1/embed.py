from bs4 import BeautifulSoup
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.services.ad_models import Category, Title, categorize, job_title, knows_titles, nearest_keyword
from app.services.language import detect_language_code

router = APIRouter()


class EmbedRequest(BaseModel):
    title: str = Field(min_length=1, max_length=512)
    description: str | None = None
    type: str = Field(default="job", pattern="^(job|resume)$")
    language: str | None = None
    country: str | None = None
    category_id: int | None = None

    model_config = ConfigDict(str_strip_whitespace=True)


class KeywordOut(BaseModel):
    canonical_id: int
    title: str
    distance: float


class EmbedResponse(BaseModel):
    embedding: list[float]
    language: str | None = None
    keyword: KeywordOut | None = None


@router.post("/embed", response_model=EmbedResponse)
def embed(body: EmbedRequest, request: Request) -> EmbedResponse:
    biencoder = getattr(request.app.state, "biencoder", None)
    if not biencoder or not biencoder.is_ready():
        raise HTTPException(status_code=503, detail="Bi-encoder model not loaded")

    lang = body.language
    if not lang:
        result = detect_language_code(
            title=body.title, description=body.description,
            country_code=body.country, source_db=None,
        )
        lang = result.language_code

    country = body.country or "XX"
    plain_text = BeautifulSoup(body.description, "lxml").get_text(separator=" ") if body.description else None
    text = f"{body.title} — {plain_text[:2000]}" if plain_text else body.title
    prefixed = f"[lang={lang or 'unknown'}][country={country}][type={body.type}] {text}"

    embedding = biencoder.encode(prefixed)

    found: Title | None = None
    if knows_titles(request.app.state, lang):
        if body.category_id:
            category = Category(body.category_id, 1.0)
        else:
            category = categorize(request.app.state, lang, body.title, plain_text) if plain_text else None
        found = job_title(request.app.state, lang, body.title, category, body.country)
    elif lang:
        found = nearest_keyword(embedding, lang, body.category_id)
    keyword = KeywordOut(canonical_id=found.id, title=found.title, distance=found.distance) if found else None

    return EmbedResponse(embedding=embedding, language=lang, keyword=keyword)

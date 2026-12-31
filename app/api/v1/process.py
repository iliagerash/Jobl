import logging
import re
from typing import Any

from bs4 import BeautifulSoup
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from app.services.ad_models import Category, Title, categorize, job_title, knows_titles, nearest_keyword, pay
from app.services.categorizer import CATEGORIES
from app.services.cleaner import clean_job_description, extract_expiry_raw
from app.services.language import detect_language_code

logger = logging.getLogger("jobl.api.process")

router = APIRouter()

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_EN_FR = {"en", "fr"}

# Keywords that suggest an email is for submitting an application
_APPLY_KEYWORDS_RE = re.compile(
    r"\b("
    r"apply|applying|application|applicants?"
    r"|submit|submission"
    r"|send.{0,30}(resume|cv|application|candidature)"
    r"|email.{0,30}(resume|cv|application|candidature)"
    r"|resume|curriculum vitae|\bcv\b|cover.?letter"
    r"|contact|staffing|recruit\w*|inquir\w*|emailing|reach\s+out|more\s+information|learn\s+more"
    r"|postuler|appliquer|candidature|soumettre|envoyer.{0,30}(cv|candidature|courriel)"
    r"|faire.{0,10}demande"
    r"|Bewerbung\w*|bewerben|bewirb\w*|Lebenslauf"
    r"|sende.{0,40}Unterlagen|schicke.{0,40}Unterlagen"
    r"|zukommen\s+lassen"
    r"|Kontakt\b|Ansprechpartner\w*|Ansprechperson"
    r"|E-Mail\s*:"
    r"|Rückfragen|Auskünfte?\w*"
    r"|Noch\s+Fragen\b|Haben\s+Sie\s+(?:noch\s+)?Fragen\b"
    r"|Für\s+(?:Rück)?[Ff]ragen\b|Bei\s+[Ff]ragen\b"
    r"|Fragen\s+beantworten\b"
    r"|wenden\s+Sie\s+sich\b|melden\s+Sie\s+sich\b"
    r"|wende\s+(?:dich|Dich)\b|melde\s+(?:dich|Dich)\b"
    r"|steh[et]n?\s+(?:Ihnen|dir|euch|uns)\b"
    r"|Personalreferent\w*|Talent\s+Acquisition"
    r"|(?:per|via|über)\s+E-Mail\b"
    r"|Du\s+erreichst\b|erreichst\s+(?:Du|mich|uns)\b"
    r"|[Aa]plica\b|[Pp]ostula\b|[Pp]ostúlate\b"
    r"|[Ee]scr[íi]benos?\b|[Ee]nv[íi]a(?:me|nos)?\b"
    r"|[Cc]orreo\s*:|[Cc]ontacto\b"
    r"|[Cc]andidatura\b|[Hh]oja\s+de\s+vida\b"
    r"|[Rr]eclutando\b|[Rr]eclutamiento\b"
    r"|send\s+an?\s+email\s+to\b"
    r"|[Ee]nvi(?:e|ar|[ao])\b|[Ee]nviadas?\b"
    r"|[Ee]mail\s*:"
    r"|[Cc]urr[íi]culos?\b|[Cc]\.V\."
    r"|[Cc]andidaturas?\b|[Cc]andidate-se\b|[Cc]andidatar(?:-se)?\b"
    r"|[Ii]nteressad[oa]s?\b"
    r"|[Vv]agas?\b"
    r"|[Cc]ontacto\b|[Cc]ontacte\b|[Cc]ontate\b"
    r"|[Rr]ecrutamento\b"
    r"|[Pp]elo\s+e-?mail\b|[Pp]or\s+e-?mail\b"
    r"|sollicit\w+"
    r"|[Ss]tuur\b|[Ss]turen\b"
    r"|[Mm]ail\w*\b"
    r"|[Vv]acature[s]?\b"
    r"|[Vv]raag\b|[Vv]ragen\b"
    r"|[Ii]nformatie\b|[Ww]erving\b"
    r"|[Rr]eageer\w*\b|[Pp]ersoneels\w+\b"
    r"|[Ff]unctie\b"
    r"|[Рр]езюме\b"
    r"|[Нн]адсила\w+\b"
    r"|[Вв]ідправ\w+\b"
    r"|пиши\b|пишіть\b"
    r"|зв.язатися\b"
    r"|лист\w*\s+на\b"
    r"|βιογραφικ\w+"
    r"|αποστολ\w+|αποστείλ\w+"
    r"|στείλ\w+"
    r"|αίτησ\w+"
    r"|[Εε]πικοινων\w+"
    r"|kontakt\w*"
    r"|ansøg\w+"
    r"|spørgsmål\b"
    r"|stilling\w+"
    r"|rekrutter\w+"
    r")\b",
    re.IGNORECASE,
)
_EXCLUDE_KEYWORDS_RE = re.compile(
    r"\b("
    r"accommodations?|accessibilit\w*"
    r"|reasonable.{0,20}accommodations?"
    r"|disability|disabilities|handicap"
    r"|mesures?.{0,20}d.adaptation|adaptation"
    r"|accessibilité|personnes?.{0,20}handicapées?"
    r"|fraud|scam|suspicious|legitimacy|authenticity|phishing|spoofing|impersonat"
    r"|gdpr|ccpa|\baedt\b|pay\s+transparency"
    r"|your\s+(?:personal\s+)?data\s+(?:is|are|may\s+be)\s+process\w*"
    r"|data\s+protection\s+(?:officer|law|regulation|act|policy)"
    r"|data\s+retention"
    r"|local\s+law\s+\d+"
    r"|privacy\s+(?:notice|policy|statement)"
    r"|equal\s+employment\s+opportunity"
    r"|institutional\s+equity"
    r"|not\s+accept\w*\s+applications?\s+(?:via|by|through|over)\s+email"
    r"|ejercicio\s+de\s+(?:sus|tus)\s+derechos\b"
    r"|supresión\b"
    r"|your\s+personal\s+data\b"
    r"|dados\s+pessoais\b|lei\s+geral\s+de\s+proteção"
    r"|persoonsgegevens\b|privacybeleid\b|gegevensbescherming\b"
    r")\b",
    re.IGNORECASE,
)
_EXCLUDE_LOCAL_PART_RE = re.compile(
    r"accommodat|accessib|disability|disabilities|compliance|noreply|no.reply|donotreply|do.not.reply|(?:^|[._-])support|helpdesk|help.desk|fraud|scam|\beeo\b|\bdpo\b|privacy|gdpr",
    re.IGNORECASE,
)
_CONTEXT_WINDOW = 250  # characters around the email to search for keywords

# Keywords that may appear in the local part of an application email address
_LOCAL_PART_RE = re.compile(
    r"apply|application|careers?|recruit\w*|recrut\w*|hiring|jobs?|emploi|candidat\w*|rh|hr|human.?resources?|people.?culture|contact"
    r"|bewerbung\w*|bewerber\w*|karriere|personalgewinnung|personalentwicklung|ausbildung"
    r"|kontakt|personal"
    r"|recursoshumanos|talento"
    r"|curriculos?|vagas?|selecao|talentos?|oportunidades?"
    r"|sollicitati\w*|vacatures?|werkenbij|werken"
    r"|vacancy",
    re.IGNORECASE,
)


def _extract_application_email(text: str) -> str | None:
    """Return the first email that looks like an application address.

    Two strategies (both require absence of accommodation/disability keywords):
    1. Email appears near apply/submit/cv keywords in a 300-char context window.
    2. Email local part (left of @) itself contains apply/careers/hr/recruitment
       keywords — e.g. careers@company.com, hr@acme.org, recruitment@firm.com.
    """
    for m in _EMAIL_RE.finditer(text):
        local_part = m.group(0).split("@")[0]
        if _EXCLUDE_LOCAL_PART_RE.search(local_part):
            continue
        # Strong local-part signal (careers@, hr@, recruiter@, etc.): return immediately,
        # but only if accommodation/disability keywords aren't in the 200 chars BEFORE
        # the email (indicating it is an accommodation contact rather than an apply
        # address, e.g. "contact myworkdayrecruitment@gflenv.com for accommodation").
        # We only look backward — company boilerplate after the email (e.g. "disability
        # services provider") must not suppress a valid recruitment address.
        if _LOCAL_PART_RE.search(local_part):
            narrow_start = max(0, m.start() - 200)
            narrow = _EMAIL_RE.sub("", text[narrow_start:m.end()])
            if not _EXCLUDE_KEYWORDS_RE.search(narrow):
                return m.group(0)
        start = max(0, m.start() - _CONTEXT_WINDOW)
        end = min(len(text), m.end() + _CONTEXT_WINDOW)
        context = _EMAIL_RE.sub("", text[start:end])
        if _EXCLUDE_KEYWORDS_RE.search(context):
            continue
        if _APPLY_KEYWORDS_RE.search(context):
            return m.group(0)
    return None


class ProcessRequest(BaseModel):
    title: str = Field(min_length=1, max_length=512)
    description: str
    original_category: str | None = None
    full: int = Field(default=1, ge=0, le=1)
    country_code: str | None = None
    city_title: str | None = None
    region_title: str | None = None
    company_name: str | None = None
    contract: str | None = None
    is_remote: bool = False
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: str | None = None
    destination: str | None = None
    category_id: int | None = None
    embedding: list[float] | None = None

    model_config = ConfigDict(str_strip_whitespace=True)


class CategoryOut(BaseModel):
    id: int | None
    title: str
    confidence: float | None = None


class KeywordOut(BaseModel):
    canonical_id: int
    title: str
    distance: float


class SalaryPrediction(BaseModel):
    salary_min: float
    salary_max: float
    salary_period: str


class ProcessResponse(BaseModel):
    title_normalized: str
    description_clean: str
    application_email: str | None
    expiry_date: str | None
    category: CategoryOut | None
    embedding: list[float] | None = None
    keyword: KeywordOut | None = None
    salary_prediction: SalaryPrediction | None = None


def _new_category(body: ProcessRequest, models: Any, lang: str | None, plain_text: str) -> Category | None:
    """A category sent by the caller counts; leave it out to let the model decide."""
    if body.category_id:
        return Category(body.category_id, 1.0)
    return categorize(models, lang, body.title, plain_text)


def _category_out(body: ProcessRequest, category: Category) -> CategoryOut:
    if body.category_id:
        return CategoryOut(id=body.category_id, title="", confidence=None)
    return CategoryOut(id=category.shown, title=CATEGORIES[category.shown], confidence=round(category.confidence, 4))


def _embed(title: str, plain_text: str, lang: str | None, models: Any) -> list[float] | None:
    biencoder = getattr(models, "biencoder", None)
    if not biencoder or not biencoder.is_ready():
        return None
    try:
        return biencoder.encode(f"[lang={lang}][country=XX][type=job] {title} — {plain_text[:2000]}")
    except Exception:
        logger.exception("biencoder.encode failed")
        return None


def _keyword_out(found: Title | None) -> KeywordOut | None:
    return KeywordOut(canonical_id=found.id, title=found.title, distance=found.distance) if found else None


def _new_keyword(body: ProcessRequest, models: Any, lang: str, category: Category | None) -> KeywordOut | None:
    return _keyword_out(job_title(models, lang, body.title, category, body.country_code)) if knows_titles(models, lang) else None


def _has_new_pay(models: Any) -> bool:
    predictor = getattr(models, "pay_predictor", None)
    return predictor is not None and predictor.is_ready()


def _new_pay(body: ProcessRequest, models: Any, category: Category | None) -> SalaryPrediction | None:
    if (body.salary_min and body.salary_min > 0) or not _has_new_pay(models):
        return None
    found = pay(
        models, body.country_code, body.title, body.description, category, company=body.company_name, city=body.city_title,
        region=body.region_title, contract=body.contract, remote=body.is_remote,
    )
    return SalaryPrediction(salary_min=found.low, salary_max=found.high, salary_period=found.period) if found else None


def _old_pay(body: ProcessRequest, models: Any, category: CategoryOut | None, plain_text: str) -> SalaryPrediction | None:
    predictor = getattr(models, "salary_predictor", None)
    if (body.salary_min and body.salary_min > 0) or not predictor or not predictor.is_ready():
        return None
    try:
        result = predictor.predict(
            title=body.title, country_code=body.country_code or "XX", city_title=body.city_title, region_title=body.region_title,
            category_id=category.id if category else None, is_remote=body.is_remote, contract=body.contract, description=plain_text,
        )
        return SalaryPrediction(**result) if result else None
    except Exception:
        logger.exception("salary_predictor.predict failed")
        return None


@router.post("/process", response_model=ProcessResponse)
def process(body: ProcessRequest, request: Request) -> ProcessResponse:
    # 2. Clean description (always, all languages)
    clean_result = clean_job_description(body.description)

    if not body.full:
        # Light mode: description cleaning, email and expiry extraction only.
        # Language detection and categorization are skipped.
        plain_text = BeautifulSoup(clean_result.html, "lxml").get_text(separator=" ")
        raw_expiry = extract_expiry_raw(body.description)
        application_email = _extract_application_email(plain_text)
        description_clean = clean_result.html
        if application_email:
            description_clean = description_clean.replace(application_email, "***email_hidden***")
        return ProcessResponse(
            title_normalized=body.title,
            description_clean=description_clean,
            application_email=application_email,
            expiry_date=raw_expiry.isoformat() if raw_expiry else None,
            category=None,
        )

    # 1. Detect language from title + description text
    lang_result = detect_language_code(
        title=body.title,
        description=body.description,
        country_code=None,
        source_db=None,
    )
    lang = lang_result.language_code

    models = request.app.state
    if lang not in _EN_FR:
        # Clean text and vector for every language. A category, title and pay come only from the new models.
        plain_text = BeautifulSoup(clean_result.html, "lxml").get_text(separator=" ")
        has_model = lang in (getattr(models, "categorizers", None) or {})
        category = _new_category(body, models, lang, plain_text)
        if has_model and category:
            shown = _category_out(body, category)
        elif body.original_category:
            shown = CategoryOut(id=None, title=body.original_category)
        else:
            shown = CategoryOut(id=22, title="Other")
        return ProcessResponse(
            title_normalized=body.title,
            description_clean=clean_result.html,
            application_email=None,
            expiry_date=None,
            category=shown,
            embedding=_embed(body.title, plain_text, lang, models),
            keyword=_new_keyword(body, models, lang, category) if has_model else None,
            salary_prediction=_new_pay(body, models, category),
        )

    # 3. Expiry date — use raw extraction so past dates are still returned
    raw_expiry = extract_expiry_raw(body.description)
    expiry_date: str | None = raw_expiry.isoformat() if raw_expiry else None

    # 4. Extract application email and mask it in HTML.
    # Primary: iterate all hl-email spans and return the first that passes
    # exclusion checks (local-part filter + parent paragraph context).
    # This handles multiple hl-email tags where the first may be an
    # accommodation/compliance address that should be skipped.
    plain_text = BeautifulSoup(clean_result.html, "lxml").get_text(separator=" ")
    raw_soup = BeautifulSoup(body.description, "lxml")
    application_email: str | None = None
    for hl_tag in raw_soup.find_all("span", class_="hl-email"):
        candidate = hl_tag.get_text(strip=True)
        if not _EMAIL_RE.fullmatch(candidate):
            continue
        local_part = candidate.split("@")[0]
        if _EXCLUDE_LOCAL_PART_RE.search(local_part):
            continue
        container = hl_tag.parent or hl_tag
        container_text = container.get_text()
        # Also check the immediately preceding sibling: the disability/
        # accommodation context may be in a separate <p> that continues
        # into the paragraph holding the email address.
        prev_sib = container.find_previous_sibling() if container is not hl_tag else None
        if prev_sib:
            container_text = prev_sib.get_text() + " " + container_text
        if not _EXCLUDE_KEYWORDS_RE.search(container_text):
            application_email = candidate
            break
    if application_email is None:
        application_email = _extract_application_email(plain_text)
    description_clean = clean_result.html
    if application_email:
        description_clean = description_clean.replace(application_email, "***email_hidden***")

    # 5. Category: the caller's, else the language's own model, else the old one
    category: CategoryOut | None = None
    sure = _new_category(body, models, lang, plain_text)
    if sure:
        category = _category_out(body, sure)
    else:
        categorizer = getattr(models, "categorizer", None)
        if categorizer and categorizer.is_ready():
            try:
                desc_plain = BeautifulSoup(description_clean, "lxml").get_text()
                cat = categorizer.predict(body.title, desc_plain)
                category = CategoryOut(id=cat["id"], title=cat["title"], confidence=cat.get("confidence"))
                sure = Category(cat["id"], cat["confidence"])
            except Exception:
                logger.exception("categorizer.predict failed")

    # 6. Embedding (skip if provided in request)
    embedding = body.embedding or _embed(body.title, plain_text, lang, models)

    # 7. Job title
    keyword: KeywordOut | None = None
    if knows_titles(models, lang):
        keyword = _new_keyword(body, models, lang, sure)
    elif embedding and category and category.id:
        keyword = _keyword_out(nearest_keyword(embedding, lang, category.id))

    # 8. Pay prediction (only if pay is not already stated)
    if _has_new_pay(models):
        salary_prediction = _new_pay(body, models, sure)
    else:
        salary_prediction = _old_pay(body, models, category, plain_text)

    return ProcessResponse(
        title_normalized=body.title,
        description_clean=description_clean,
        application_email=application_email,
        expiry_date=expiry_date,
        category=category,
        embedding=embedding,
        keyword=keyword,
        salary_prediction=salary_prediction,
    )

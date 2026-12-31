"""What /v1/process and /v1/embed answer with the new models, without them, and when one is missing."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.router import api_router
from app.main import app as real_app
from app.services.categorizer import OTHER, load_categorizers
from app.services.job_titles import JobTitle
from app.services.pay_predictor import Pay

ADS = {
    "en": ("Registered Nurse", "We are looking for a nurse to care for the patients of our hospital during the night and at weekends."),
    "de": ("Krankenpfleger (m/w/d)", "Wir suchen für unser Krankenhaus eine Pflegekraft, die sich mit Freude um unsere Patienten kümmert."),
    "fr": ("Infirmier", "Nous recherchons pour notre hôpital une personne qui prendra soin de nos patients pendant la nuit."),
    "es": ("Enfermero", "Buscamos para nuestro hospital una persona que cuide de nuestros pacientes durante la noche y los fines de semana."),
    "gr": ("Νοσηλευτής", "Ζητείται νοσηλευτής για το νοσοκομείο μας με εμπειρία στη φροντίδα των ασθενών και διάθεση για εργασία."),
    "it": ("Infermiere", "Cerchiamo per il nostro ospedale una persona che si prenda cura dei nostri pazienti durante la notte."),
}


class Categorizer:
    def __init__(self, confidence):
        self.confidence, self.seen = confidence, []

    def predict_many(self, ads):
        self.seen += ads
        return [(9, self.confidence)]


class Encoder:
    def is_ready(self):
        return True

    def encode(self, text):
        return [float(len(text)), 0.0]


class Titles:
    languages = dict.fromkeys(["en", "de", "fr", "es", "gr"])

    def __init__(self):
        self.asked = []

    def match(self, *args):
        self.asked.append(args)
        return JobTitle(77, "Nurse", 0.75)


class PayModels:
    def __init__(self):
        self.asked = []

    def is_ready(self):
        return True

    def predict(self, country, ad):
        self.asked.append((country, ad))
        return Pay(50000.0, 60000.0, "yearly", 0.1) if country == "DE" else None


@pytest.fixture
def bare():
    """The API without categories, titles and pay."""
    app = FastAPI()
    app.include_router(api_router, prefix="/v1")
    app.state.biencoder = Encoder()
    return app


@pytest.fixture
def new(bare):
    bare.state.categorizers = {lang: Categorizer(0.9) for lang in ("en", "de", "fr", "es", "gr")}
    bare.state.job_titles, bare.state.pay_predictor = Titles(), PayModels()
    return bare


def process(app, lang, **fields):
    title, text = ADS[lang]
    r = TestClient(app).post("/v1/process", json={"title": title, "description": f"<p>{text}</p>", **fields})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_without_models_english_and_french_get_clean_text_and_vector(bare, lang):
    r = process(bare, lang, country_code="US", original_category="Care")
    assert r["category"] is None and r["keyword"] is None and r["salary_prediction"] is None
    assert r["description_clean"] and r["embedding"]
    assert process(bare, lang, category_id=3)["category"] == {"id": 3, "title": "", "confidence": None}


@pytest.mark.parametrize("lang", ["de", "es", "gr", "it"])
def test_a_language_without_a_model_keeps_the_sources_category(bare, lang):
    r = process(bare, lang, original_category="Pflege", category_id=9)
    assert r["category"] == {"id": None, "title": "Pflege", "confidence": None}
    assert r["keyword"] is None and r["salary_prediction"] is None and r["embedding"]
    assert process(bare, lang)["category"]["id"] == 22


@pytest.mark.parametrize("lang", ["en", "de", "fr", "es", "gr"])
def test_each_language_gets_a_category_and_a_title(new, lang):
    r = process(new, lang, country_code="ca", original_category="Something")
    assert r["category"] == {"id": 9, "title": "Healthcare & Medical Services", "confidence": 0.9}
    assert r["keyword"] == {"canonical_id": 77, "title": "Nurse", "distance": 0.2}
    title, language, category, confidence, vector, country = new.state.job_titles.asked[0]
    assert (title, language, category, confidence, country) == (ADS[lang][0], lang, 9, 0.9, "CA")
    assert vector == [len(f"[lang={lang}][country=XX][type=job] {title}"), 0]


def test_an_unsure_category_becomes_other(new):
    new.state.categorizers["de"] = Categorizer(0.4)
    r = process(new, "de", country_code="DE")
    assert r["category"] == {"id": OTHER, "title": "Other", "confidence": 0.4}
    assert new.state.job_titles.asked[0][2:4] == (9, 0.4)  # the matcher then compares the whole list
    assert new.state.pay_predictor.asked[0][1].category_id == 0


def test_the_callers_category_counts(new):
    for lang in ("en", "de"):
        r = process(new, lang, category_id=3)
        assert r["category"] == {"id": 3, "title": "", "confidence": None}
        assert new.state.job_titles.asked[-1][2:4] == (3, 1.0)
        assert not new.state.categorizers[lang].seen


def test_other_languages_keep_only_clean_text_vector_and_pay(new):
    r = process(new, "it", original_category="Sanità", country_code="DE")
    assert r["category"]["title"] == "Sanità" and r["keyword"] is None and r["embedding"]
    assert r["salary_prediction"]["salary_min"] == 50000


def test_pay_is_only_estimated_when_not_stated(new):
    r = process(new, "de", country_code="DE", city_title="Köln", company_name="Klinik")
    assert r["salary_prediction"] == {"salary_min": 50000, "salary_max": 60000, "salary_period": "yearly"}
    ad = new.state.pay_predictor.asked[0][1]
    assert (ad.city, ad.company, ad.category_id) == ("köln", "klinik", 9) and "Pflegekraft" in ad.text
    assert process(new, "de", country_code="DE", salary_min=40000)["salary_prediction"] is None
    assert process(new, "fr", country_code="FR")["salary_prediction"] is None


def test_a_missing_model_only_affects_its_language(new):
    del new.state.categorizers["de"], new.state.categorizers["fr"]
    assert process(new, "de", original_category="Pflege")["category"]["id"] is None
    r = process(new, "fr", original_category="Santé")
    assert r["category"] is None and r["description_clean"] and r["embedding"]
    new.state.job_titles = None
    r = process(new, "en")
    assert r["keyword"] is None and r["category"]["id"] == 9


def test_a_failing_model_does_not_stop_the_answer(new):
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError

    new.state.categorizers = dict.fromkeys(["en", "de"], Broken())
    assert process(new, "en")["category"] is None
    assert process(new, "de", original_category="Pflege")["category"]["title"] == "Pflege"


def test_email_and_expiry_stay_english_and_french_only(new):
    mail = {"description": f"<p>{ADS['en'][1]} Apply by email: jobs@example.com</p>"}
    r = process(new, "en", **mail)
    assert r["application_email"] == "jobs@example.com" and "***email_hidden***" in r["description_clean"]
    mail = {"description": f"<p>{ADS['de'][1]} Bewerbung an jobs@example.com</p>"}
    r = process(new, "de", **mail)
    assert r["application_email"] is None and "***email_hidden***" not in r["description_clean"]


def test_embed_uses_the_same_titles(new):
    title, text = ADS["en"]
    ask = lambda **f: TestClient(new).post("/v1/embed", json={"title": title, "country": "US", **f}).json()  # noqa: E731
    r = ask(description=text, type="resume")
    assert r["keyword"] == {"canonical_id": 77, "title": "Nurse", "distance": 0.2}
    assert r["embedding"] == [len(f"[lang=en][country=US][type=resume] {title} — {text}"), 0]
    assert new.state.job_titles.asked[-1][2:4] == (9, 0.9)
    ask(category_id=3)
    assert new.state.job_titles.asked[-1][2:4] == (3, 1.0)
    ask(language="en")
    assert new.state.job_titles.asked[-1][2:4] == (None, 0.0)


@pytest.mark.parametrize("lang", ["en", "de", "it"])
def test_without_the_vector_everything_else_is_the_same(new, lang):
    full, light = (process(new, lang, country_code="DE", original_category="Pflege", with_vector=v) for v in (True, False))
    assert full.pop("embedding") and light.pop("embedding") is None
    assert full == light


def test_embed_without_the_title(new):
    title, text = ADS["en"]
    r = TestClient(new).post("/v1/embed", json={"title": title, "description": text, "with_title": False}).json()
    assert r["embedding"] and r["keyword"] is None and not new.state.job_titles.asked


def test_the_separate_vector_reads_the_same_text(new):
    """The Parser asks for the vector on its own, from the cleaned text: it must be the vector /v1/process makes."""
    seen = []
    new.state.biencoder.encode = lambda text: seen.append(text) or [1.0]
    for lang in ("en", "de", "it"):
        seen.clear()
        r = process(new, lang)
        in_process = next(t for t in seen if ADS[lang][1] in t)
        TestClient(new).post("/v1/embed", json={"title": r["title_normalized"], "description": r["description_clean"], "with_title": False})
        assert seen[-1] == in_process


def test_embed_without_models_only_makes_the_vector(bare):
    r = TestClient(bare).post("/v1/embed", json={"title": ADS["en"][0], "description": ADS["en"][1]}).json()
    assert r["keyword"] is None and r["embedding"] and r["language"] == "en"


def test_a_broken_model_file_is_left_out(tmp_path):
    (tmp_path / "de.pkl").write_bytes(b"nonsense")
    assert load_categorizers(str(tmp_path)) == {} == load_categorizers(str(tmp_path / "missing"))


def test_the_schema_has_not_changed():
    """The Parser checks it against a saved copy."""
    schemas = real_app.openapi()["components"]["schemas"]
    assert set(schemas["ProcessResponse"]["properties"]) == {
        "title_normalized", "description_clean", "application_email", "expiry_date", "category", "embedding", "keyword", "salary_prediction",
    }

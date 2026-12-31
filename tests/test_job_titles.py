import numpy as np
import pytest

from app.services.job_titles import WHOLE_LIST, Example, Job, JobTitleMatcher, LanguageTitles, core_title, full_title, levels


def job(title_id, category, title, *others, **countries):
    v = np.eye(8, dtype=np.float32)[[title_id]]
    return Job(title_id, category, title, countries, [title, *others], [title], [title], v, v, 5)


JOBS = [job(1, 15, "Vendeur", "conseiller de vente", CA="Commis-vendeur"), job(2, 15, "Directeur de magasin"), job(3, 9, "Infirmier")]


EXAMPLES = [Example("Aide de rayon", 15, [1]), Example("Chef de rayon", 15, [2]), Example("Emballeur", 15, [])]


class ByVector:
    """Stands in for the trained models: the score is the vectors' similarity."""

    def predict_proba(self, x):
        return np.column_stack([1 - x[:, 0], x[:, 0]])


def matcher(**limits):
    titles = LanguageTitles(JOBS, EXAMPLES)
    return JobTitleMatcher({"languages": {"fr": titles}, "models": [ByVector()], "limits": {"fr": 0.6, WHOLE_LIST: 0.9} | limits})


@pytest.mark.parametrize("ad, core", [
    ("Verkäufer*in (m/w/d) in Berlin", "verkaufer"),
    ("Senior Accountant - London (Hybrid)", "accountant"),
    ("Vendeur(se) H/F - CDI", "vendeur"),
    ("Ζητείται Οδηγός", "οδηγος"),
    ("C++ Developer", "c++ developer"),
    ("H/F", ""),
])
def test_core_title(ad, core):
    assert core_title(ad) == core


def test_level_words():
    assert levels(full_title("Assistant Manager"))[:2].tolist() == [1, 1]
    assert levels(full_title("Filialleiter/in"))[:2].tolist() == [0, 1]


def test_only_the_ads_category_is_compared():
    rows, x = LanguageTitles(JOBS, []).features("Infirmier", 15, JOBS[0].vectors[0])
    assert rows.tolist() == [0, 1] and len(x) == 2
    rows, _ = LanguageTitles(JOBS, []).features("Infirmier", None, JOBS[0].vectors[0])
    assert len(rows) == 3


def test_title_in_the_countrys_wording():
    v = JOBS[0].vectors[0]
    assert matcher().match("Vendeur", "fr", 15, 0.9, v, "FR")[:2] == (1, "Vendeur")
    assert matcher().match("Vendeur", "fr", 15, 0.9, v, "CA")[:2] == (1, "Commis-vendeur")


def test_no_title_below_the_limit():
    v = JOBS[0].vectors[0] * 0.7
    assert matcher().match("Vendeur", "fr", 15, 0.9, v)
    assert matcher(fr=0.8).match("Vendeur", "fr", 15, 0.9, v) is None
    # an ad without a sure category has the stricter limit
    assert matcher().match("Vendeur", "fr", 15, 0.4, v) is None
    assert matcher().match("Vendeur", "fr", None, 0, v) is None


def test_unknown_language_category_or_empty_title():
    v = JOBS[0].vectors[0]
    assert matcher().match("Venditore", "it", 15, 0.9, v) is None
    assert matcher().match("Vendeur", "fr", 4, 0.9, v) is None
    assert matcher().match("", "fr", 15, 0.9, v)[0] == 1


def test_similar_labelled_ads_vote():
    titles = LanguageTitles(JOBS, EXAMPLES)

    def votes(title, skip=None):
        core, full = titles.by_word.transform([core_title(title)]), titles.by_part.transform([full_title(title)])
        return titles._votes(core, full, 15, skip)

    share, closest, no_job, _ = votes("Aide de rayon H/F")
    assert share.argmax() == 0 and closest[0] > closest[1] and no_job < 0.1
    # an ad in training must not vote for itself
    assert votes("Aide de rayon", skip=0)[0].argmax() == 1

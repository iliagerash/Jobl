import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from app.services.categorizer import WORDS_FROM_TEXT, LanguageCategorizer, ad_parts

ADS = [("Krankenpfleger", "Pflege im Krankenhaus"), ("Altenpflegerin", "Pflege im Heim"), ("Lkw-Fahrer", "Transport und Lieferung"), ("Kraftfahrer", "Fahren im Transport"), ("Koch", "Kochen im Restaurant"), ("Beikoch", "Restaurant und Kochen")]
CATEGORIES = [9, 9, 8, 8, 14, 14]


def artifact() -> dict:
    parts = [ad_parts(*a) for a in ADS]
    features = [("title", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), 1.5), ("words", TfidfVectorizer(), 1.0)]
    x = np.hstack([v.fit_transform([p[n] for p in parts]).toarray() * w for n, v, w in features])
    m = LinearSVC().fit(x, CATEGORIES)
    # As trained by scripts/train_categorizer.py, where the weight is part of the features.
    return {"features": features, "coef": m.coef_.T, "intercept": m.intercept_, "classes": m.classes_, "temperature": 2.0,
            "calibration": (np.array([0.4, 0.9]), np.array([0.3, 0.95])), "expected": m.decision_function(x)}  # fmt: skip


def test_scores_are_those_of_the_trained_model():
    a = artifact()
    np.testing.assert_allclose(LanguageCategorizer(a).scores(ADS), a["expected"], rtol=1e-6)


def test_predicts_compounds_and_survives_saving(tmp_path):
    path = tmp_path / "de.pkl"
    path.write_bytes(pickle.dumps(artifact()))
    answers = LanguageCategorizer.load(str(path)).predict_many([("Kinderkrankenpfleger", ""), ("Berufskraftfahrer", "Transport")])
    assert [c for c, _ in answers] == [9, 8]
    assert all(0.3 <= confidence <= 0.95 for _, confidence in answers)


def test_only_the_start_of_the_text_counts():
    c = LanguageCategorizer(artifact())
    text = "Pflege " + "x" * WORDS_FROM_TEXT
    assert c.predict_many([("Helfer", text)]) == c.predict_many([("Helfer", text + " Restaurant Kochen Transport")])

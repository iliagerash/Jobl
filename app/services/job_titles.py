"""The job title of an ad: picks one from the reviewed list (job_titles) by the ad's own title (DEV_PLAN.md D12).

Trained by scripts/train_job_titles.py. A title is only given when the score is above the language's limit, which is set
so that about 95 of 100 titles are right. An ad without a sure category is compared with the whole list.
"""

import logging
import re
import unicodedata
from typing import Any, NamedTuple

import numpy as np

from app.services.categorizer import SURE_CATEGORY
from app.services.model_file import load_model

logger = logging.getLogger("jobl.api.job_titles")

WHOLE_LIST = "whole list"

# Said in ad titles, but not part of the job's name
_JUNK = re.compile(
    r"\b(cdi|cdd|stage|alternance|alternant|interim|temps plein|temps partiel|full[- ]?time|part[- ]?time|permanent|temporary"
    r"|casual|contract|remote|hybrid|h/f/x|f/h/x|h/f|f/h|m/f|f/m|m/w/d|w/m/d|m/w|w/m|gn|all genders|teilzeit|vollzeit|minijob"
    r"|quereinsteiger|urgente?|se busca|se solicita|se necesita|ζητειται|ζητουνται|κεντρικα|senior|junior|sr|jr|ii|iii|iv|i)\b\.?"
)
_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_BOTH_GENDERS = re.compile(
    r"(\w)[*:_/·]-?(in|innen|frau|r|e|a|o|as|os|euse|trice|ere|ère|ière|iere|ne|se|ive|te|ice|η|τρια|ια)\b", re.I
)
_REST = re.compile(
    r"\s+[-–—|@]\s*|\s*[|,;:]\s*|\s[-–]|\s+(?:in|at|à|a|en|bei|for|pour|para|σε|για|στην?|στο)\s+(?=\w+\s*$)"
)
_WORD = re.compile(r"[\w+#.&']+")

# Words that say the level or kind of a job, folded. The ad and the job's title should agree on them.
_LEVELS = [
    re.compile(r"\b(?:" + words + r")\b")
    for words in (
        r"assistan\w*|assistent\w*|assistenz|asistente|auxiliar|ayudante|aide|adjoint\w*|βοηθ\w*|deputy|stellv\w*|subgerente"
        r"|helper|hilfs\w*|\w*helfer\w*|\w*hilfe",
        r"manager\w*|\w*leiter\w*|\w*leitung|gerente\w*|jef[ea]|responsable|gestionnaire|directeur|directrice|director\w*"
        r"|direktor\w*|head|chief|chef\w*|υπευθυν\w*|διευθυντ\w*|προισταμεν\w*|vice|vp|president\w*|encargad\w*",
        r"lead|leader|teamlead|supervisor\w*|superviseu\w*|coordinat\w*|coordonnat\w*|coordinad\w*|koordinator\w*|συντονιστ\w*"
        r"|επικεφαλης|επιβλεπ\w*|foreman|contremaitre|vorarbeiter\w*|teamleiter\w*|lider",
        r"ausbildung|auszubildende\w*|azubi|trainee\w*|apprenti\w*|apprentice\w*|alternan\w*|stage|stagiaire|praktik\w*"
        r"|practicante\w*|pasante\w*|becari\w*|intern|internship|werkstudent\w*|ασκουμεν\w*|πρακτικη|aprendiz|student\w*|lehre|duales",
        r"engineer\w*|\w*ingenieur\w*|ingenier\w*|μηχανικ\w*",
        r"techni\w*|tecnic\w*|τεχνικ\w*|\w*techniker\w*",
        r"analyst\w*|analista\w*|αναλυτ\w*",
    )
]


def fold(text: str) -> str:
    """Lower case, no accents, single spaces."""
    text = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def words(text: str) -> str:
    return " ".join(_WORD.findall(text.replace("-", " ").replace("/", " ")))


def core_title(title: str) -> str:
    """The job's name in an ad's title: no brackets, gender endings, contract words, places or additions."""
    t = _BOTH_GENDERS.sub(r"\1", _BRACKETS.sub(" ", title))
    t = _JUNK.sub(" ", fold(t))
    t = _REST.split(t.strip(" -–—|/,.:*!¡"))[0]
    return words(re.sub(r"[^\w\s&/'+#.-]", " ", t))


def full_title(title: str) -> str:
    return words(fold(re.sub(r"[()/*:_|,-]", " ", title)))


def levels(folded: str) -> np.ndarray:
    return np.array([bool(p.search(folded)) for p in _LEVELS], dtype=float)


def vector_text(title: str, language: str) -> str:
    """What the bi-encoder reads, for ads and for the list's titles."""
    return f"[lang={language}][country=XX][type=job] {title}"


class JobTitle(NamedTuple):
    title_id: int
    title: str
    confidence: float


class Job(NamedTuple):
    """One job of the list in one language."""

    title_id: int
    category_id: int
    title: str
    title_by_country: dict[str, str]
    names: list[str]  # the title, its feminine and all other names
    english_names: list[str]  # ads in other languages often use them
    main_names: list[str]  # the reviewed titles, for the level
    vectors: np.ndarray
    english_vectors: np.ndarray
    ads: int  # how many labelled ads had one of its names


class Example(NamedTuple):
    """An ad title with the jobs that are right for it, none if the list has no fitting one."""

    title: str
    category_id: int
    title_ids: list[int]


NEIGHBOURS = 15  # how many of the most similar examples vote


class LanguageTitles:
    """The list in one language, ready to be compared with ads."""

    def __init__(self, jobs: list[Job], examples: list[Example]) -> None:
        from scipy.sparse import csr_matrix
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.title_id = np.array([j.title_id for j in jobs])
        self.category = np.array([j.category_id for j in jobs])
        self.title = [j.title for j in jobs]
        self.title_by_country = [j.title_by_country for j in jobs]
        self.names, self.first = self._flat([j.names for j in jobs])
        self.english, self.english_first = self._flat([j.english_names or j.names for j in jobs])
        self.count = np.diff(np.r_[self.first, len(self.names)])
        self.log_ads = np.log1p([j.ads for j in jobs])
        self.levels = np.array([levels(" ; ".join(fold(n) for n in j.main_names)) for j in jobs])
        self.vectors, self.vector_first = self._stack([j.vectors for j in jobs])
        self.english_vectors, self.english_vector_first = self._stack([j.english_vectors for j in jobs])

        both = self.names + self.english
        self.by_word = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
        cores = [core_title(e.title) for e in examples]
        self.by_word.fit(both + cores)
        self.by_part = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, dtype=np.float32).fit(both)
        self.word_names, self.word_english = self.by_word.transform(self.names).T.tocsr(), self.by_word.transform(self.english).T.tocsr()
        self.part_names, self.part_english = self.by_part.transform(self.names).T.tocsr(), self.by_part.transform(self.english).T.tocsr()

        self.example_category = np.array([e.category_id for e in examples])
        self.example_words = self.by_word.transform(cores or [""]).T.tocsr()
        self.example_parts = self.by_part.transform([full_title(e.title) for e in examples] or [""]).T.tocsr()
        at = {t: i for i, t in enumerate(self.title_id)}
        pairs = [(n, at[t]) for n, e in enumerate(examples) for t in e.title_ids if t in at]
        self.example_jobs = csr_matrix(
            (np.ones(len(pairs), dtype=np.float32), tuple(np.array(pairs, dtype=int).reshape(-1, 2).T)), shape=(max(1, len(examples)), len(jobs))
        )

    @staticmethod
    def _flat(lists: list[list[str]]) -> tuple[list[str], np.ndarray]:
        cleaned = [sorted({words(fold(n)) for n in names} - {""}) for names in lists]
        return [n for names in cleaned for n in names], np.cumsum([0] + [len(n) for n in cleaned[:-1]])

    @staticmethod
    def _stack(vectors: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return np.vstack(vectors).astype(np.float32), np.cumsum([0] + [len(v) for v in vectors[:-1]])

    def _votes(self, core_words, full_parts, category: int | None, skip: int | None) -> tuple[np.ndarray, np.ndarray, float, float]:
        """What the most similar examples say, per job: share of the votes and the closest example; and for all: votes for no job."""
        jobs = len(self.title_id)
        if not len(self.example_category):
            return np.zeros(jobs), np.zeros(jobs), 0.0, 0.0
        similar = ((core_words @ self.example_words).toarray()[0] + (full_parts @ self.example_parts).toarray()[0]) / 2
        if category is not None:
            similar[self.example_category != category] = 0
        if skip is not None:
            similar[skip] = 0
        closest = np.argpartition(-similar, min(NEIGHBOURS, len(similar) - 1))[:NEIGHBOURS]
        weight = similar[closest] ** 3
        total = weight.sum() + 1e-6
        right = self.example_jobs[closest].toarray()
        return weight @ right / total, (similar[closest, None] * right).max(0), float(weight[right.sum(1) == 0].sum() / total), float(similar.max())

    def features(
        self, title: str, category: int | None, vector: np.ndarray, skip: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The jobs an ad is compared with (positions in the list) and one row of numbers for each. skip: the example that is this ad."""
        rows = np.flatnonzero(self.category == category) if category is not None else np.arange(len(self.title_id))
        if not len(rows):
            return rows, np.zeros((0, 0))
        core, full = core_title(title), full_title(title)
        padded = f" {full} "
        ad_levels = levels(full)

        def best(values: np.ndarray, first: np.ndarray) -> np.ndarray:
            return np.maximum.reduceat(values, first)[rows]

        def exact(names: list[str]) -> np.ndarray:
            return np.array([n == core or n == full for n in names], dtype=float)

        def contained(names: list[str]) -> np.ndarray:
            return np.array([len(n) if f" {n} " in padded else 0 for n in names], dtype=float)

        starts = np.array([len(n) if core == n or core.startswith(n + " ") else 0 for n in self.names], dtype=float)
        core_words, full_words = self.by_word.transform([core]), self.by_word.transform([full])
        core_parts, full_parts = self.by_part.transform([core]), self.by_part.transform([full])
        inside = best(contained(self.names), self.first)
        votes, closest, no_job, closest_any = self._votes(core_words, full_parts, category, skip)
        n = np.ones(len(rows))
        compared = [
            best(self.vectors @ vector, self.vector_first),
            best((core_parts @ self.part_names).toarray()[0], self.first),
            best((full_parts @ self.part_names).toarray()[0], self.first),
            best(exact(self.names), self.first),
            inside / max(1, len(full)),
            best(starts, self.first) / max(1, len(core)),
            best((core_parts @ self.part_english).toarray()[0], self.english_first),
            best(contained(self.english), self.english_first) / max(1, len(full)),
            best((core_words @ self.word_names).toarray()[0], self.first),
            best((core_words @ self.word_english).toarray()[0], self.english_first),
            best((full_words @ self.word_names).toarray()[0], self.first),
            best(self.english_vectors @ vector, self.english_vector_first),
            votes[rows],
            closest[rows],
        ]
        plain = [
            best(exact(self.english), self.english_first),
            inside,
            n * len(core),
            n * no_job,
            n * closest_any,
            self.log_ads[rows],
            self.count[rows].astype(float),
            n * ad_levels.sum(),
        ]
        x = np.column_stack(compared + [_lead(c) for c in compared] + plain + [ad_levels - self.levels[rows]])
        return rows, x


def _lead(values: np.ndarray) -> np.ndarray:
    """How far each value is ahead of the best of the others."""
    if len(values) < 2:
        return values.copy()
    second, top = np.partition(values, -2)[-2:]
    return values - np.where(values == top, second, top)


class JobTitleMatcher:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self.artifact = artifact
        self.languages: dict[str, LanguageTitles] = artifact["languages"]
        self._models = artifact["models"]
        self._limits: dict[str, float] = artifact["limits"]

    @classmethod
    def load(cls, path: str) -> "JobTitleMatcher":
        matcher = cls(load_model(path))
        logger.info("job titles loaded from %s", path)
        return matcher

    def best(self, title: str, language: str, category: int | None, confidence: float, vector: Any) -> tuple[int, float] | None:
        """The closest job (its position in the language's list) and its score, whatever the score."""
        if category is not None and confidence < SURE_CATEGORY:
            category = None
        rows, x = self.languages[language].features(title, category, np.asarray(vector, dtype=np.float32))
        if not len(rows):
            return None
        score = mean_score(self._models, x)
        i = int(score.argmax())
        return int(rows[i]), float(score[i])

    def match(
        self, title: str, language: str, category: int | None, confidence: float, vector: Any, country: str | None = None
    ) -> JobTitle | None:
        """The ad's job title, or None when no title is sure enough."""
        if language not in self.languages:
            return None
        found = self.best(title, language, category, confidence, vector)
        if not found:
            return None
        row, score = found
        limit = self._limits[language]
        if category is None or confidence < SURE_CATEGORY:
            limit = max(limit, self._limits[WHOLE_LIST])
        if score < limit:
            return None
        titles = self.languages[language]
        return JobTitle(int(titles.title_id[row]), titles.title_by_country[row].get(country or "", titles.title[row]), score)


def mean_score(models: list[Any], x: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)

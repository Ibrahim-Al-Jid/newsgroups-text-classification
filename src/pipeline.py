"""20 Newsgroups topic classification with TF-IDF linear models and an explicit leakage check."""
from __future__ import annotations

import re

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

CLEAN = ("headers", "footers", "quotes")


def load(subset: str, clean: bool = True, data_home: str = "data/raw"):
    """Official by-date split: 'train' = 11,314 posts, 'test' = 7,532 later posts.

    clean=True strips headers, signatures and quoted replies, which otherwise identify the newsgroup
    (e-mail domains, 'Organization:' lines) without saying anything about the topic.
    """
    d = fetch_20newsgroups(subset=subset, remove=CLEAN if clean else (), data_home=data_home)
    return d.data, d.target, list(d.target_names)


def tfidf_word(**kw) -> TfidfVectorizer:
    params = dict(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2), strip_accents="unicode")
    params.update(kw)
    return TfidfVectorizer(**params)


def tfidf_word_char() -> FeatureUnion:
    return FeatureUnion([
        ("word", tfidf_word()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=300_000)),
    ])


def make_models(seed: int = 0) -> dict:
    return {
        "Complement Naive Bayes": Pipeline([("tfidf", tfidf_word(ngram_range=(1, 1))), ("clf", ComplementNB(alpha=0.3))]),
        "Logistic Regression": Pipeline([("tfidf", tfidf_word()), ("clf", LogisticRegression(C=20, max_iter=300, random_state=seed))]),
        "Linear SVM (word)": Pipeline([("tfidf", tfidf_word()), ("clf", LinearSVC(C=0.5, random_state=seed))]),
        "Linear SVM (word + char)": Pipeline([("tfidf", tfidf_word_char()), ("clf", LinearSVC(C=0.5, random_state=seed))]),
    }


def top_terms(model: Pipeline, class_names: list[str], k: int = 8) -> dict[str, list[str]]:
    """Highest-weight words per class for a fitted word-level linear model."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    terms = np.array(vec.get_feature_names_out())
    return {c: terms[np.argsort(clf.coef_[i])[::-1][:k]].tolist() for i, c in enumerate(class_names)}


_HEADER_RE = re.compile(r"^(From|Subject|Organization|Lines|Reply-To|NNTP-Posting-Host|Path|Xref|Message-ID):", re.I | re.M)


def count_header_lines(texts) -> int:
    """How many documents still expose message headers. Should be ~0 after cleaning."""
    return sum(1 for t in texts if _HEADER_RE.search(t))


def confused_pairs(y_true, y_pred, names, n: int = 6):
    """The n most frequent (true, predicted) mistakes."""
    from collections import Counter
    c = Counter((names[a], names[b]) for a, b in zip(y_true, y_pred) if a != b)
    return [{"true": a, "predicted": b, "count": k} for (a, b), k in c.most_common(n)]

import numpy as np
from sklearn.pipeline import Pipeline

from src.pipeline import confused_pairs, count_header_lines, make_models, top_terms

DOCS = ["the pitcher threw a fast ball", "baseball game and the pitcher", "the engine needs new oil", "car engine oil change",
        "pitcher strikes out the batter", "replace the car engine"] * 5
Y = np.array([0, 0, 1, 1, 0, 1] * 5)


def test_all_models_fit_and_predict():
    for name, m in make_models().items():
        assert isinstance(m, Pipeline)
        m.fit(DOCS, Y)
        assert set(m.predict(["pitcher baseball", "car engine"])) <= {0, 1}, name


def test_vectoriser_is_fitted_on_training_text_only():
    m = make_models()["Linear SVM (word)"]
    m.fit(DOCS, Y)
    vocab = m.named_steps["tfidf"].vocabulary_
    assert "zebra" not in vocab
    assert m.predict(["zebra zebra zebra"]).shape == (1,)  # unseen words must not crash


def test_top_terms_point_to_the_right_topic():
    docs = ["pitcher batter baseball inning", "baseball pitcher homerun", "engine oil car brake", "car engine brake pad",
            "orbit rocket launch shuttle", "rocket orbit satellite launch"] * 4
    y = np.array([0, 0, 1, 1, 2, 2] * 4)
    m = make_models()["Logistic Regression"]
    m.set_params(tfidf__min_df=1, tfidf__max_df=1.0)
    m.fit(docs, y)
    t = top_terms(m, ["baseball", "cars", "space"], k=4)
    assert "pitcher" in t["baseball"] and "engine" in t["cars"] and "rocket" in t["space"]


def test_header_counter():
    assert count_header_lines(["From: a@b.c\nhello", "plain text"]) == 1


def test_confused_pairs():
    r = confused_pairs([0, 0, 1], [1, 1, 0], ["a", "b"])
    assert r[0] == {"true": "a", "predicted": "b", "count": 2}

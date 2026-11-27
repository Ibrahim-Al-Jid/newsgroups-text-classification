"""Regenerate results/. The test set is scored once, for the models chosen from cross-validation."""
import json
import time
import warnings

import matplotlib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.pipeline import (confused_pairs, count_header_lines, load, make_models, tfidf_word, top_terms)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
Xtr, ytr, names = load("train")
Xte, yte, _ = load("test")
res = {"n_train": len(Xtr), "n_test": len(Xte), "n_classes": len(names),
       "docs_with_headers_after_cleaning": count_header_lines(Xtr),
       "empty_docs_train": int(sum(1 for t in Xtr if not t.strip()))}

# 1. cross-validation on the training split only
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = make_models()
cvres = {}
for n, m in models.items():
    t = time.time()
    s = cross_val_score(m, Xtr, ytr, cv=cv, scoring="f1_macro")
    cvres[n] = {"cv_macro_f1_mean": float(s.mean()), "cv_macro_f1_std": float(s.std()), "seconds": round(time.time() - t, 1)}
res["cross_validation"] = cvres

# 2. test set, scored once per model
base = DummyClassifier(strategy="prior").fit(Xtr, ytr)
test = {"Dummy (prior)": {"accuracy": accuracy_score(yte, base.predict(Xte)),
                          "macro_f1": f1_score(yte, base.predict(Xte), average="macro")}}
fitted = {}
for n, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    fitted[n] = (m, p)
    test[n] = {"accuracy": accuracy_score(yte, p), "macro_f1": f1_score(yte, p, average="macro")}
res["test"] = test

best = max(cvres, key=lambda k: cvres[k]["cv_macro_f1_mean"])
res["selected_by_cv"] = best
m, p = fitted[best]
rep = classification_report(yte, p, target_names=names, output_dict=True)
res["per_class_f1"] = {c: round(rep[c]["f1-score"], 3) for c in names}
res["confused_pairs"] = confused_pairs(yte, p, names, 8)
lin = fitted["Logistic Regression"][0]
res["top_terms_logreg"] = top_terms(lin, names, 8)

# 3. the leakage check: same model, same split, but headers/footers/quotes left in
Xtr_raw, _, _ = load("train", clean=False)
Xte_raw, _, _ = load("test", clean=False)
raw = make_models()["Linear SVM (word)"].fit(Xtr_raw, ytr)
res["leakage_check"] = {"linear_svm_word_uncleaned_accuracy": accuracy_score(yte, raw.predict(Xte_raw)),
                        "linear_svm_word_cleaned_accuracy": test["Linear SVM (word)"]["accuracy"],
                        "docs_with_headers_uncleaned": count_header_lines(Xtr_raw)}

# 4. how much data does it need? learning curve on the selected model family (word SVM)
lc = {}
rng = np.random.default_rng(0)
for frac in (0.1, 0.25, 0.5, 1.0):
    idx = rng.choice(len(Xtr), int(len(Xtr) * frac), replace=False)
    mm = make_models()["Linear SVM (word)"].fit([Xtr[i] for i in idx], ytr[idx])
    lc[str(frac)] = accuracy_score(yte, mm.predict(Xte))
res["learning_curve_accuracy_word_svm"] = lc

json.dump(res, open("results/metrics.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay.from_predictions(yte, p, display_labels=names, xticks_rotation=90, ax=ax, colorbar=False,
                                        normalize="true", values_format=".1f", include_values=False)
ax.set_title(f"{best}: normalised confusion matrix (test)")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=110)
print(json.dumps({k: v for k, v in res.items() if k not in ("top_terms_logreg",)}, indent=1))

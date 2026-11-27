# Changelog

**English** | [العربية](CHANGELOG.ar.md)

## 2026-11-27, first release

- Five models on the 20 Newsgroups by-date split, chosen by 5-fold cross-validation, test set scored once.
- Linear SVM on word and character n-grams selected: 71.9% accuracy, 0.706 macro-F1.
- Leakage check: the same model with headers left in scores 86.2%, so the reported results use cleaned posts.
- Error analysis by class and by confused pair, top terms per class, learning curve.
- English and Arabic README and changelog, five tests, MIT licence.

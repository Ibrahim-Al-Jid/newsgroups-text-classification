# Newsgroups Text Classification

**English** | [العربية](README.ar.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Classify Usenet posts into 20 topics with TF-IDF and linear models, and measure how much of the usual "90% accuracy" on this dataset comes from the topic and how much comes from message headers that give the answer away.

![Confusion matrix](results/confusion_matrix.png)

## At a glance

| Item | Value |
| --- | --- |
| Task | Multi-class text classification (20 classes) |
| Data | 20 Newsgroups, official by-date split: 11,314 train posts, 7,532 later test posts |
| Cleaning | Headers, signatures and quoted replies removed |
| Models | Dummy, Complement Naive Bayes, Logistic Regression, Linear SVM on words, Linear SVM on words + characters |
| Selected by cross-validation | Linear SVM, word + character n-grams |
| Test accuracy / macro-F1 | 71.9% / 0.706 (chance 5.3%) |
| Same model with headers left in | 86.2% accuracy, which is not a real topic score |
| Licence | MIT |

## Results

Test set: 7,532 posts written after the training posts. It was scored once for each model, after the models were chosen by 5-fold cross-validation on the training posts.

| Model | CV macro-F1 (train, 5-fold) | Test accuracy | Test macro-F1 |
| --- | --- | --- | --- |
| Dummy (class prior) | n/a | 5.3% | 0.005 |
| Complement Naive Bayes | 0.755 | 71.4% | 0.696 |
| Logistic Regression | 0.742 | 68.8% | 0.676 |
| Linear SVM (words) | 0.750 | 70.2% | 0.686 |
| **Linear SVM (words + characters)** | **0.768** | **71.9%** | **0.706** |

What the numbers say:

- Every model is far above chance, and the ranking from cross-validation holds on the test set. Adding character n-grams is worth about 1.7 accuracy points over words alone.
- Complement Naive Bayes is within 0.5 points of the best model and trains in seconds. For a quick baseline it is hard to beat. The best model took about 25 times longer to cross-validate (188 s against 7 s).
- Cross-validation scores (about 0.77) are higher than test scores (about 0.71). The test posts are later in time than the training posts, so topics and wording drift. A random split flatters the model, a by-date split does not.

### Where it fails

The model confuses topics that share vocabulary, which is what a human reader would also find hard. Top mistakes on the test set:

| True topic | Predicted as | Posts |
| --- | --- | --- |
| talk.politics.misc | talk.politics.guns | 89 |
| talk.religion.misc | soc.religion.christian | 63 |
| alt.atheism | soc.religion.christian | 51 |
| comp.windows.x | comp.graphics | 45 |
| talk.religion.misc | alt.atheism | 42 |
| comp.sys.ibm.pc.hardware | comp.os.ms-windows.misc | 35 |

Per-class F1 ranges from 0.90 (rec.sport.hockey) to 0.36 (talk.religion.misc) and 0.52 (talk.politics.misc). The weakest classes are the catch-all "misc" groups, whose posts overlap with their neighbours.

### The leakage check

The same Linear SVM (words) trained on the uncleaned posts reaches **86.2%** test accuracy instead of 70.2%. Headers carry e-mail domains, newsreader names and `Organization:` lines that identify the group but say nothing about the topic. A model that scores 86% here has learned who posts where, not what they write about. The cleaned setup is the one reported everywhere else in this repository.

### What the model learned

Top logistic-regression words per class are sensible, for example `graphics, image, 3d, pov` for comp.graphics, `motif, widget, x11r5, xterm` for comp.windows.x and `mac, apple, quadra, powerbook` for comp.sys.mac.hardware. The full list is in `results/metrics.json`.

### How much data it needs

Linear SVM (words), test accuracy by share of the training posts used: 10% gives 55.0%, 25% gives 64.4%, 50% gives 67.2%, 100% gives 70.2%. The curve is still rising, so more labelled text would help.

## Method

1. Use the official by-date split. No test post is seen before the final scoring.
2. Remove headers, footers and quoted replies. Check how many documents still expose a header line: 108 of 11,314 do, because some posts quote or discuss message headers in the body. These are left in.
3. Fit the vectoriser inside a scikit-learn `Pipeline`, so IDF statistics come from training folds only. A test checks that unseen words do not crash prediction.
4. Compare models by 5-fold stratified cross-validation on the training posts using macro-F1, so every class counts equally.
5. Score the test set once, report accuracy and macro-F1, and inspect errors by class and by pair.

## Limits

- 300 training posts are empty after cleaning. They stay in the data, carry nothing to learn from, and cost a little accuracy.
- Hyperparameters (C, n-gram ranges) were set by hand, not searched.
- Bag-of-words ignores word order. A transformer would likely score higher; this project shows what a fast, transparent linear model can do and where its ceiling is.
- Newsgroups from 1993 do not represent today's text.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q          # 5 tests
python run.py                # about 12 minutes on one CPU core, needs about 2 GB of RAM
```

The data is downloaded by scikit-learn (`fetch_20newsgroups`) on the first run. Most of the time goes to cross-validating Logistic Regression and the word + character model.

## Layout

```
src/pipeline.py        loading, vectorisers, models, top terms, error pairs
tests/                 model, vocabulary and helper tests
run.py                 regenerates every number in results/
results/metrics.json   all reported numbers
```

Released under the [MIT License](LICENSE). Part of the [Machine Learning Portfolio](https://github.com/Ibrahim-Al-Jid/Machine-Learning-Portfolio).

# Chapter 5 — Imbalanced Data: Sampling & SMOTE

The panic email arrives every hackathon season: *"My model just predicts ones — what do I do?!"* Machine-learning models are pattern machines, and rare patterns get ignored: with 90% zeros, a do-nothing model is 90% "accurate." This chapter is the toolkit for **class imbalance**: **undersampling** the majority, **oversampling** the minority, and **SMOTE** — synthesizing new minority-class rows in the gaps of X space. Plus the professional discipline around all of them: hold out untouched data with the *original* distribution, or you'll over-promise a model that collapses in production.

## 5.1 Introduction to undersampling

Vocabulary first: think **minority class** and **majority class**, not "the ones" and "the zeros" — either label can be rare. **Random undersampling** keeps *all* of the minority rows and randomly samples (without replacement) an equal number from the majority — 1,000 and 1,000 from a 1,000/9,000 split. The prize is a **balanced sample**, where plain **accuracy is finally a fair metric** (precision/recall/F1 already account for imbalance; accuracy never does). And a business reality check: nobody expects 95% accuracy — *"80-20 runs the world"* — a 70%-accurate model with a compelling story beats random guessing and wins.

Hands-on with a loan-approval data set (614 rows, mixed categorical/numeric, mildly dirty — drop the 20 incomplete rows and the useless `Loan_ID`): `value_counts()` (or `collections.Counter`) shows 332 Y / 148 N. By hand: `ndf` = all 148 N rows; sample **`ndf.shape[0]`** rows (never hard-code the 148 — shapes change) from the Y rows without replacement; append with `axis=0` → a balanced 296-row frame. Consider parking the unused majority rows as a reality-check test set.

## 5.2 Undersampling with imblearn (and the holdout discipline)

The trade-off: undersampling **throws information away** — 8,000 discarded majority rows are patterns your model never sees. So don't do it once: repeat with different random draws and watch whether the chosen variables and performance stay stable. The library: **imbalanced-learn** (`imblearn`) — `from imblearn.under_sampling import RandomUnderSampler`; `undersample.fit_resample(X, y)` (note **fit_resample**, not fit_transform; the index gets rewritten, so do index-based work first). Sampling strategies beyond "majority" let you target 60/40 or other mixes.

The checklist that protects your credibility: (1) dummy/label-encode categoricals first; (2) **set aside a chunk with the original class distribution before any sampling**; (3) sample, split, fit, evaluate on test *and* on that untouched holdout. If the balanced sample says 75% but the real-distribution holdout says 62%, **report the uncertainty** — never over-promise.

## 5.3 Oversampling the minority class

The mirror image: **replicate** minority rows (sampling **with replacement** — without it you can't draw 332 from 148) until classes match. No information discarded, no noise introduced — just duplicate copies bolstering the signal. Costs: the data set **grows** (1M rows → 2M — dimensionality can bite), and if the minority class is tiny, photocopying the same few rows won't create a meaningful model — go find more minority data. By hand it's the same `.sample(ydf.shape[0], replace=True)` trick; with imblearn it's `RandomOverSampler(sampling_strategy="minority")` → `fit_resample(X, y)`.

The workflow to internalize (it applies to *all* sampling): clean → **hold out 10–15% untouched** → sample the rest → split → fit → evaluate on test *and* holdout → and **repeat 10–30 times** to show the distribution of results (is it 75% every time, or 50 sometimes and 90 others?). Report min/max and quantiles so stakeholders trust the number.

## 5.4 SMOTE theory: synthetic rows in the gaps

**SMOTE** — Synthetic Minority Oversampling Technique — doesn't photocopy; it **invents plausible rows in the gaps of X space**. The picture: a sparse minority point-cloud where you're *pretty sure* more observations should exist — SMOTE fills it in. The algorithm (from the original paper's pseudocode): pick a minority row (**home**); find its **k nearest neighbors** (k=5; distance math means **scale your features** and use **numeric features only**); randomly pick one (**neighbor**); compute the row difference (**diff**); draw a random **gap** ∈ (0,1); the synthetic row = **home + gap·diff** — a new point 60% of the way (say) along the line between two real points, labeled by the neighborhood's majority vote. Repeat until balanced. Worked by hand on three housing features: neighbors 186/188/185/183/269 of row 0 all *look like* row 0 — the synthetic row is a believable minority observation that simply hadn't been collected.

The signature artifact: SMOTE **draws along lines between points** — it can interpolate the segments but can never fill the interior of the diamond. You'll recognize SMOTE'd data by those linear streaks (and by absurdly many significant figures in the synthetic rows).

## 5.5 SMOTE in practice: does it help?

The honest experiment. Housing data recoded to classes (314/175), reduced to two features so we can *see* the synthesis; **split first, SMOTE only the training partition** — in production there's no SMOTE'd data, so test (and the untouched holdout) must reflect reality. `SMOTE().fit_resample(X_train, y_train)` balances 255/255; the scatter shows the telltale linear fill-ins. Then a constrained decision tree, before and after: train metrics tick up (96 → 97), **test is a mixed bag** — some cells better, some worse. Sometimes SMOTE helps, sometimes it doesn't; then you tune — bump `k_neighbors` from 5 to 9 and the test F1s improve (85/81/85). "That's the art of modeling": a grid search, time, and patience. And don't put all your eggs in one F1 basket — the business problem decides.

## 5.6 SMOTE-NC for mixed data (and the API tour)

`from imblearn.over_sampling import SMOTE` — set a `random_state` for reproducible synthetic rows; `sampling_strategy="auto"` (= "not majority" — you bolster where data is *rare*, never where it's plentiful); **odd k** (even k forces tie-breaking coin flips). The `make_classification` demo (10,000 rows, 99:1) shows the before/after beautifully — including the can't-fill-the-diamond artifact. For data with **categorical + continuous features**, plain SMOTE's distance math breaks — use **SMOTENC**, which needs the *integer positions* of the categorical columns: build the list programmatically with `df.select_dtypes(...)` → `df.columns.get_indexer(cols)` (rather than eyeballing which columns are categorical — "3+" dependents *is* categorical, trust the dtypes). imblearn has ~100 SMOTE variants (SVM-SMOTE and friends) — browse the docs and experiment.

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **Undersampling** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0a_Undersampling.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0a_Undersampling.ipynb)
- **Oversampling** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0b_Oversampling.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0b_Oversampling.ipynb)
- **SMOTE (numeric features only)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0c_SMOTE%20%28numeric%20features%20only%29.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0c_SMOTE%20%28numeric%20features%20only%29.ipynb)
- **SMOTENC (numeric + categorical)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0d_SMOTE%20%28numeric%20and%20categorical%20features%29.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0d_SMOTE%20%28numeric%20and%20categorical%20features%29.ipynb)
- **SMOTE with ML implementation** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0e_SMOTE%20with%20ML%20implementation.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/0e_SMOTE%20with%20ML%20implementation.ipynb)

*Exercises, assignments & extras:*

- **Optional — SMOGN for regression** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/2_SMOGN_optional.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%201_%20CV%2C%20Balanced%20Sampling%20and%20Tuning/2_SMOGN_optional.ipynb)
- **Class exercise — imbalanced data (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Imbalanced%20Data/Hybrid_ImbalancedData_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Imbalanced%20Data/Hybrid_ImbalancedData_blank.ipynb)
- **Class exercise — TSFresh time-series features** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Imbalanced%20Data/Hybrid_TSFresh.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Imbalanced%20Data/Hybrid_TSFresh.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} Introduction to undersampling
:class: note dropdown
- Think **minority/majority class** — either label can be the rare one.
- Random undersampling: keep all minority rows, sample the majority **without replacement** to match — a **balanced sample** makes accuracy a fair metric.
- "80-20 runs the world": a 70%-accurate model with a story beats chasing 95%.
- By hand: subset classes, `.sample(ndf.shape[0])` (never hard-code counts), append with `axis=0`.
:::

:::{admonition} Implementation of undersampling with imblearn
:class: note dropdown
- Cost of undersampling: **thrown-away information** — repeat with different draws to check stability.
- `RandomUnderSampler(...)` → **`fit_resample(X, y)`** (index gets rewritten).
- **Hold out an untouched chunk with the original distribution** before any sampling.
- Balanced-sample 75% vs holdout 62%? **Report the uncertainty** — never over-promise.
:::

:::{admonition} Oversampling the minority class
:class: note dropdown
- Replicate minority rows **with replacement** until balanced — no data lost, none invented.
- Costs: data set size doubles-ish; photocopying a tiny minority class doesn't add signal.
- `RandomOverSampler(sampling_strategy="minority")` → `fit_resample`.
- Workflow: clean → holdout → sample → split → fit → evaluate on test **and** holdout → **repeat 10–30×**, report the distribution.
:::

:::{admonition} Introduction to SMOTE theory
:class: note dropdown
- SMOTE **synthesizes** minority rows: home + gap·(neighbor − home), label by k-NN majority vote.
- Distance-based ⇒ **scale features**, **numeric only**, odd k.
- Fills the gaps where minority data *should* exist — bolstering signal without copying.
- Artifact: synthetic points lie **on lines between real points** (can't fill the diamond).
:::

:::{admonition} Implementation of SMOTE on an imbalanced dataset
:class: note dropdown
- **Split first; SMOTE only X_train/y_train** — production data isn't SMOTE'd.
- Train metrics improved; **test was a mixed bag** — sometimes SMOTE helps, sometimes not.
- Tune it: `k_neighbors` 5 → 9 lifted the test F1s — "the art of modeling."
- Visualize before/after (2 features or first 2 PCA components) for the business meeting.
:::

:::{admonition} Implementation of SMOTE and SMOTENC
:class: note dropdown
- `SMOTE(random_state=…, sampling_strategy="auto")` — bolster the rare, never the plentiful.
- **SMOTENC** handles categorical + continuous — pass the categorical **column indices** (build via `select_dtypes` + `get_indexer`).
- Spot synthetic rows by their excessive significant figures.
- imblearn ships ~100 SMOTE variants — browse and experiment.
:::

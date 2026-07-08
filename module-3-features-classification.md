# Chapter 3 — Feature Engineering & Classification

With the modeling framework in hand, we make it *richer* in two directions. First, **feature engineering** — expanding X with polynomial and interaction terms so models can find more nuanced patterns — and its mirror image, **dimension reduction** with PCA, which squeezes a bloated feature space back down. We referee the approaches in a head-to-head **model shootout**. Then the second kind of supervised learning: **classification** — logistic regression, the **confusion matrix**, precision/recall/F1 (plus Dr. Dave's trick for never mixing them up), and finally **cross-validation** strategies that keep you from presenting a lucky draw of data to your boss.

## 3.1 Feature engineering, dimension reduction & dummy variables

Two related ideas. **Feature engineering** *expands* X: raise features to powers (x², x³, √x) and multiply them together (**interaction terms** — x₁·x₂ pairwise, or deeper) so the model has more representations to fit on. **Dimension reduction** *shrinks* X: **PCA** keeps either a target percentage of variance (90/95/99%) or a fixed number of components — the model runs faster, at some cost in accuracy and interpretability.

Setup on **California Housing with the categorical column** (20,640 rows × 10): drop the few rows missing `total_bedrooms`, then handle `ocean_proximity` — models need numbers, so **`pd.get_dummies()`** turns the five categories into five mutually-exclusive 0/1 columns (int8). Concatenate them on (safe *here* because nothing was shuffled — when in doubt, **merge on a key** instead), then **drop the original categorical column** (it's now duplicative). 14 columns, all numeric, ready to split.

## 3.2 Polynomial & interaction terms

`from sklearn.preprocessing import PolynomialFeatures`. On a toy 3×2 array, `degree=2` produces: **1** (a bias column you can drop), a, b, a², a·b, b² — and `degree=3` adds a³, a²b, ab², b³ (work through 4 and 5: 16 = a²·... , 80 = a²b, 100 = ab²... — the cheat-sheet comments in the notebook map every column). **`interaction_only=True`** returns just 1, a, b, a·b — and then the degree stops mattering. Applied to the real X: 13 columns → **105 features** (104 after dropping the bias) — a ~10× expansion in one line, which might help the fit *or* might introduce artifacts the model overfits (patterns that don't generalize — only experimentation tells).

The elegant subtlety: polynomial features are computed **within each row** — no information crosses rows — so unlike scaling, you can safely `fit_transform` on all of X **before** splitting. No leakage. (Then split, and min-max scale the usual way: fit on train, transform test.)

## 3.3 Implementation of PCA

Picture three features as a 3-D **point cloud**: every house sits somewhere along the crime, tax, and pollution axes. PCA **re-projects the coordinate system** — threads a new axis through the direction of maximum information, then the next axis through the most *remaining* variance, and so on — letting you flatten 3-D to 2-D (or 104-D to 6-D) while keeping most of the information. Two flavors: **`PCA(n_components=0.95)`** keeps however many components explain 95% of variance (here: **6** — from 104!), or **`PCA(n_components=3)`** keeps exactly 3.

Properties worth knowing: components come **ordered by information** (`explained_variance_ratio_`: 44%, 22%, 16%… summing six ≈ 0.95); they're **orthogonal** (uncorrelated — nice for regression); keeping all 104 recovers 100% of the variance but defeats the point. When you have 1,000 predictors and 100 rows, you *must* shrink or you'll overfit with all those degrees of freedom. And it's a learned transformation on data — so **fit on X_train, transform X_test**.

## 3.4 Model shootout: plain vs poly vs PCA

Freeze the algorithm (linear regression), vary the data — three flavors, same train/test rows in each: **plain** (min-max scaled), **poly** (104 features), **PCA** (6 components). Results: plain, R² ≈ 0.64 train and test — consistent. Poly: 0.71 on train, then a **negative R² on test** — the classic overfitting read… *until you look closer*. PCA: 0.59/0.56 — within ~10% of the raw data using **6 columns instead of 104** (imagine 13,000 features shrunk to six: faster training, easier deployment).

The detective work is the best part: poly's test scatter looked like trash — but the y-axis ran to **10¹⁵**. *One* catastrophically mispredicted observation (a linear-regression artifact) wrecked R², RMSE, and the plot. Fix the axis limits (same limits on train and test — always) and the remaining points hug the 45° line: **poly didn't fail; one outlier did**. Practical morals: recode negative house-price predictions to zero; consider excluding the outlier and recomputing; a single observation can sink R² — that's the *art* over the science.

## 3.5 Classification error metrics

Classification predicts 0/1 (yes/no, survived/didn't). Everyone loves **accuracy** — correct ÷ total — and a "90% accurate" model sells itself in a meeting. But the deeper story lives in the **confusion matrix**: actual × predicted on a 2×2 grid — **true negatives** (top-left), **false positives** (top-right), **false negatives** (bottom-left), **true positives** (bottom-right). *Memorize this layout immediately.* Rearranging those four cells generates an endless family of metrics:
- **Precision** = TP / (TP + FP) — *when my model says "1", how often is it actually a 1?*
- **Recall** = TP / (TP + FN) — *of all the actual 1s, how many did I capture?*
- **F1** = the harmonic combination of both — a fairer single number than accuracy, especially with **imbalanced data** (a 90%-zeros data set gives a do-nothing model 90% accuracy; F1 and **balanced accuracy** expose it).

In scikit-learn: `confusion_matrix(y_true, y_pred)` (always actual, then predicted — same as every metric) and **`print(classification_report(...))`** for per-class precision/recall/F1 with support. First look: is the data **on the diagonal**? Off-diagonal-heavy or uniform cells = no skill. (The literature renames everything — sensitivity, specificity… Wikipedia's confusion-matrix page is a zoo. Maybe one day: the Dr. Dave Skill Score.)

## 3.6 Dave's trick: R is for Recall, Row

How to never mix up precision and recall, keyed to scikit-learn's confusion-matrix layout: **R for Recall, R for Row** — recall for the 1-class reads along the *row* of actual 1s: TP / (TP + FN), e.g. 8/(8+2) = 80%. Precision, by elimination, is the **column** of predicted 1s: TP / (TP + FP) = 8/(8+3). Same logic flips to the 0-class (every metric is relative to a class). Stop memorizing sentences; picture the grid.

## 3.7 Logistic regression on CA Housing — soup to nuts

The punchline video — and it's *short*, because you already know almost everything. Dr. Dave's twist for teaching classification: **recode the regression target** — `np.where(medv > median, 1, 0)` — using the **median so the classes are balanced** by construction. Then steal the entire regression notebook: X/y, split, min-max scale… the only changes are the **target**, the **model** (`LogisticRegression()` — consider naming it `model` so the recipe generalizes to any classifier), and the **metrics** (show a scatter plot for a classification model and "you'll get laughed off the stage"). `.predict()` outputs 0/1, confusion-matrix-ready; **`.predict_proba()`** gives the underlying probabilities for ROC curves and threshold-tuning later.

Read the classification report like an analyst: train ≈ 0.83 everywhere (balanced, ~83% on the diagonal); on test, work the cells by hand — recall(1) = 1425/(1425+319) = 0.82, precision(1) = 1425/(1425+279) = 0.84 — and tell the story: *"When we predict a sale, we're right 84% of the time; we capture 82% of all actual sales."* Focus on the **weighted-average F1 and macro averages** first, then dig into cells. And the honest framing: if all you can do is run this recipe, AutoML *will* take your job — the value is in interpretation, variable selection, and what the model means for business decisions.

## 3.8 Comparison of cross-validation techniques

The novice trap: split once, get R² = 0.9, present it — then re-run with a different seed and watch it collapse to 0.7. That first number was a **lucky pull**. Five strategies to know your model's *true* performance:
1. **Random holdout** — what you've done all along (MAE ≈ $49k here).
2. **K-fold CV** — shuffle X_train into k uniform folds; each takes a turn as validation. Five MAEs (48–51k) → report the **mean**; hand-coded with a for loop first so the API isn't magic.
3. **10× repeated k-fold** — two nested loops (repeats outer, folds inner), **shuffling between repeats**; 50 realizations of MAE, 48–52k. Report the mean (statisticians like ≥30 observations); or a percentile: "90% sure MAE ≤ $51k." The scikit-learn shortcut (`RepeatedKFold` + `cross_val_score`) returns **negative** scores — sklearn makes every metric something to *minimize*, so −48,000 beats −52,000.
4. **Leave-one-out** — 16,346 rows = 16,346 models, each tested on a single held-out row (no shuffling; the `~` complement indexes the rest). Overkill but maximally robust — "I tested on every person individually."
5. **Leave-one-group-out** — hold out one *category* (e.g., train on four `ocean_proximity` groups, test on Near Bay). Tests **generalizability to unseen groups**; if one group fails badly, it needs its own model or extra care.

Along the way you meet **hyperparameter tuning** — using CV folds to pick each algorithm's knobs (tree depth, feature counts) — the bridge to the next chapter.

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **Polynomial & interaction terms from scratch** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%203_%20Feature%20Engineering%20and%20Advanced%20Linear%20Models/5_Polynomial_InteractionTerms_scratch.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%203_%20Feature%20Engineering%20and%20Advanced%20Linear%20Models/5_Polynomial_InteractionTerms_scratch.ipynb)
- **Splines** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%203_%20Feature%20Engineering%20and%20Advanced%20Linear%20Models/splines.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%203_%20Feature%20Engineering%20and%20Advanced%20Linear%20Models/splines.ipynb)
- **Logistic regression — general modeling framework** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/2_Logistic_General%20Modeling%20Framework.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/2_Logistic_General%20Modeling%20Framework.ipynb)
- **Classification error metrics** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/2a_Classification%20Error%20Metrics.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/2a_Classification%20Error%20Metrics.ipynb)
- **Cross-validation techniques** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/3_CrossValidation.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/3_CrossValidation.ipynb)

*Exercises, assignments & extras:*

- **Assignment — Fall 2022** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Fall%202022/DS_Assignment2.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Fall%202022/DS_Assignment2.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} Overview of Feature Engineering and Dimension Reduction
:class: note dropdown
- **Feature engineering expands X** (powers, roots, interaction terms); **PCA shrinks it** (by % variance or component count).
- Categorical columns → **`pd.get_dummies()`**: mutually-exclusive 0/1 columns; drop the original.
- Concat is safe only when nothing shuffled — else **merge on a key**.
- CA Housing with `ocean_proximity`: 20,640 × 10 → 14 numeric columns.
:::

:::{admonition} Implementation of Polynomial and Interaction Terms
:class: note dropdown
- `PolynomialFeatures(degree=2)`: 1, a, b, a², ab, b²; **`interaction_only=True`** → just products (degree stops mattering).
- 13 columns → **105 features** in one line; drop the all-1s bias column.
- More representations may help — or introduce **artifacts the model overfits**.
- Row-contained math = **no leakage**: safe to transform before splitting (unlike scaling).
:::

:::{admonition} Implementation of PCA
:class: note dropdown
- PCA **re-projects the coordinate system** through the directions of maximum variance (point-cloud intuition).
- `PCA(0.95)` → keep components covering 95% of variance (104 → **6**); or fix `n_components`.
- Components are **ordered** (44%, 22%, 16%…) and **orthogonal** (uncorrelated).
- Learned on data → **fit on train, transform test**; the point is a *smaller* space.
:::

:::{admonition} Model Shootout with Poly vs PCA!
:class: note dropdown
- Freeze the algorithm, vary the data: plain 0.64/0.64 · poly 0.71/negative · PCA 0.59/0.56 with **6 columns**.
- The "overfit" poly model was really **one 10¹⁵ outlier** wrecking R² and the plot.
- Fix axis limits (same on train/test), inspect, consider excluding the outlier — art over science.
- Recode impossible predictions (negative house prices → 0).
:::

:::{admonition} Classification Error Metrics
:class: note dropdown
- Confusion matrix layout (**memorize**): TN top-left, FP top-right, FN bottom-left, TP bottom-right.
- **Precision** = TP/(TP+FP) — "when I say 1, am I right?"; **Recall** = TP/(TP+FN) — "did I capture the 1s?"
- **F1** and **balanced accuracy** beat raw accuracy under class imbalance.
- `confusion_matrix(y_true, y_pred)`; **`print(classification_report(...))`**; look at the diagonal first.
:::

:::{admonition} Dave's tip for memorizing classification error metrics
:class: note dropdown
- **R is for Recall, R is for Row** — recall reads along the actual-class row: TP/(TP+FN).
- Precision is then the **column** of predictions: TP/(TP+FP).
- Works for either class — every metric is class-relative.
- Picture the grid; don't memorize sentences.
:::

:::{admonition} Logistic Regression on CA Housing
:class: note dropdown
- Recode a regression target at the **median** → balanced binary classes (`np.where`).
- Steal the regression recipe; change only target, model (`LogisticRegression`), metrics.
- `.predict()` → 0/1; **`.predict_proba()`** → probabilities (ROC/thresholds later).
- Tell the story: precision = "right 84% of the time we call a sale"; recall = "captured 82% of sales." AutoML takes the mechanical part — interpretation is your value.
:::

:::{admonition} Comparison of Cross-Validation Techniques
:class: note dropdown
- One split can be a **lucky pull** — 0.9 today, 0.7 tomorrow.
- **K-fold**, **10× repeated k-fold** (shuffle between repeats; ~50 MAEs → report the mean), **leave-one-out** (n models), **leave-one-group-out** (generalizability to unseen categories).
- sklearn returns **negative scores** — everything minimizes; −48k beats −52k.
- CV folds power **hyperparameter tuning** (depth, feature counts…).
:::

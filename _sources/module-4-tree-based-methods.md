# Chapter 4 — Tree-Based Methods, From Scratch

The signature module of the course. Everyone can *apply* a decision tree; almost nobody can explain **how it decides where to split**. So we build it all from first principles: the **decision tree regressor** split by hand (global standard deviation → information gain), the **random forest** assembled with a humble for loop, the **classifier** versions with **entropy and Gini**, and finally **gradient boosting** — weak learners fit on the residuals of the model before them, added together until the curve threads the needle. Once the math is in your bones, the scikit-learn implementations are a few lines each — and hyperparameters stop being magic words.

## 4.1 Decision tree regressor: the idea

A decision tree is, at its core, **a collection of if-then statements**: start at the **root node**, follow branches down (if windy, if sunny, if warm…), land in a **terminal leaf** holding your prediction — how many people play golf today. You could write one from business intuition; the algorithm finds the same patterns from data. **Pros**: fast, and completely **white-box** — show your boss the tree and you've explained the model. **Cons**: it's **greedy** — a single pass through the data, so it can get stuck in local minima and miss complex nonlinear patterns; deep splits near the bottom often fit artifacts (hence **pruning** and hyperparameters like max depth). The toy data: 14 days of weather (outlook, temperature, humidity, wind — all binary categoricals, which keeps the math friendly) and a numeric target: golfers per day.

## 4.2 The first split: purity, randomness & information gain

Two sides of one coin: **minimizing randomness = maximizing purity**. Five records averaging 45 golfers with std 1 are *pure*; the same mean with std 50 is chaos. The tree's job is to partition raw, random data into clean groups top-to-bottom. Baseline: the **global standard deviation** of the target over all rows (Φ = 9.32). For each candidate split, compute the std of the target *within each child*, take the **sample-size-weighted average**, and subtract from Φ: that's the **information gain**. Outlook: sunny (n=5, std 7.78) and rainy (n=9, std 9.13) → weighted 8.65 → **gain 0.67**. Temperature manages only 0.47. Outlook wins the first split — and scikit-learn agrees: fit `DecisionTreeRegressor(max_depth=1)` and the plot shows outlook, with `squared_error = 83` in a node (√83 = 9.13 — *the same number you hand-computed*).

## 4.3 The second split, ties & why max_depth matters

After split one, **each child becomes a parent** with its own "global" std (left/rainy: 9.13; right/sunny: 7.78) — repeat the candidate-split math *within* each subset (`sl`, `sr` — subset left/right). On the rainy side: humidity gains 0.08, temperature 0.97, **wind 2.58** — wind wins. On the sunny side, two candidates **tie** (4.2499… vs 4.2499…): with a tie the tree **chooses at random**, so re-running can yield a different (equally valid) tree. Note some splits *increase* std (high humidity: 10.59 > 9.32) — more random than the parent, never chosen. And if you set no limits at all, the tree expands until leaves hold one or two rows — squared error hits zero because **a sample of one has no variance** — the definition of overfitting. That's what `max_depth` and friends are for.

## 4.4 Practical implementation: DecisionTreeRegressor

Same recipe as ever (California Housing now — Boston Housing is on its way out over AI-bias concerns baked into its variables): X/y, split, min-max scale, then `DecisionTreeRegressor(min_samples_split=15)`. **Read the documentation** — for interviews you should know: `criterion` (squared vs absolute error), `splitter`, **`max_depth`**, **`min_samples_split`**, **`min_samples_leaf`**, **`max_features`** (all, sqrt, log2), `random_state`, `max_leaf_nodes`. Drop the min-samples constraint and the tree explodes (17,000 rows → a tree too big to even render); with it, you get a plottable tree (Dr. Dave printed his first one on a CAD plotter for his cubicle wall). Results vs linear regression: R² from the 60s to the 70s–90s, **MAE roughly halved** — the tree finds nonlinearity the linear model structurally can't (it also never predicts a *negative house price*, which the LR happily does). Train fits tighter than test — expected; equal-or-worse on test is the honest pattern.

## 4.5 Random forest from scratch — a for loop

A random forest is **just a collection of decision trees**. The "random" is two-fold: **random columns** per tree (shown here) and optionally **random rows** (bootstrap). From X_train's 8 columns, sample 3 (`X.sample(3, axis=1)`), fit a tree, predict X_test *using those same 3 columns*, store; repeat 100×; the **row-wise average** of all predictions is the forest's prediction. One crippled 3-column tree has MAE ≈ $56k — worse than a full tree — but that's the point: the constraint **forces the model to use every column** in different combinations, escaping the greedy single tree's local minima. Averaging 100 of them: MAE **drops from ~50k to ~36k**, and the "MAE vs number of trees" plot glides downward before flattening. Up the columns to 5 → better still. **Pros**: robust, intuitive. **Cons**: nobody can *read* 500 trees, and runtime scales with estimators.

## 4.6 Putting it all together: LR vs DTR vs RFR

Three models, one script, suffix-named variables (`_lr`, `_dtr`, `_rfr`): linear regression (interpretable, you specify the form), decision tree (single greedy pass; calm it with `min_samples_split=15`), and `RandomForestRegressor` (note the import: trees come `from sklearn.tree`, forests `from sklearn.ensemble` — and gradient boosting is sitting right there too). Metrics tell one story: **RFR cuts MAE ~⅓ below the DTR**, both crush the LR. Scatter plots tell it qualitatively: LR curves off the 45° line and predicts negatives (recode to 0 before the meeting!); DTR is sharp; RFR is tight-but-not-overfit on train *and* test. If your train scatter is a *perfect* 45° line and test is scatter-shot, "they're going to call you a data science noob" — that perfection *is* the overfit.

## 4.7 Classification trees: entropy, Gini & gumballs

For classification, the split signal changes: instead of reducing standard deviation, **minimize randomness** measured by **entropy** or **Gini**, and pick the split that **maximizes information gain** (parent randomness − weighted child randomness). The gumball intuition: a node with 4 red / 0 blue is **pure** (entropy 0); 2 red / 2 blue is **pure randomness** (entropy 1 — think chemistry: chaos); 3/1 sits between (entropy 0.811, Gini 0.375). Formulas: **entropy = −Σ p·log(p)** (log of 1 is 0; log of 0 is handled by recoding); **Gini = 1 − Σ p²** (max 0.5 — double it to compare with entropy's max of 1). They're *similar but not identical* — Gini vs entropy trees can learn **different logic with the same accuracy**; scikit-learn's default criterion is **gini**.

## 4.8 The first split in a decision tree classifier

Tennis data: 14 days, four weather features, target play = yes/no (9 yes, 5 no — slightly imbalanced, so system entropy is **0.94**, not 1.0). For each candidate: compute each child's entropy from its class probabilities, weight by sample size, subtract from 0.94. Outlook: sunny (3 no/2 yes → 0.971) and rainy (→ 0.764) → weighted 0.835 → **gain 0.105**. Temperature: 0.049. **Humidity: 0.15** — a ~50% purity advantage — humidity is split #1. Verify with `DecisionTreeClassifier(criterion="entropy", max_depth=1)`: the plotted node entropies (0.985, 0.592) and sample counts match your hand math exactly. (Bonus code joy: `%`-string substitution formats the probability printouts.)

## 4.9 The second split in the classifier

Each humidity child becomes a parent. Left (high humidity, entropy 0.99): splitting on outlook yields a **pure node** (3 sunny records, all the same answer — entropy 0) against rainy's 0.81 → **gain 0.52**, beating temperature (0.12) and wind (0.19 — which contains a perfectly *random* 2-vs-2 node). Right (normal humidity, 0.59): **wind** wins with 0.19 — powered by a **pure node with n=4** (a zero entropy carrying big weight in the average). Plot the depth-2 tree: humidity → outlook (left), wind (right) — every number matches. Exam skill: given a tree plot, reconstruct the entropies and gains by hand. Then the hyperparameters (same family as regression: criterion, max_depth, min_samples_leaf, max_features…) — and a first look at **GridSearchCV**: a parameter grid of 162 combinations × 5-fold CV = **810 trees fit in ~5 seconds**, returning the best accuracy (63%) and the winning hyperparameters.

## 4.10 DTC & RFC implementation — the classification shootout

Recode the CA-housing target at the **median** (high-value vs low-value homes — Dr. Dave's real trick from insurance: when *claim amount* wouldn't predict, *high-vs-low claim* delivered business value). Then three classifiers, four lines each: **logistic regression** (the interpretable baseline), **decision tree classifier** (visualize it — Gini 0 nodes are perfect splits; a Gini 0.5 leaf with one record of each class is the tree flailing), and **random forest classifier**. Watch the overfitting drama: with no constraints, DTC and RFC **memorize the train partition** (perfect confusion matrices) — don't pat yourself on the back; set `min_samples_split=20` and re-run. Final classification reports: LR low-80s; DTC high-90s train / mid-80s test (still a bit of memorization); **RFC high-80s/low-90s on test** — the ensemble wins again. The missing piece — *which variables drive the model and how* — is interpretability, coming in Chapter 6.

The from-scratch RFC (DS_42) mirrors the regressor: sample 3 random columns, fit a constrained DTC, store predictions, repeat 1,000×; **average the predicted probabilities** across trees (>0.5 → class 1) and watch accuracy climb from one tree to ~94% by 15 trees, plateauing near 100 — past the plateau "you're just wasting electricity."

## 4.11 Gradient boosting: weak learners on residuals

Three ensemble philosophies: a **decision tree** (one greedy pass), **bagging**/random forest (many parallel trees on random column subsets, averaged), and **boosting** — a **sequential, additive** chain where each new tree is fit on **the residuals of the model so far**. The loop: start with the **mean-only model**; compute residuals; fit a *very shallow* tree (**a stump** — depth 1–3, a "weak learner") to predict those residuals; add its prediction (times a learning rate) to the running estimate; recompute residuals; repeat. Each round, the model **focuses where the errors are biggest** — that's why boosting learns so effectively, and why left unchecked it will eventually memorize (the classic R animation: the red boosted curve slowly wrapping the data that a single blue tree can't).

## 4.12 Boosting as curve fitting

One X, one wiggly Y (five point-clouds between 0 and 50) — the goal is a model that **threads the needle** without touching every dot. Iteration 1: a depth-1 stump splits at x ≤ 29 → predictions 12.48 / 22.58; residuals scatter around zero but with structure. Fit the next stump *on those residuals* (split at 39: +2.04 / −8.15), **add** it to the running prediction — the red line grows a new step; residual clouds collapse toward the zero line. Loop 50 times and the red staircase becomes a supple nonlinear fit, loss dropping every epoch (310 → 302 → …); run it "for a million epochs" and it flattens completely (overfit). The additive secret in one sentence: *pseudo-residuals + previous prediction always leads back to y.*

## 4.13 Boosting on a structured data set (the StatQuest homage)

Six people, two features (height, gender), target = weight — small enough to watch every number. Setup: learning rate **0.2**, 10 iterations, F₀ = **mean(y) = 71**. Each round: pseudo-residuals rₜ = y − Fₜ; fit a depth-1 tree on (height, gender) → rₜ; its two leaf values (±γ) get scaled by the learning rate and **added**: Fₜ₊₁ = Fₜ + 0.2·γ. Watch row-by-row: 71 → 72 → 74… creeping toward the true 88; 71 → 69 → 68… toward 56. Not every row improves every round — boosting tolerates that, because the next tree chases wherever the residuals are now biggest. Loss falls monotonically on train. The learning rate is the brake: **learn slowly, generalize better**. (Credit where due: the weight example is a StatQuest homage — Dr. Dave is one of Josh Starmer's 30,000 LinkedIn friends.)

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **DTR from scratch — tennis binary splits** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/0_DTR_fromScratch_Tennis_BinarySplits.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/0_DTR_fromScratch_Tennis_BinarySplits.ipynb)
- **Decision tree regressor — CA Housing** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/1_DTR_CAHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/1_DTR_CAHousing.ipynb)
- **LR vs DTR vs RFR — CA Housing** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/3_DTR_RFR_CAHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%201_%20DTR%20and%20RFR%20from%20Scratch/3_DTR_RFR_CAHousing.ipynb)
- **DTC from scratch — tennis binary splits** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/0_DTC_fromScratch_Tennis_BinarySplits.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/0_DTC_fromScratch_Tennis_BinarySplits.ipynb)
- **Decision tree classifier — CA Housing** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/1_DTC_CAHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/1_DTC_CAHousing.ipynb)
- **DTC vs RFC shootout** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/3_DTC_RFC_BostonHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%202_%20DTC%20and%20RFC%20from%20Scratch/3_DTC_RFC_BostonHousing.ipynb)
- **Gradient boosting regressor from scratch** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%203_%20GBR%20and%20GBC%20from%20Scratch/DTR_RFR_GBR_BostonHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%203_%20GBR%20and%20GBC%20from%20Scratch/DTR_RFR_GBR_BostonHousing.ipynb)
- **Gradient boosting classifier from scratch** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%203_%20GBR%20and%20GBC%20from%20Scratch/DTC_RFC_GBC_BostonHousing.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Week%203_%20GBR%20and%20GBC%20from%20Scratch/DTC_RFC_GBC_BostonHousing.ipynb)

*Exercises, assignments & extras:*

- **Class exercise — tree models (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Hybrid_%20Tree_Based%20Models/Hybrid_TreeModels_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Hybrid_%20Tree_Based%20Models/Hybrid_TreeModels_blank.ipynb)
- **Individual assignment M3.1** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Assignments/Individual%20Assignment%20M3_1%20%28DS%29.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Assignments/Individual%20Assignment%20M3_1%20%28DS%29.ipynb)
- **Individual assignment M3.2** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Assignments/Individual%20Assignment%20M3_2%20%28DS%29.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%203_%20Tree-Based%20Methods/Assignments/Individual%20Assignment%20M3_2%20%28DS%29.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} Decision Tree Regressor from Scratch Part 1
:class: note dropdown
- A tree = **if-then statements**: root → branches → terminal leaf = prediction.
- **White-box** and fast; but **greedy** (one pass, local minima) and prone to artifact-fitting deep down (→ pruning, max_depth).
- Toy data: 14 days of binary weather features → number of golfers.
- Categorical features keep the split math simple; numeric columns would iterate every unique value.
:::

:::{admonition} Decision Tree Regressor from Scratch Part 2
:class: note dropdown
- **Purity = low std** within a node; baseline = **global standard deviation** (Φ = 9.32).
- **Information gain** = Φ − (sample-weighted child stds); pick the split that maximizes it.
- Outlook: 5/14·7.78 + 9/14·9.13 → gain **0.67** — beats temperature's 0.47.
- Verify with sklearn: node `squared_error` 83 → √83 = 9.13 = your hand math.
:::

:::{admonition} Decision Tree Regressor from Scratch Part 3
:class: note dropdown
- After a split, **each child is the new parent** — its std is the new baseline for `sl`/`sr` subsets.
- Left: wind wins (2.58); right: a **tie** (4.2499…) → the tree **picks at random** (trees can differ run to run).
- Some candidate splits *increase* randomness — never chosen.
- Unlimited depth → leaves of n=1 → zero variance = **overfitting**; that's why max_depth exists.
:::

:::{admonition} Practical Implementation of Decision Tree Regressor
:class: note dropdown
- `DecisionTreeRegressor(min_samples_split=15)` — without it the 17k-row tree explodes.
- Know for interviews: criterion, max_depth, min_samples_split/leaf, **max_features** (all/sqrt/log2), random_state.
- Tree vs LR: R² 60s → 70s–90s, **MAE halved**; trees capture nonlinearity, never predict negative prices.
- Boston Housing is deprecated (AI-bias concerns) — California Housing from here on.
:::

:::{admonition} Random Forest from Scratch
:class: note dropdown
- RF = many trees on **random column subsets** (± bootstrap rows), predictions **averaged**.
- One 3-column tree is *worse* (MAE 56k) — but the constraint **forces every column into play**.
- 100 trees: MAE 50k → **36k**; more columns per tree → better; accuracy-vs-trees curve plateaus.
- Robust and accurate; but unreadable (500 trees) and slower.
:::

:::{admonition} Putting it all together — LR, DTR, RFR
:class: note dropdown
- Trees from `sklearn.tree`; forests (and gradient boosting) from **`sklearn.ensemble`**.
- RFR cuts MAE ~⅓ vs DTR; both beat LR decisively.
- Recode negative price predictions to 0 before the meeting.
- A *perfect* train scatter + scattered test = overfit — "they'll call you a data science noob."
:::

:::{admonition} Decision Tree Classification from Scratch
:class: note dropdown
- Classification split signal: **entropy** (−Σ p·log p, max 1) or **Gini** (1 − Σ p², max 0.5).
- Gumballs: 4/0 = pure (0); 2/2 = pure randomness (1); 3/1 = 0.811.
- Maximize **information gain** = parent randomness − weighted child randomness.
- Gini vs entropy trees can reach the same accuracy via **different logic**; sklearn default = gini.
:::

:::{admonition} A first split in a decision tree classifier
:class: note dropdown
- System entropy 0.94 (9 yes / 5 no — imbalance ⇒ < 1.0).
- Candidate gains: outlook 0.105, temperature 0.049, **humidity 0.15** → first split.
- Weighted child entropies mirror the regression recipe — only the metric changed.
- `DecisionTreeClassifier(criterion="entropy", max_depth=1)` reproduces your hand math exactly.
:::

:::{admonition} A second split in decision tree classifier
:class: note dropdown
- Left (high humidity): outlook → a **pure node** (entropy 0) → gain **0.52**.
- Right (normal humidity): wind wins 0.19 — a zero-entropy node with **n=4** dominates the weighting.
- Exam skill: reconstruct entropies/gains from a plotted tree.
- **GridSearchCV**: 162 combos × 5-fold = 810 trees in ~5s; returns best score + params.
:::

:::{admonition} DTC Implementation
:class: note dropdown
- Recode target at the **median** → balanced classes; same split/scale recipe as always.
- `min_samples_split` ≈ 0.1–1% of rows is defendable logic for a boss or regulator.
- Read the tree: Gini 0 = perfect split; Gini 0.5 leaf with n=2 = noise.
- Train ≫ test (high-90s vs mid-80s) = still overfitting a little; tune the knobs.
:::

:::{admonition} Random forest classifier from scratch
:class: note dropdown
- Loop: 3 random columns → constrained DTC → store predictions → repeat 1,000×.
- **Average the predicted probabilities**; >0.5 → 1. Watch per-row probabilities converge.
- Accuracy climbs with trees, plateaus (~15 trees ≈ 94%) — beyond the plateau "you're wasting electricity."
- Forces every column to participate — the antidote to a greedy, biased single pass.
:::

:::{admonition} RFC implementation
:class: note dropdown
- Three classifiers, four lines each: LR (baseline), DTC, RFC — suffix your variables.
- Unconstrained trees/forests **memorize train** — perfect confusion matrix is a warning, not a win.
- Final: LR low-80s, DTC mid-80s test, **RFC high-80s/low-90s test**.
- Next frontier: interpretability — *which* variables, used *how*.
:::

:::{admonition} A quick introduction to gradient boosting regressor
:class: note dropdown
- Three philosophies: single tree (greedy pass), **bagging** (parallel, averaged), **boosting** (sequential, additive).
- Boosting = shallow **weak learners fit on the residuals** of the model so far.
- Each round focuses where errors are biggest — powerful, and overfits if unchecked.
- Mean-only model → residuals → stump → add → repeat.
:::

:::{admonition} Boosting regressor with height, weight and gender
:class: note dropdown
- F₀ = mean(y); each round: residuals → depth-1 tree → **Fₜ₊₁ = Fₜ + lr·γ** (lr = 0.2).
- Watch predictions creep toward truth row by row (71 → 72 → 74 → … → 88).
- Not every row improves each round — the next tree chases the biggest residuals.
- **Learning rate = the brake**: learn slowly, generalize better.
:::

:::{admonition} Decision tree regressor with curve fitting
:class: note dropdown
- Pseudo-residuals: y − ȳ; a tree on residuals, **added back**, always leads home to y.
- Stumps stack into a staircase that becomes a smooth nonlinear fit — residual clouds collapse to the zero line.
- Loss drops every epoch; infinite epochs = memorization.
- Boosting **is** curve fitting.
:::

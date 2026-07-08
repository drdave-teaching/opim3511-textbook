# Chapter 6 — Interpretation, Pipelines & the Art of Modeling

You can now clean data, engineer features, and fit anything from a logistic regression to a boosted ensemble. The final module is about the two skills that make that *valuable*: **explaining** models (permutation importance, ICE/partial-dependence plots, Boruta) and **industrializing** them (spot-checking, scikit-learn **Pipelines**, advanced grid searches — and a look at **AutoML**, which automates the mechanical parts and raises the bar for what *you* bring). The through-line, one more time: randomness, used deliberately, is your sharpest interpretive tool.

## 6.1 The roadmap — and AutoML (TPOT)

The master checklist for any project: read data → create features → split → scale → fit → evaluate (quantitatively *and* qualitatively) → **feature importance** → **ICE/PDP plots**. Know it cold — and know that the mechanical middle is being automated. **TPOT** is AutoML by **genetic programming**: give it X_train/y_train and a time budget (`max_time_mins` — in practice you let it run for an hour or ten) and it breeds populations of pipelines — preprocessing, feature engineering/selection, model choice, hyperparameters — evaluated by internal cross-validation. Out comes a wild **stacked pipeline** (polynomial features + PCA concatenated → recursive feature elimination → random forest; or KNN feeding KNN feeding KNN) that's routinely ~10% better than your handcrafted model, exported as a ready-to-run `.py` file. Two sanity anchors: **good data beats a good algorithm**, and if TPOT hands you a component you don't recognize (`ZeroCount`? `LassoCV` stacking?), *Google it before you present it*. The ecosystem is bigger than models — AutoViz for plots, Featuretools for feature engineering. If running the recipe is all you can do, AutoML takes your job; your moat is everything in the rest of this chapter.

## 6.2 Feature importance via permutation testing

The question every meeting asks: *"Which predictors actually matter?"* Tree-based Gini importances are model-specific and flawed; **permutation importance** is **model-agnostic** — it works on SVMs, neural nets, anything. The logic is beautifully backwards: fit the model on X_train, freeze it, score X_test (say R² = 0.85). Now **shuffle one column of X_test in place** (its distribution is preserved; its *pattern* is destroyed) and re-score. Model collapses to 0.3? That column was load-bearing — **important**. Score barely moves (0.84)? The model never really used it — drop it, refit, and enjoy a simpler, more interpretable model. This is also the answer to "I have 500 rows and 10,000 features": rank by importance, keep the top slice, refit.

## 6.3 Implementation — and the art of modeling

`sklearn.inspection.permutation_importance(clf, X_test, y_test, n_repeats=10)`: each column gets shuffled **n_repeats** times (13 columns × 10 repeats = 130 model evaluations — this is what you're paying for). Sort and box-plot: LSTAT knocks ~0.30–0.35 off R², DIS 0.18–0.25 — the **spread across repeats** is why one shuffle isn't enough. Then the craft: pick a threshold (nothing below 0.1) or a count (top 5), refit on the survivors, and show the money slide — *"we kept the top variables, refit simpler models, and got essentially the same performance."* Bosses love that; it's **parsimony**. Fit it per model and compare: the linear regression leans on LSTAT/DIS/RAD, the tree on rooms, the random forest on just three predictors — **different models exploit the same data differently**, which is exactly why we fit several. Caveat: **correlated predictors** can *both* score low (the model just uses one) — check correlations before you cull.

## 6.4 ICE & partial-dependence plots

Importance says a variable matters; it doesn't say **how the model uses it**. Enter **ICE** (Individual Conditional Expectation) and **PDP** (partial dependence) — read Christoph Molnar's *Interpretable Machine Learning*, everyone does. Mechanics: take a feature (LSTAT, 370 unique values) and X_train (404 rows). For each row, hold everything else fixed and sweep LSTAT through all 370 values → **404 gray "spaghetti" curves** (one per row). The **red average of all ICE curves is the PDP**: on average, as LSTAT rises, predicted price falls — with the model's learned *bends*, not a statistician's straight line (fit a PDP on a linear model and, Easter egg, it's perfectly straight). Practical notes: `num_grid_points=10` tames runtime (students: this is why your final project "takes forever"); plot the **ICE matrix** for all features **with a shared y-axis**; a variable can be *important yet have a flat PDP* — averaging washes out signals that cut both ways. Rooms curve up sharply past 0.4 (normalized); DIS cliff-drops then flattens — *that's* the story for the decision-makers.

## 6.5 Boruta (shadow) variables

Randomness, one step further. Take X, make a **shadow copy of every column** (each shuffled in place — real distributions, destroyed patterns), concatenate, fit, and compute importances. The rule: **a real variable only counts if it beats the best shadow variable** — if "age" can't out-predict *randomized* age, it's noise. Repeat 20+ times and it becomes a binomial test: a coin-flip variable gets picked ~10 of 20 times, so demand better than chance (the package's green/blue/red = confirmed/tentative/rejected). `boruta_py`: feed it a NumPy array and a model, keep the **green** (dip into blue only if you're starved for features), refit, then permutation-test again — iterate toward the features that genuinely drive prediction. Homework: pit Boruta + your hand-tuned model against AutoML on a 1,000-features × 500-rows data set.

## 6.6 Spot-checking models for regression

Three tiers of modeling: (1) fit one default model + light tuning; (2) **spot-checking** — line up 5–6 sensible models in a for loop, defaults only, and see who's promising; (3) AutoML. The middle tier is the everyday workhorse. The regression six: **LinearRegression, Lasso** (shrinks covariates out), **ElasticNet** (ridge/lasso blend), **DecisionTree (CART), KNN, SVR**. Build `models = [("LR", LinearRegression()), ...]` — a list of (name, function) tuples — then one loop: 10-fold `cross_val_score` per model, **same `random_state` for the folds** so every model sees identical data — apples to apples ("really important when you're comparing models"). Keep mean ± std of the (negative — sklearn minimizes) MSE; box-plot all 10 folds per model. On raw Boston data the linear regression leads. Report the **average across folds** as your expectation (or the worst fold if you must be conservative).

## 6.7 Pipelines (with a capital P)

A scikit-learn **`Pipeline`** chains preprocessing and model into one object: `("ScaledKNN", Pipeline([("scaler", StandardScaler()), ("KNN", KNeighborsRegressor())]))`. Re-run the spot-check with scaling inside every pipeline and the leaderboard *changes* — **KNN jumps to first** (distance-based models live and die by scaling). Then tune the winner: KNN's one knob is **n_neighbors**; grid-search 1/3/5/7… and watch RMSE dip to a sweet spot (k=3) then climb — **more complexity isn't more accuracy**. Swap in heavier artillery the same way — AdaBoost, GBM, RandomForest, ExtraTrees — the script is "very hackable": GBM at max_depth 3, ~200 estimators wins here. This is how modeling actually gets done: no loose `train_preds_lr` variables floating around, just pipelines in a loop.

## 6.8 Spot-checking for classification

Same play, classification cast: LogisticRegression, KNN, DecisionTree, **GaussianNB** (naive Bayes) on the breast-cancer data set, 10-fold CV, accuracy scoring. First read: logistic regression leads; the raw decision tree has accuracies sprawling from high-80s to 100% — **too much spread to trust in production**; prefer the consistent model. Add scaled pipelines + the ensembles (AdaBoost, GBM, RF, ExtraTrees) and **AdaBoost** takes the lead — highest mean, tightest IQR. Tune its **learning-rate ↔ n_estimators trade-off** (small rate needs more trees), and read the grid like a detective: the best combo landed on the **edge of the grid** (largest rate, most estimators tried) — "I'm suspicious" — so widen the net and re-run until the optimum has a buffer on both sides. Final: 95% CV accuracy, 98% on test. A spot-check notebook like this is your "boss needs something by Friday" recipe.

## 6.9 Advanced pipelines: stacked preprocessing × grid search

Now stack **multiple preprocessing steps** *and* the hyperparameter grid in one shot: `Pipeline([("scl", StandardScaler()), ("pca", PCA(0.95)), ("clf", RandomForestRegressor())])`. Naming discipline makes it work: **call every model `clf`** and reference grid keys as **`clf__max_depth`** (double underscore — the parser's syntax). Count your models before you hit run: 3 hyperparameters × 4 values × 4 pipelines × 10 folds ≈ **480 fits** — that's why it takes minutes, and why casting a *smart* net matters. Loop the grids, track `best_err`/`best_model`, and read the results: PCA *simplified* but cost information (it keeps 95% of variance — sometimes that missing 5% mattered); plain random forest wins; **refit the winner on all of X_train** with the chosen hyperparameters, then evaluate on test. Classification version: **per-model parameter grids** (logistic penalties/solvers; RF estimators/criterion/depth) instead of one lazy shared range. Two models tie at 99.1% — keep both, pick by test performance and interpretability needs. Grid searching taught a configuration (entropy, depth 10, min-leaf 5) "I don't know if I would have chosen" by hand — that's the point. Preprocessing menu keeps growing: polynomial features, RFE, PCA — all stackable. Go get a coffee while it runs.

## 6.10 Fun with widgets

The demo that sells data science internally: **Colab forms/widgets** turn hyperparameters into **sliders and dropdowns** (`#@param` decorators — criterion dropdown, max-depth slider). Hide the code, hand your boss the sliders, and let them *feel* a model change as the depth slides — then show the classification report update live. Dr. Dave uses the same trick with neural networks in the deep-learning course; it's capstone-presentation gold for audiences who will never read the code. The honest coda: in the real world you don't slide — you grid-search with 10-fold CV, refit the best on all of train, and confirm on test. But for making newcomers *care*? Sliders every time.

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **Permutation importance (regression)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/0_PermutationImportance_Regression.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/0_PermutationImportance_Regression.ipynb)
- **Partial dependence & ICE (regression)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/1_PartialDependence_Regression.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/1_PartialDependence_Regression.ipynb)
- **General modeling framework — advanced** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/2_General%20Modeling%20Framework_Advanced.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/2_General%20Modeling%20Framework_Advanced.ipynb)
- **AutoML with TPOT** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/3_autoML%20and%20TPOT_updated.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/3_autoML%20and%20TPOT_updated.ipynb)
- **Regression spot-check & pipelines** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/1_Regression_SpotCheck.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/1_Regression_SpotCheck.ipynb)
- **Advanced pipelines — regression** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/1a_AdvancedPipelines_Regression.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/1a_AdvancedPipelines_Regression.ipynb)
- **Classification spot-check & pipelines** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/2_Classification_SpotCheck_and_Pipelines.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/2_Classification_SpotCheck_and_Pipelines.ipynb)
- **Pipelines + grid search — classification** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/2a_Pipelines_GridSearch_Classification.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/2a_Pipelines_GridSearch_Classification.ipynb)
- **Hyperparameter tuning with widgets** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/3_HyperparameterTuning_Widgets.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%202_%20Pipelines%20for%20Spot-Checking/3_HyperparameterTuning_Widgets.ipynb)

*Exercises, assignments & extras:*

- **Interpretability from scratch** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Interpretability%20%28from%20scratch%29/Interpretability%20from%20scratch.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Hybrid_%20Interpretability%20%28from%20scratch%29/Interpretability%20from%20scratch.ipynb)
- **SHAP values from scratch** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/4_SHAP_values_fromScratch.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/4_SHAP_values_fromScratch.ipynb)
- **SHAP — CA Housing regression** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/5_SHAP_CAHousing_Regression.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/5_SHAP_CAHousing_Regression.ipynb)
- **SHAP — wine multi-class** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/5_SHAP_WineMultiClass.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Week%203_%20Model%20Interpretability/5_SHAP_WineMultiClass.ipynb)
- **Project — insurance claims (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Project_%20Insurance%20Claims/Project_InsuranceClaims_DS_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Project_%20Insurance%20Claims/Project_InsuranceClaims_DS_blank.ipynb)
- **Project — streamflow** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Project_%20Streamflow/Project_Streamflow.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%204_%20ML%20Essentials/Project_%20Streamflow/Project_Streamflow.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} A roadmap of where we've been… and where we're going… autoML
:class: note dropdown
- The checklist: read → features → split → scale → fit → evaluate → **importance** → **ICE/PDP**.
- **TPOT** = genetic-programming AutoML: breeds pipelines (preprocessing + model + hyperparameters), exports a `.py`; ~10% better, hands-off.
- Set `max_time_mins`; CV happens on X_train internally; **good data > good algorithm**.
- Google whatever it hands you (ZeroCount, stacked LassoCV) *before* the meeting; AutoViz/Featuretools automate the rest.
:::

:::{admonition} Introduction to Feature Importance via Permutation Testing
:class: note dropdown
- **Model-agnostic**: freeze the fitted model, **shuffle one X_test column in place**, re-score.
- Big score drop = important; no drop = the model never used it — drop and refit simpler.
- Distribution preserved, **pattern destroyed** — that's the trick.
- The cure for "500 rows, 10,000 features."
:::

:::{admonition} Permutation importance implementation and the art of modeling
:class: note dropdown
- `permutation_importance(clf, X_test, y_test, n_repeats=10)` → columns × repeats model evaluations; box-plot the spread.
- Threshold or top-N → refit → "same performance, simpler model" — **parsimony** wins meetings.
- Different models lean on different variables (LR: LSTAT/DIS/RAD; RF: ~3 predictors).
- **Correlated predictors can both score low** — check correlation before culling.
:::

:::{admonition} Partial Dependence Plot (for regression)
:class: note dropdown
- Importance ≠ mechanism: **ICE** sweeps one feature across its values per row (gray spaghetti); **PDP = the average** (red).
- 404 rows × 370 unique values = the temp matrix; `num_grid_points` tames runtime.
- A variable can be **important with a flat PDP** — averaging washes out two-way signals.
- ICE matrix with a **shared y-axis**; linear models yield perfectly straight PDPs.
:::

:::{admonition} Boruta (shadow) variables
:class: note dropdown
- Shadow = every column copied and **shuffled in place**; concatenate and fit.
- A real feature counts only if it **beats the best shadow**; repeat ≥20× → binomial better-than-chance test.
- Keep **green** (confirmed), consider blue (tentative), drop red.
- Iterate Boruta → refit → permutation importance toward the features that truly drive prediction.
:::

:::{admonition} Spot-checking models for regression
:class: note dropdown
- Spot-check = 5–6 default models in a for loop: LR, Lasso, ElasticNet, CART, KNN, SVR.
- `models = [(name, fn), ...]` + 10-fold `cross_val_score`; **same random_state = same folds = apples to apples**.
- sklearn scores are negative (it minimizes); report the fold **average** (or worst if conservative).
- Box-plot all folds per model before crowning a winner.
:::

:::{admonition} Pipelines for spot-checking models
:class: note dropdown
- **`Pipeline`** = preprocessing + model in one object; scaling inside changed the winner (**KNN**, distance-based).
- Tune the winner: n_neighbors dips to a sweet spot then climbs — complexity ≠ accuracy.
- Hot-swap ensembles (AdaBoost/GBM/RF/ExtraTrees) into the same loop — "very hackable."
- Pipelines replace loose prediction variables — this is production hygiene.
:::

:::{admonition} Spot-check models for classification
:class: note dropdown
- Classification six-pack: LogReg, KNN, DT, GaussianNB (+ scaled ensembles) with 10-fold CV accuracy.
- Prefer **consistent** models over high-spread ones (raw DT: high-80s→100% = untrustworthy).
- AdaBoost won: highest mean, tightest IQR; tune the **learning-rate ↔ estimators** trade-off.
- Best combo on the **grid edge? Be suspicious** — widen and re-run until the optimum has a buffer.
:::

:::{admonition} Advanced pipelines for regression
:class: note dropdown
- Stack steps: scaler → **PCA** → model; grid keys are **`clf__param`** (double underscore; name every model `clf`).
- Count the fits: 4 values × 3 params × 4 pipelines × 10 folds ≈ **480 models** — that's the runtime.
- PCA simplified but lost information here; plain RF won — **refit the winner on all of X_train**, then test.
- Add polynomial features / RFE to the stack as you like.
:::

:::{admonition} Advanced pipelines for classification problems
:class: note dropdown
- **Per-model parameter grids** (LogReg penalties/solvers; RF estimators/criterion/depth) beat one lazy shared range.
- Two models at 99.1%? Keep both — choose by test performance and interpretability need.
- The grid found a config "I don't know if I would have chosen" — that's why you search.
- Line up pipeline ↔ grid ↔ name carefully; then go get a coffee.
:::

:::{admonition} Fun with widgets for hyperparameter tuning
:class: note dropdown
- Colab `#@param` decorators → **sliders and dropdowns** for hyperparameters; hide the code, hand over the sliders.
- Live classification reports as the boss drags max-depth — instant intuition.
- Great for capstones and non-technical audiences (also used in the deep-learning course).
- Real work still = grid search + 10-fold CV + refit + test; widgets are for the *demo*.
:::

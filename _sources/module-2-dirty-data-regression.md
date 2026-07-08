# Chapter 2 — Dirty Data & Parametric Models

Real data is messy — dollar signs in the numbers, "Pending" mixed into date columns, zip codes missing their leading zeros, state totals hiding among the towns. This chapter is advanced EDA on three flavors of temporal data (clean stock prices, long-format government data, and a gloriously dirty solar-installation file), followed by the pivot of the whole course: the **general modeling framework**. You'll learn to **split** and **scale** data the right way (and the wrong ways that cost you "all points off"), fit your first **linear regression** with scikit-learn, and evaluate it like a professional — R², MAE, bias, and (R)MSE.

## 2.1 Overview: advanced EDA

Module 2.1 does four things: **data reshaping** (long↔wide, group-by, pivot tables — Excel's power moves, done more reliably in Python); **clean time-series** wrangling and feature engineering; and two **dirty data sets** — Connecticut's rooftop-solar installations and Bradley Airport's weather observations, both full of missing values and temporal quirks. These aren't tidy classroom data sets, and that's the point.

## 2.2 Clean financial data: Apple, 1980–2019

Stock prices are the friendliest time series: **one row per trading day** (9,847 of them), with the **adjusted close** as the column of interest. Routine first: convert the date column with **`pd.to_datetime()`** (it goes from `object` to a true datetime — same look, way more functionality), `describe()` the numerics (15¢ to $300 over four decades), and handle the single missing row — with 9,000+ rows and one dirty one, **just drop it**.

Datetime unlocked, engineer features: `.dt.day_name()`, `.dt.month`, `.dt.year`. Then two workhorses that need **no for loop**: **`.diff()`** (raw day-over-day change) and **`.pct_change()`** (percentage change) — instant on 100k rows. Plot the adjusted close (`df.plot.line` or the matplotlib `fig, ax = plt.subplots()` API) and the percent change: volatility hovers around zero while the *trend* hides in the price plot — "don't you wish you bought Apple in 1980?" Group by day-of-week for a story: Fridays average *negative*, Wednesdays lead the winners — maybe buy Tuesday–Thursday.

## 2.3 Slicing by date, subplots & moving averages

Datetimes support **logical slicing**: `df[(df["date"] >= "2019-12-01") & (df["date"] <= "2019-12-31")]` — each condition in round brackets. Put November and December side by side with **`plt.subplots(1, 2)`** (mind a common y-axis so the comparison is honest), auto-format crowded date labels, and use a date formatter to show just the day of month.

For time-series power tools, **set the date as the index** (`df.set_index("date", inplace=True)` — make sure it's a datetime first). The **`np.sign()`** trick turns percent change into −1/+1 days; group by month and *sum* over 30 years: June is statistically miserable, August strong — end-of-quarter dips, start-of-quarter growth. Then **rolling windows**: `.rolling(5).mean()` vs `.rolling(100).mean()` — the 5-day is jumpy, the 100-day is the systemic trend, and **where they cross** hints at buy/sell moments (the seed of the momentum-trading idea). Because both series share the same datetime index, they overlay perfectly.

## 2.4 Long to wide: Connecticut home values

Two ctdata.org exports: **median home value** (169 towns × 8 year-ranges × 4 variables ≈ 5,440 rows) and **educational attainment** (~97,000 rows with gender/level groupings). The wrangling discipline: **back-calculate your row counts**. 5,440 ÷ 8 years ÷ 4 variables = **170** — but Connecticut has 169 towns. Interrogate `unique()` on the town column and there it is: a **"Connecticut" state-total row** lurking in the data. Filter it out, subset one year-range (2006–2010 → 676 rows ÷ 169 = 4 ✓), then chain the filters: variable == "Median Home Value", measurement type == "Number" → one clean row per town. Finish with **`.rename(columns={...}, inplace=True)`** (a dictionary — order doesn't matter) and **`.drop([...], axis=1, inplace=True)`** to shed the now-redundant columns.

## 2.5 Joining it together (and the pivot-table shortcut)

Repeat the recipe for the **ratio-to-state-median** (Stamford ~3× the state median; the min town is 0.56×) and you have two tidy 169-row frames. Now join them — and here's the professional scar tissue: **never blindly concatenate**. Programs (and people) silently shuffle rows; paste-jobs then lie. **Join on a primary key** (town) with `pd.merge(..., how="outer", suffixes=("", "_y"))`, then drop the duplicated `_y` columns with a **regex filter** (careful it doesn't catch `_year`!). Result: one wide, clean, per-town table you could save to CSV and email.

The alternative: **`pd.pivot_table(df_home, values="value", index=["town","variable"], columns="year", aggfunc="mean")`** gets a comparable summary *in one line* — town-by-year home values ready for spaghetti plots of temporal variation. Before saving, **`table.reset_index(inplace=True)`** flattens the grouped index into repeating columns so the CSV comes out clean. Either route works: *whatever gets the job done, correctly.*

## 2.6 PV solar: an absolute mess (and why that's great)

One row per rooftop solar installation in Connecticut (27,665 of them): costs with **dollar signs and commas** (read in as `object` — useless for math), **zip codes missing leading zeros**, dates plus a "Pending" status jammed into the *completed* column, and **trailing/leading whitespace in the column names themselves** (strip it first — or better, replace spaces with underscores). The dirty-data drill:
- `pd.to_datetime(df["date_of_application"])` — pandas infers the format; dashes-and-ISO-order (`2013-10-17`) is your sign it worked.
- The completed column **errors out** — 3,929 rows say "Pending". Fix: **`pd.to_datetime(..., errors="coerce")`** turns unparseable values into `NaN`. Then `isnull().sum()` shows exactly 3,929 — the pendings, accounted for.
- Dropping all incomplete rows is *valid but costly*: you can't analyze rows that no longer exist.

## 2.7 Time-series feature engineering & bulk cleaning

"The future of data science is all text and time series." From one datetime column, engineer: year, month, day, **day-of-week** (0–6), weekday-vs-weekend, even holiday flags. Instantiate them as new columns (`df["application_year"] = df["date_of_application"].dt.year`) and **group by** them: installations per year (771 in 2012 → 1,465 in 2013), mean system size (rising over time — with rising variance). Watch for the **misspecified numeric**: the *average of a zip code* means nothing — some numbers are really labels. Compare **`.size()`** (all rows) vs **`.count()`** (non-null only) per group to *see* data quality — 2017's completed column is short 1,182 rows (the pendings again); bar-plot missing-by-year for the meeting.

Bulk coercion: four currency columns cleaned in a loop — **`.str.replace(",", "").str.replace("$", "")`** then **`pd.to_numeric()`**. Miss a special character and the coercion silently NaNs the column — check your work, fix, re-run. Then the reward: pivot tables by utility (Eversource blue, UI yellow), total installed capacity, contractor league tables.

## 2.8 The general modeling framework

The framework that generalizes to *any* statistical ML or deep-learning model on structured data. Meet **scikit-learn** — the go-to ML library: splitting, scaling, and one-line access to a hundred-plus models. The steps — *close your eyes and repeat them*:
1. **Import packages** (pandas, numpy, matplotlib, seaborn + sklearn)
2. **Read data**
3. **Split** into train and a **holdout** (test) partition — models are pattern-finding machines that will happily *memorize* a data set; the holdout keeps them honest
4. **Scale** — learn the scaling **on train, apply to test** (scaling before splitting **leaks** test information)
5. **Fit the model** — one or two lines
6. **Evaluate** — never a single number: report 3–5 metrics plus a **scatter plot per partition** (regression: points on the 45° line; classification: confusion matrix + classification report with precision/recall, watching for class imbalance)

R² alone can mislead — one terrible prediction can sink it negative (yes, scikit-learn R² can be negative).

## 2.9 How to split your data

`from sklearn.model_selection import train_test_split`. First split **X from y**: `y = df["median_house_value"]`; `X = df.drop("median_house_value", axis=1)` — verify shapes add up (9 cols → 8 + 1). Then the one-liner that assigns all four partitions at once — **order matters**: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)`. Conventions with reasons: capital `X`, lowercase `y` (matches all documentation); **test_size ≤ 0.3** (the model needs enough to learn from); **`shuffle=True`** (default — destroys alphabetical/sequential order the model might "learn"); **`random_state`** pins the exact rows for reproducibility (Dr. Dave numbers his 0, 1, 2… so a for loop can drive systematic cross-validation; "you kind of look like a noob if you use 42").

## 2.10 How to scale your data — theory

Two scalers rule data science. **StandardScaler**: (x − mean) / std — the result reads as *how many standard deviations from the mean* you are. Mean values become **0**; ±3 is far out in the tails (recall the normal heuristics: ~68% within 1σ, ~95% within 2σ; Chebyshev covers the rest of the distributions). It's unbounded — test values beyond train's range scale gracefully toward ±∞. **MinMaxScaler**: (x − min) / (max − min) — maps train data onto **[0, 1]**; easy to spot the min and max, hard to spot the mean (the opposite of StandardScaler). Why scale at all? Unscaled, the model over-attends to whichever column has the biggest dynamic range; scaling gives **every column a fair try**.

## 2.11 Scaling — the right way and two wrong ways

**Right (Experiment 1):** split first, then `scaler = MinMaxScaler()`; **`X_train = scaler.fit_transform(X_train)`** (learns min/max from *train only*); **`X_test = scaler.transform(X_test)`** (applies train's coordinate system). Train's summary stats show exact 0s and 1s; test hovers *near* 0/1 — because train's extremes usually aren't in test. That's correct behavior. (Note the output becomes a NumPy array — column names gone, math faster.)

**Wrong #1:** `fit_transform(X)` *before* splitting — you've leaked test's min/max into the training coordinate system; the model "understands" data it should never have seen, and scores flatter than reality. **Wrong #2** (the well-meaning student's mistake): `fit_transform` on train *and* `fit_transform` again on test — two different coordinate systems, information jumbled, model garbage. The mantra: **fit_transform on X_train, transform on X_test, never touch y.**

## 2.12 Fit a regression model!

The punchline: after all that prep, fitting is **two lines**. `lr = LinearRegression()` then `lr.fit(X_train, y_train)`. Predictions: `train_preds = lr.predict(X_train)` (shape must match `y_train` — 404×1 on Boston Housing's 80% split). Evaluate with readable print statements: **R² 0.75 on train** (≥0.7 is generally respectable, though "good" is domain-specific), similar on test — *similar train/test scores mean you're neither overfitting (memorizing) nor underfitting*. **MAE ≈ 3.3** (thousands of 1970s dollars — interpretable units, no direction). **MSE ≈ 20** (units squared; `squared=False` gives RMSE; outlier-sensitive, so two models can rank differently on MAE vs RMSE — judgment call). Then **confirm visually**: scatter of actual vs predicted with a 45° line — the model nails houses under $40k, misses the top end.

The real assignment: make a copy of the notebook, **delete all the code, and re-type it from a blank page** — headers first, then fill them in. Ten memorized import lines and 15 minutes a day, and in two weeks this is *your* language: "on the job or in the technical interview, it's got to come out of *your* fingers, not mine."

## 2.13 Getting comfortable with regression metrics

Toy example: y runs 10→100; **pred1** systematically underestimates (biased, red dots below the 45° line); **pred2** wiggles around the line (unbiased, blue). Four metrics, four flavors:
- **R²** — scikit-learn defines it as 1 − (model errors / mean-only-model errors). The **mean-only model is your baseline**; beat it and R² → 1, do *worse* than it and R² goes **negative** (a favorite student panic-email — it's not correlation squared). Outlier-sensitive: one awful prediction can sink it. Blue 0.95 vs red 0.81.
- **MAE** — average miss in the problem's units, direction removed by the absolute value. Blue 5 vs red 10; smaller is better.
- **Bias** (mean error) — no sklearn function (write your own: mean of pred − actual). Positive/negative errors cancel; ~0 = unbiased. Red: −10, *systematic* underestimation — now you know the direction. Blue: ~0.
- **MSE / RMSE** — `mean_squared_error(..., squared=True/False)`; squared units, outlier-penalized. Blue wins again.

All four agree here (blue sweeps); in the real world they won't, and *you* choose which metric carries the most weight when you tell your manager which model is best — always `(y_true, y_pred)` in that order.

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **Long to wide (CT data)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/0_EDA_Long%20To%20Wide.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/0_EDA_Long%20To%20Wide.ipynb)
- **Dirty data — CT solar PV** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/1_Dirty%20Data_Solar.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/1_Dirty%20Data_Solar.ipynb)
- **Clean financial time series** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/2_EDA_TimeSeries_Financial.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/2_EDA_TimeSeries_Financial.ipynb)
- **Missing data — airport weather** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/3_Missing%20Data_Weather.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%201_%20Advanced%20EDA/3_Missing%20Data_Weather.ipynb)
- **Splitting & scaling data (right vs wrong)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/0a_Splitting%20and%20Scaling%20Data.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/0a_Splitting%20and%20Scaling%20Data.ipynb)
- **Linear regression — general modeling framework** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/1_Linear_General%20Modeling%20Framework.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/1_Linear_General%20Modeling%20Framework.ipynb)
- **Regression error metrics** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/1a_Regression%20Error%20Metrics.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/1a_Regression%20Error%20Metrics.ipynb)
- **General modeling framework (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/0_General%20Modeling%20Framework_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Week%202_%20Linear%20Models/0_General%20Modeling%20Framework_blank.ipynb)

*Exercises, assignments & extras:*

- **Class exercise — dirty data** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Hybrid_%20%281%29%20Dirty%20Data/Exercise_DirtyData_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Hybrid_%20%281%29%20Dirty%20Data/Exercise_DirtyData_blank.ipynb)
- **Class exercise — classification & regression models** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Hybrid_%20%282%29%20Classification%20and%20Regression%20Modeling/Hybrid_Exercise_Models_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Hybrid_%20%282%29%20Classification%20and%20Regression%20Modeling/Hybrid_Exercise_Models_blank.ipynb)
- **Assignment — dirty data** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Spring%202022/M2_1_DirtyData_Spring2022.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Spring%202022/M2_1_DirtyData_Spring2022.ipynb)
- **Assignment — basic stats models** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Spring%202022/M2_2_BasicStatsModels_Spring2022.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Assignments/Spring%202022/M2_2_BasicStatsModels_Spring2022.ipynb)
- **Group project — food & nutrition (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Group%20Project%201_%20EDA%20and%20Linear%20Models/Spring2022_FoodNutrition/Food%20and%20Nutrition_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Group%20Project%201_%20EDA%20and%20Linear%20Models/Spring2022_FoodNutrition/Food%20and%20Nutrition_blank.ipynb)
- **Group project — NFIRS fire data (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Group%20Project%201_%20EDA%20and%20Linear%20Models/Fall2021_NFIRS/Project_NFIRS_data_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%202_%20Dirty%20Data%20and%20Parametric%20Models/Group%20Project%201_%20EDA%20and%20Linear%20Models/Fall2021_NFIRS/Project_NFIRS_data_blank.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} Overview of M2.1 materials
:class: note dropdown
- Four goals: **reshaping** (long↔wide, group-by, pivot), clean **time series**, and two **dirty data sets**.
- Solar PV installations + Bradley Airport weather — temporal, messy, realistic.
- Not typical structured data sets — each has "a different flavor."
:::

:::{admonition} Clean Financial Data Pt. 1
:class: note dropdown
- One row per trading day; **adjusted close** is the column of record; convert dates with **`pd.to_datetime`**.
- One dirty row in 9,848? **Drop it.**
- **`.diff()`** / **`.pct_change()`** — row-over-row changes with no for loop; `.dt.day_name()` etc. for features.
- Group by day-of-week: **Fridays lose, Wednesdays win** (on 40 years of Apple).
:::

:::{admonition} Clean Financial Data Pt. 2
:class: note dropdown
- Slice by date with logicals (each condition in round brackets); **`plt.subplots(1,2)`** for side-by-side; match y-axes.
- **Set the datetime as index** to unlock time-series functionality.
- `np.sign` + groupby(month).sum() → June bad, August good; quarter-end dips.
- **`.rolling(5)` vs `.rolling(100)`**: jumpy vs systemic; **crossings hint buy/sell**.
:::

:::{admonition} Long to Wide Pt. 1
:class: note dropdown
- ctdata.org: home values (5,440 rows) + education (97k rows) in **long format**.
- **Back-calculate row counts**: 5,440÷8÷4 = 170 ≠ 169 towns → a hidden **"Connecticut" state-total row**.
- Chain subsets (year range → variable → measurement type) into a tidy per-town frame.
- **`.rename(columns={dict})`** + **`.drop([...], axis=1)`**, both `inplace=True`.
:::

:::{admonition} Long to Wide Pt. 2
:class: note dropdown
- **Never blindly concatenate** — rows get silently shuffled; **join on a primary key** (town).
- `pd.merge(..., how="outer", suffixes)` then drop `_y` duplicates via **regex** (careful of `_year`).
- **`pd.pivot_table`** does a comparable summary in one line; **`reset_index()`** before saving to CSV.
- Whatever works — logical subsetting or pivot — as long as it's correct.
:::

:::{admonition} PV Solar Dirty Data Pt. 1
:class: note dropdown
- Real mess: **$ and commas** in numbers (→ `object`), missing leading zeros in zips, whitespace in column names.
- Strip column whitespace first; convert every date you see to **datetime**.
- "Pending" inside a date column breaks conversion → **`errors="coerce"`** → NaN; `isnull().sum()` = 3,929, accounted for.
- Dropping dirty rows is valid but destroys what you could have analyzed.
:::

:::{admonition} PV Solar Dirty Data Pt. 2
:class: note dropdown
- Feature-engineer datetimes: year/month/day, **day-of-week**, weekday/weekend, holidays.
- **`.size()` vs `.count()`** per group exposes missing data by year (2017: 1,182 pendings).
- Zip codes are **labels, not numbers** — a mean zip code is meaningless.
- Bulk-clean currency: `.str.replace(",","")`, `.str.replace("$","")`, `pd.to_numeric` — verify each column.
:::

:::{admonition} Overview of modeling framework
:class: note dropdown
- **scikit-learn** = the go-to ML library: split, scale, 100+ models, friendly API.
- Framework: import → read → **split** → **scale (train-then-test)** → fit → **evaluate**.
- Models can *memorize*; the **holdout** keeps them honest; scaling before splitting = **leakage**.
- Never one metric: 3–5 metrics + scatter (regression) or confusion matrix + precision/recall (classification).
:::

:::{admonition} How to split your data
:class: note dropdown
- `y = df[target]`; `X = df.drop(target, axis=1)` — verify shapes.
- **`train_test_split(X, y, test_size=0.2, random_state=…)`** assigns all four partitions; order: X_train, X_test, y_train, y_test.
- **test_size ≤ 0.3**; `shuffle=True` destroys structural order; `random_state` pins rows for reproducibility.
- Number seeds 0,1,2… to drive CV loops ("42 looks like a noob").
:::

:::{admonition} How to scale your data — theory
:class: note dropdown
- **StandardScaler**: (x−mean)/std — values = σ-distance from mean; mean→0; unbounded.
- **MinMaxScaler**: (x−min)/range — train maps to **[0,1]**; min/max obvious, mean hidden.
- Unscaled data lets the widest-range column dominate; scaling gives **every column a fair try**.
- Learn the scaler on **train**, apply to **test**.
:::

:::{admonition} How to scale your data — implementation
:class: note dropdown
- **Right:** split → `fit_transform(X_train)` → `transform(X_test)`; train hits exact 0/1, test hovers near.
- **Wrong #1:** scale before splitting — leaks test min/max into train.
- **Wrong #2:** `fit_transform` on *both* partitions — two coordinate systems, jumbled data.
- Mantra: **fit_transform train, transform test, never touch y.**
:::

:::{admonition} Fit a regression model!
:class: note dropdown
- Fitting = **two lines**: `lr = LinearRegression()`; `lr.fit(X_train, y_train)`; predict per partition.
- R² 0.75 train ≈ test → not over/underfitting; **MAE** = average miss in real units; RMSE via `squared=False`.
- **Scatter + 45° line** confirms the story (misses the priciest houses).
- Drill: delete all code, re-type from blank — 15 min/day until it's yours.
:::

:::{admonition} Getting comfortable with regression metrics
:class: note dropdown
- **R²** = 1 − model errors / **mean-only baseline** errors — can go **negative**; outlier-sensitive.
- **MAE** = average miss, direction-free; **bias** = mean error (write it yourself), sign = over/under.
- **MSE/RMSE** (`squared=` flag) penalize outliers; metrics can *disagree* between models.
- Always `(y_true, y_pred)`; pick the metric that matches the business problem.
:::

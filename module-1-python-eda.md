# Chapter 1 — Python Bootcamp & EDA

Welcome to **OPIM 3511 — Business Data Analytics II: ML Fundamentals**. The course takes you from Python language basics all the way to tree-based models built **from scratch**, sampling methodologies, model interpretability, and production pipelines. But everything starts here: learning enough Python to be dangerous, then immediately putting it to work on real spreadsheet data — reading files, slicing rows and columns, computing statistics, and telling a story with an **exploratory data analysis (EDA)**. Dr. Dave's philosophy: don't noodle on toy logic puzzles — *"crack into a data set and tell me something about it."*

## 1.1 Welcome to the course

Five modules: (1) Python basics through EDA; (2) advanced EDA and **linear models** — fitting, interpreting, and evaluating classification and regression; (3) **tree-based models from scratch** — decision trees, random forests, boosting, plus hyperparameter tuning; (4) the **essentials to thrive as a data scientist** — sampling methodologies, model interpretability (permutation importance, partial dependence); (5) an engaging closing project. The field evolves fast — every semester the course adds more.

## 1.2 Python building blocks: comments, numbers & math

Two ways to learn Python: the **building blocks** (data types, comments, variable names, data structures) and **getting your hands dirty** with spreadsheet data. Start with the blocks — like any language, get your bearings, *then* experiment wildly. Best practice tip: take a copy of the notebook, **delete all the code cells, and re-type them** while the video plays — do 15 minutes a day and in two weeks it's part of your skill set; eventually the syntax must "come out of your fingertips."

Mechanics: connect the Colab runtime, save the notebook to your Drive, and enjoy the Easter egg — **`import this`** prints the *Zen of Python* ("Explicit is better than implicit… If the implementation is hard to explain, it's probably a bad idea"). **Comments** start with `#` (they format green and don't run). **`print()`** is a function — round brackets, with a **string** inside (red text, quotation marks; `print(hello world)` without quotes makes Python hunt for variables named `hello` and `world`). The three basic data types: **numbers**, **booleans**, and **strings**. Numbers split into **int** (no decimal) and **float** (decimal); one `=` **assigns** (`c = a + b`), two `==` **tests** (`c == 5` → `True`). Arithmetic works like Excel, plus `**` for exponents (`3**2` is 9); only the last expression in a cell prints unless you `print()` each one, and variables persist across cells.

## 1.3 Booleans, strings & legal variable names

**Booleans** are `True`/`False` — logicals. `x == y` tests equality; **`!=`** means *not* equal. Use booleans for sanity checks (did my row count survive that operation?). **Strings** (pandas calls them `object`) live in quotes — single or double, but not mismatched (the IDE red-lines it). `len("hello000")` counts characters; `+` **concatenates** strings — but `"hello" + 2` is a **type mismatch** (how would you add 2 to a word?), while `"hello" + str(2)` or using `len()`'s numeric output works. String tricks mirror Excel: `.upper()`, `.center()`, `.replace()`, `.strip()` (e.g., uppercase every column name in one line — Google it, then apply it). **String substitution** (`%s`, `%d`) exists; Dr. Dave uses it "about three times a year."

**Variable names:** lowercase is always safe; `my_var`, `myVar`, `myvar2` are legal. Illegal: starting with a number (`3myvar`), dashes (`my-var`), spaces (`my var`), and **reserved names** (never name a variable `print`). No periods in names (that's R). Keep names *short* — you'll type `df` a thousand times; you'll regret `my_data_set_number_one`.

## 1.4 Data structures: lists & dictionaries

Two containers, both allowing **mixed data types**:
- A **list** (`[1, 2, 3, "a", "b", "c"]`, square brackets) is sliced **by position** — and **Python counts from zero**. `x[1]` is the *second* element; `x[3:]` starts at index 3 (start included) and runs to the end; `x[:-2]` chops the last two; the **endpoint is not included** in ranges. Out-of-order subsets use list comprehension (later in the course).
- A **dictionary** (`{"chair": 4, "desk": 6}`, curly brackets) stores **key: value** pairs and is sliced **by key** — `fabrication["chair"]` → 4. Order doesn't matter; update by merging in another `{key: value}`.

The trade-off: lists are simple but **fragile** — if your list gets sorted or jumbled, position-based logic silently breaks. Dictionaries don't care about order: have the key, get the value.

## 1.5 Hands-on: reading a spreadsheet & first looks

Now the practical track. The **big-three imports**: `import pandas as pd` (panel data — "Excel on steroids"), `import numpy as np` (numeric Python), `import matplotlib.pyplot as plt` (plots; `from pylab import *` is a quick-and-dirty alternative that dumps everything into the namespace — sloppy but fine here). Read Google's built-in **California Housing** sample (`pd.read_csv(path)`): 17,000 zip-code rows, 9 columns — geography, house age, rooms, population, income, and the target everyone predicts: **median house value**.

First-look ritual, every time: **`df.head()`** (first 5 rows), **`df.tail()`** (last 5), **`df.shape`** (rows, columns — always in that order). Python counts from 0, so 17,000 rows are indexed 0–16,999. For practice, subset the first ten: `df = df[0:10]` (endpoint not included) — overwriting `df` with the smaller frame.

## 1.6 Data types, summary statistics & quantiles

**`df.info()`** is the one-liner that tells you everything: column names and index, **non-null counts** (10 non-null out of 10 rows = no missing data), and each column's **dtype** (all float here — clean on purpose). **`df.describe()`** gives the five-number summary plus friends — count, mean, std, min, 25/50/75 percentiles, max — for **numeric columns only** (no mean of the word "hello"). Read percentiles out loud: *the 25th percentile means 25% of the data lies at or below that value.*

Multiple valid routes to the same statistic — pick one and understand it: `np.mean(df["housing_median_age"])` (work **inside-out**, like order of operations) or `df["housing_median_age"].mean()` (attach the function with the dot). Same for `np.median`, `.quantile()` — and quantiles accept a **list**: `.quantile([0.1, 0.25, 0.5, 0.75, 0.9])` returns them all at once, handy in a meeting. A quick **`boxplot()`** visualizes the IQR; add `plt.show()` to suppress the ugly axis text, plus `ylabel`/`xlabel`/`title` for polish.

## 1.7 Slicing DataFrames: position, condition, loc & iloc

Same slicing ideas as lists, with a twist. By **position**: `df[0:3]` → first three rows, all columns. By **condition**: `df[df["housing_median_age"] > 22]`. Specific columns: a **list inside the brackets** — `df[["housing_median_age", "total_rooms"]]` (any order you like). Then the power tools:
- **`.loc`** = label location — `df.loc[:, "housing_median_age":"total_bedrooms"]` slices column *names*, and (unusually) the **endpoint is included**.
- **`.iloc`** = integer location — `df.iloc[:, 2:4]` (endpoint *not* included) or `df.iloc[:, [3, 2, 4]]` to pick and even **reorder** columns.

Compound conditions need **each logical wrapped in round brackets**, joined by **`&`** (and — restrictive) or **`|`** (or — flexible): `df[(df["housing_median_age"] > 20) & (df["population"] < 1000)]`. Create a new column by just naming it — `df["flag"] = 99` — or as a condition (`np.where`, like Excel's IF) and later `groupby` on it. Style note: Dr. Dave names throwaway variables **`tmp`** — if it matters, it gets a real name.

## 1.8 Boston Housing EDA: three ways to read data

Now the full EDA on **Boston Housing** — 506 neighborhoods, 14 columns (crime, demographics, pollution, tax rate…), target **`medv`** (median house price). Three ways to get data into Colab: (1) **mount your Google Drive** (a pathway to all your files — 12 seconds of clicking, needed for sensitive data); (2) **`!gdown <file-id>`** from a shareable link — downloads a *local copy* to the runtime, no mounting (Dr. Dave's default for class data); (3) **read from a URL** (the raw GitHub content link). Then the ritual: `head()`/`tail()` (note the `n=` keyword), `.shape` (506 × 14), `.columns` (a list you can overwrite), `.dtypes` (mostly floats; `chas`, the Charles-River indicator, is 0/1 int — fine). Missing values: `df.isnull()` returns logicals; `.sum()` counts per column; `.sum().sum()` totals the frame — zero here. Or skip it all: **`df.info()`** shows everything at once (506 non-null everywhere = clean; a 483 would mean drop-or-impute decisions later).

## 1.9 Statistics, percentiles & flag variables

`df.describe()` again — but now *read* it: crime's 25th percentile is 0.08 while its max is 88 (very low-crime neighborhoods *and* very high); `rm` ≈ 3.56–8.78 average rooms per neighborhood. Extract single values with one-liner "zingers": `np.round(df["medv"].mean(), 2)` — inside-out: select column → mean → round (if a one-liner confuses you, break it into three lines until it doesn't). Mean, median, **mode** (yes, there's a `.mode()`), and `.quantile([...])` with a *fired-off list* covering the tails — 0.01, 0.025, 0.05, 0.1 and 0.9, 0.975, 0.99 — because **most data isn't normally distributed**: medv centers at 21 but skews (only 5% at 43+). Don't just report mean ± std; give the median and 25/50/75.

**Flag variables** (indicator variables): `df["flag_medv"] = np.where(df["medv"] <= df["medv"].mean(), 0, 1)` — Excel's IF in Python. Subset by it (`df[df["flag_medv"] == 0]` → 297 rows; remember `==` tests, `=` assigns), combine conditions with `&`/`|` (each in round brackets), and even build a row-count **sanity check** (`tmp.shape[0] == df.shape[0]`) that flags when logic breaks. *(Modeling caveat: never use a flag derived from the target as a feature — that's data leakage.)*

## 1.10 Group-by, pivot tables & correlation

Excel's pivot table, minus the risky drag-and-drop. **`df.groupby("flag_medv").describe()`** lays out the five-number summary of every column *by group*. For tailored queries, **`pd.pivot_table(df, values="crim", index="flag_medv", columns="chas", aggfunc="mean")`** — copy the pattern straight from the **pandas documentation** (that's what it's for) and swap in your columns; result: high-crime far from the Charles River, low-crime beside it. (Tip: since everyone's data frame is called `df`, documentation examples paste right in — another reason not to name yours `my_dataset_1`.)

**Correlation** could not be easier: **`df.corr()`** (Pearson default; **Spearman/Kendall** are robust to outliers and curves — `method="spearman"`). Values run −1…+1 with 1s on the diagonal; the matrix is symmetric. Read the stories: crime ↔ age, crime ↔ pollution; medv correlates strongest with rooms (ignore its correlation with `flag_medv` — that's leakage). Style it like a pro: `df.corr().style.background_gradient(cmap="coolwarm")` — red hot, blue cold, meeting-ready — or a Seaborn heatmap.

## 1.11 Plots: histograms, box plots, KDE & the scatter matrix

Univariate first. **`df.hist()`** makes a histogram for *every* column at once — then civilize it: `plt.show()` kills the axis junk, **`plt.tight_layout()`** un-squishes the grid, `figsize=(8,5)` sizes it (width, height). Single column: `df["crim"].hist(bins=20)` — **you choose the bins**, and the story changes with them; add `plt.title`, `plt.ylabel("Frequency")` (a histogram's y-axis is always frequency), `plt.xlabel`, color. **Box plot** = median + IQR (25/50/75) + whiskers + outliers beyond. **Density (KDE) plot** = a smoothed histogram fitting a probability density — trim impossible regions (crime < 0) with `plt.xlim`.

Bivariate: the **scatter-plot matrix** (`pd.plotting.scatter_matrix(df, figsize=(10,10))`) — all 15 columns at once, histograms (or `diagonal="kde"`) down the diagonal. Dance between the correlation matrix, the summary stats, and this plot to find the graphics worth showing: `medv` vs `lstat` bends like a polynomial; `rm` vs `medv` is the clean linear story. Finish with a single styled `df.plot.scatter(x=..., y=...)`. Then the confidence test: **read in a different data set and repeat the whole analysis** — if you can do this for Boston Housing, you can do it for anything.

:::{admonition} 🔗 Notebooks for this chapter
:class: seealso dropdown

- **Intro to Data Science topics** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/0_Intro%20to%20Data%20Science%20Topics.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/0_Intro%20to%20Data%20Science%20Topics.ipynb)
- **Practical Python programming basics** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/1_Practical_Python%20Programming%20Basics.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/1_Practical_Python%20Programming%20Basics.ipynb)
- **Data types, tables, wrangling & statistics** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/2_DataTypes_Tables_Wrangling%20and%20Statistics.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%201_%20Python%20Bootcamp%20and%20Data%20Wrangling/2_DataTypes_Tables_Wrangling%20and%20Statistics.ipynb)
- **General EDA template** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/0_General_EDA_Template.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/0_General_EDA_Template.ipynb)
- **Boston Housing EDA** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/1_Boston_General_EDA_Template.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/1_Boston_General_EDA_Template.ipynb)
- **EDA on the 500 Cities data** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/2_EDA_and_500_cities.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/2_EDA_and_500_cities.ipynb)

*Exercises, assignments & extras:*

- **EDA template — CA Housing (blank)** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/1_General_EDA_Template_CAHousing_blank.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/1_General_EDA_Template_CAHousing_blank.ipynb)
- **500 Cities — plots** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/3_EDA_and_500cities_plots.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%202_%20Basic%20Plots%20and%20Tables/3_EDA_and_500cities_plots.ipynb)
- **Optional — Boston EDA with Seaborn** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%203%20%28Optional%29_%20Plotly%20and%20Seaborn/0_Boston_General_EDA_Seaborn.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%203%20%28Optional%29_%20Plotly%20and%20Seaborn/0_Boston_General_EDA_Seaborn.ipynb)
- **Optional — Boston EDA with Plotly** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%203%20%28Optional%29_%20Plotly%20and%20Seaborn/1_Boston_General_EDA_Plotly.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Week%203%20%28Optional%29_%20Plotly%20and%20Seaborn/1_Boston_General_EDA_Plotly.ipynb)
- **Assignment — selecting data** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Assignments/Spring%202022/M1_1_SelectingData_Spring2022.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Assignments/Spring%202022/M1_1_SelectingData_Spring2022.ipynb)
- **Assignment — Python EDA** &nbsp; [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Assignments/Spring%202022/M1_2_PythonEDA_Spring2022.ipynb) &nbsp; [GitHub](https://github.com/drdave-teaching/OPIM3511-notebooks/blob/master/Module%201_%20Python%20Bootcamp%20and%20EDA/Assignments/Spring%202022/M1_2_PythonEDA_Spring2022.ipynb)
:::

## 📌 Lecture key points

*Distilled takeaways from the video lectures behind this chapter — click each to expand.*


:::{admonition} Welcome from Dave!
:class: note dropdown
- Five modules: Python/EDA → linear models → **trees from scratch** → data-science essentials (sampling, interpretability) → project.
- The course is refreshed every semester — the field moves fast.
- Goal: confidence with classification *and* regression, plus tuning.
:::

:::{admonition} Intro to Python language (Pt. 1)
:class: note dropdown
- Learn the **building blocks** first, then experiment wildly; re-type the code cells daily until syntax "comes out of your fingertips."
- `#` = comment; `print("string")` — strings need **quotation marks** or Python hunts for variables.
- Numbers: **int** vs **float**; `**` = exponent; `=` assigns, `==` tests.
- Only a cell's last expression prints without `print()`; variables persist across cells.
:::

:::{admonition} Intro to Python language (Pt. 2)
:class: note dropdown
- **Booleans** = True/False; `!=` means not-equal; use logicals as sanity checks.
- **Strings** ("object" in pandas): `len()`, `+` concatenates — but `"hello" + 2` is a **type mismatch**.
- Excel-style string methods: upper, center, replace, strip — one line per job.
- Variable names: no leading digits, dashes, spaces, or reserved words (`print`); short beats long, `_` not `.`.
:::

:::{admonition} Intro to Python language (Pt. 3)
:class: note dropdown
- **List** `[...]` = positional; **Python counts from 0**; start included, endpoint excluded; negatives chop from the right.
- **Dictionary** `{key: value}` = sliced by **key**; order doesn't matter; update by merging pairs.
- Lists are fragile if jumbled — sorted positions silently break logic.
- Both containers accept **mixed data types**.
:::

:::{admonition} Data Wrangling and Tables (Pt. 1)
:class: note dropdown
- Learn by doing something **useful**: read a spreadsheet, slice it, compute stats.
- Imports: `pandas as pd`, `numpy as np`, matplotlib/pylab for plots.
- `pd.read_csv(path)` → California Housing (17k rows × 9 cols); target = median house value.
- Ritual: **`head()` / `tail()` / `.shape`** (rows, columns); subset with `df[0:10]`.
:::

:::{admonition} Data Wrangling and Tables (Pt. 2)
:class: note dropdown
- **`df.info()`**: columns, **non-null counts** (missing-data check), dtypes in one shot.
- **`df.describe()`**: five-number summary + mean/std — numeric columns only.
- Same stat, many routes: `np.mean(df[col])` or `df[col].mean()` — read code **inside-out**.
- `.quantile([...])` takes a list; box plots visualize the IQR; `plt.show()` for clean output.
:::

:::{admonition} Data Wrangling and Tables (Pt. 3)
:class: note dropdown
- Slice by position `df[0:3]`, condition `df[df[col] > 22]`, or column list `df[[c1, c2]]`.
- **`.loc`** = names (endpoint **included**); **`.iloc`** = integer positions (endpoint excluded; lists can reorder).
- Compound conditions: each logical in **round brackets**, joined by **`&`** / **`|`**.
- New columns: `df["new"] = ...`; `tmp` for throwaway variables.
:::

:::{admonition} Boston Housing Pt. 1 (reading data & first looks)
:class: note dropdown
- Three ways in: **mount Drive**, **`!gdown` a shareable link** (downloads local copy — class default), or read a **URL**.
- Boston Housing: 506 neighborhoods × 14 columns; target **`medv`**.
- `head(n=7)`, `.shape`, `.columns` (an overwritable list), `.dtypes`.
- Missing data: `df.isnull().sum()` (per column) or just **`df.info()`** — 506 non-null everywhere = clean.
:::

:::{admonition} Boston Housing Pt. 2 (stats & flag variables)
:class: note dropdown
- Read `describe()` like an analyst: crime 25th pct 0.08 vs max 88 — skew matters; **don't report only mean ± std**.
- One-liners: `np.round(df["medv"].mean(), 2)` — break them apart until they make sense.
- Fire a list of tail percentiles at `.quantile()` (0.01…0.99) to profile the distribution.
- **Flag variables** via `np.where` (Excel IF); `==` vs `=`; row-count sanity checks; leakage warning.
:::

:::{admonition} Boston Housing Pt. 3 (pivot tables & correlation)
:class: note dropdown
- **`groupby(...).describe()`** = five-number summary per group; **`pd.pivot_table`** = Excel pivot with full control.
- Hack the **pandas documentation** examples — everyone's frame is `df`, so they paste right in.
- **`df.corr()`** (Pearson default; **Spearman** robust to outliers/curves); symmetric, 1s on the diagonal.
- Style it: `.style.background_gradient(cmap="coolwarm")` — meeting-ready in one line.
:::

:::{admonition} Boston Housing Pt. 4 (plots)
:class: note dropdown
- **`df.hist()`** plots every column; civilize with `plt.tight_layout()`, `figsize`, `plt.show()`.
- Univariate trio: **histogram** (you pick the bins), **box plot** (median + IQR + whiskers), **KDE** (smoothed histogram).
- **Scatter-plot matrix** (`scatter_matrix`, `diagonal="kde"`) — hunt patterns like the `medv`–`lstat` curve.
- Confidence test: repeat the whole EDA on a **new data set**.
:::

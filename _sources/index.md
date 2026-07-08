<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="118" viewBox="0 0 1000 118" role="img" style="width:100%;height:auto;display:block;margin-bottom:1rem">
<title>OPIM 3511 course banner</title>
<rect x="0" y="0" width="1000" height="118" rx="12" fill="#D4537E"/>
<rect x="0" y="0" width="9" height="118" rx="4.5" fill="#993556"/>
<text x="848" y="96" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="86" font-weight="700" fill="#ED93B1" opacity="0.45">3511</text>
<text x="40" y="50" font-family="Arial, Helvetica, sans-serif" font-size="31" font-weight="700" fill="#ffffff">OPIM 3511</text>
<text x="42" y="78" font-family="Arial, Helvetica, sans-serif" font-size="17" font-weight="400" fill="#FBEAF0">Business Data Analytics II: ML Fundamentals</text>
<text x="42" y="103" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700" fill="#ffffff">Dr. Dave Wanik</text>
<text x="158" y="103" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="400" fill="#FBEAF0">· University of Connecticut</text>
</svg>

# Business Data Analytics II: ML Fundamentals
### A hands-on course companion — OPIM 3511

*by Dave Wanik · University of Connecticut*

:::{admonition} ⚠️ Work in progress
:class: warning
These materials are a **living draft** — actively being written, revised, and expanded from the lecture videos. This is a teaching companion, **not a final or official reference**. It's a work in progress!
:::

---

This book is the readable companion to **OPIM 3511: Business Data Analytics II — ML Fundamentals**,
a hands-on course taught in **Python** with **Google Colab**. The philosophy of the course:
build every core machine-learning algorithm **from scratch first** — decision trees split by
hand, random forests one bootstrap at a time — *then* implement it properly with scikit-learn.
When you know what the code does, the library becomes a power tool instead of a black box.
Each chapter follows a module of the course; each section is a lecture, paired with the
Colab notebooks Dr. Wanik demonstrated live. The narrative is built from the lecture video
transcripts, lightly edited for reading.

> **Taught entirely in Python via Google Colab** — every notebook referenced here is one
> you can open and run for free.

*(This course previously ran at the graduate level as OPIM 5512 "Data Science"; the
material now lives at the undergraduate level as BDA2.)*

## About the course
- **Instructor:** Dave Wanik (dave.wanik@uconn.edu)
- **Format:** Hands-on, code-along · machine learning end-to-end, from scratch and implemented
- **Description:** From Python and EDA through the full **machine-learning recipe** —
  cleaning dirty data, regression and classification, tree-based methods built by hand,
  imbalanced-data techniques, and model interpretation with pipelines.

### Learning objectives
By the end of the course you should be able to:
1. Wrangle real (dirty!) data with **pandas** and perform a structured **EDA**
2. Fit, scale, split, and honestly **evaluate** regression and classification models
3. Explain and build **decision trees, random forests, and gradient boosting** from scratch
4. Handle **imbalanced data** with undersampling, oversampling, and SMOTE
5. **Interpret** models (permutation importance, PDP, Boruta) and productionize with **pipelines**

## How the book is organized
| Ch. | Theme |
|---|---|
| 1 | Python Bootcamp & EDA |
| 2 | Dirty Data & Parametric Models |
| 3 | Feature Engineering & Classification |
| 4 | Tree-Based Methods — from scratch |
| 5 | Imbalanced Data: Sampling & SMOTE |
| 6 | Interpretation, Pipelines & the Art of Modeling |

---

*Build status: chapters are generated from polished lecture transcripts with per-lecture
key points and linked Colab notebooks. Notebooks live at
[drdave-teaching/OPIM3511-notebooks](https://github.com/drdave-teaching/OPIM3511-notebooks).*

# What determines a correct answer on an online mathematics practice platform?

Exploratory analysis, hypothesis testing and simple predictive models on the open **MathE** dataset
(9,546 answers of 372 students from 8 countries to 833 mathematics questions, 2019–2023).

This repository accompanies the article *"What Determines a Correct Answer on an Online Mathematics Practice Platform?
A Student-Level Analysis of the MathE Dataset"*
by Aidar Ormokoev and Mekia Shigute Gaso (Ala-Too International University, Bishkek, Kyrgyzstan).

**Run it online on Kaggle:** https://www.kaggle.com/code/aidarormokoev/mathe-student-level-analysis

## Contents

| File | Description |
|---|---|
| `mathe_analysis.ipynb` | The full analysis: loading, cleaning, descriptive statistics, figures, hypothesis tests (χ², Spearman, Mann–Whitney) and predictive models (logistic regression, random forest, 5-fold CV and GroupKFold by student) |
| `revision_analyses.py` | Analyses added in revision: topics whose 95 % CI excludes the overall share, Kruskal–Wallis test over Portugal, Lithuania and Italy with Holm-corrected pairwise tests, Holm adjustment of the five main tests, cross-validation of M1–M3 without duplicates and with duplicates kept in one fold, Figure S1, and a statsmodels cross-check of the variance components |
| `mixed_model.R` | Mixed-effects logistic regression (lme4) with crossed random intercepts for student and question: variance shares and likelihood-ratio tests for level, topic and country |
| `mixed_model_sensitivity.R` | Sensitivity analyses of the mixed model: refits without duplicate rows, on students and questions with at least ten answers (with and without duplicates), with the small countries pooled, and on Portugal, Lithuania and Italy only, the last two both on all rows and without duplicates (added in v1.2) |
| `requirements.txt` | Python packages needed to run the notebook and `revision_analyses.py` |

## Data

The dataset is **not** included in this repository. It is publicly available under a CC BY 4.0 licence:

- UCI Machine Learning Repository, dataset 1031: https://archive.ics.uci.edu/dataset/1031
- Original DOI: https://doi.org/10.34620/dadosipb/PW3OWY
- Copy on Kaggle (used by the Kaggle notebook): https://www.kaggle.com/datasets/aidarormokoev/mathe-dataset

Dataset article: Azevedo BF, Pacheco MF, Fernandes FP, Pereira AI. *Dataset of mathematics learning and assessment
of higher education students using the MathE platform.* Data in Brief. 2024;53:110236. https://doi.org/10.1016/j.dib.2024.110236

The notebook first looks for a local CSV file (`./MathE dataset.csv`, `./data/*.csv` or the Kaggle input folder)
and otherwise downloads the data from UCI (or Zenodo as a fallback).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook mathe_analysis.ipynb
```

On Kaggle, add the MathE dataset with *Add Input* or enable *Internet* in the notebook settings, then use *Run All*. The English notebook is stored with the outputs of a full run on the MathE data, so all tables and figures can be viewed without running it; *Run All* reproduces them. All random seeds are fixed at 42.

The analyses added in revision are run separately from the notebook:

```bash
python revision_analyses.py "MathE dataset.csv"   # writes output/mathe_clean_for_R.csv and output/figS1_coefficients.png
Rscript mixed_model.R                              # needs R >= 4.0 and install.packages("lme4")
Rscript mixed_model_sensitivity.R
```

## Main findings

- No missing values, but 2,083 rows (21.8 %) are exact duplicates consistent with repeated attempts; two questions had contradictory attributes.
- 46.8 % of answers are correct; advanced questions are answered slightly better than basic ones (50.1 % vs 46.1 %, Cramér's V = 0.031).
- Country differences are largely driven by repeated attempts and single very active students (V = 0.133 → 0.054 without duplicates).
- Student activity is not associated with accuracy (Spearman ρ = 0.04, p = 0.49).
- In a mixed-effects logistic regression, students account for 22 % of the latent variance and questions for 3 %; level (p = 0.13) and country (p = 0.055) are no longer significant, topic is (p < 0.001).
- Question, topic and country features predict correctness only weakly (ROC-AUC ≈ 0.6); adding the student's identity raises it to 0.71 (0.66 without duplicate rows, 0.68 with duplicates kept in one fold).

## Licence

The code in this repository is released under the MIT licence (see `LICENSE`). The MathE dataset is licensed separately under CC BY 4.0 by its authors.

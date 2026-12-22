"""Additional analyses for the revised MathE article (run after, and independent of, mathe_analysis.ipynb).

Usage:  python revision_analyses.py ["path/to/MathE dataset.csv"]
Then:   Rscript mixed_model.R            (mixed-effects logistic regression, lme4)

The script repeats the cleaning steps of the notebook and computes:
  1. topics whose 95 % Wilson CI lies entirely below / above the overall share of correct answers;
  2. Kruskal-Wallis test over the three countries with at least 30 students, with pairwise
     Mann-Whitney tests (Holm-adjusted) and effect sizes;
  3. Holm adjustment of the five main hypothesis tests;
  4. cross-validation of models M1-M3 (a) on the de-duplicated data and (b) with all copies of a
     duplicated row kept in the same fold;
  5. Figure S1 (logistic-regression coefficients of M1) with readable labels;
  6. a Python cross-check of the variance components (statsmodels, variational Bayes);
and writes output/mathe_clean_for_R.csv for mixed_model.R. All random seeds are 42.
"""
import glob, os, sys, warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("output", exist_ok=True)

# ---------- loading and cleaning (same steps as in the notebook) ----------
def find_csv():
    if len(sys.argv) > 1:
        return sys.argv[1]
    files = [f for p in ["/kaggle/input/**/*.csv", "./*.csv", "./data/*.csv"] for f in glob.glob(p, recursive=True)]
    files = [f for f in files if "mathe" in os.path.basename(f).lower()] or files
    if not files:
        sys.exit("MathE CSV not found: pass its path as an argument")
    return files[0]

def read_any(path):
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the file")

df = read_any(find_csv())
df.columns = (df.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
df = df.rename(columns={"id_question": "question_id", "type_of_answer": "correct", "question_keywords": "keywords"})
for c in ["student_country", "question_level", "topic", "subtopic", "keywords"]:
    df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
df["question_level"] = df["question_level"].str.capitalize()
df["student_country"] = df["student_country"].str.title()
df["student_id"] = df["student_id"].astype(int).astype(str)
df["question_id"] = df["question_id"].astype(int).astype(str)
df["correct"] = df["correct"].astype(int)
for col in ["topic", "subtopic", "question_level"]:   # questions with contradictory attributes -> most frequent value
    mode = df.groupby("question_id")[col].agg(lambda s: s.value_counts().index[0])
    df[col] = df["question_id"].map(mode)
dedup_all = df.drop_duplicates()                       # exact duplicates of the cleaned rows
print(f"Rows: {len(df)}, without exact duplicates: {len(dedup_all)}")
overall = df["correct"].mean()
student = df.groupby("student_id").agg(country=("student_country", "first"), n_answers=("correct", "size"),
                                       accuracy=("correct", "mean")).reset_index()

# ---------- 1. topics clearly below / above the overall share ----------
print(f"\n1. Topics whose 95 % Wilson CI excludes the overall share ({overall:.3f})")
tp = df.groupby("topic")["correct"].agg(answers="size", correct="sum")
tp["share"] = tp["correct"] / tp["answers"]
tp["lo"], tp["hi"] = proportion_confint(tp["correct"], tp["answers"], method="wilson")
tp["position"] = np.where(tp["hi"] < overall, "below", np.where(tp["lo"] > overall, "above", "includes mean"))
print(tp.sort_values("share").round(3).to_string())

# ---------- 2. countries with at least 30 students ----------
print("\n2. Student-level comparison of countries with >= 30 students (students with >= 5 answers)")
big = [c for c, n in student["country"].value_counts().items() if n >= 30]
s5 = student[student["n_answers"] >= 5]
groups = {c: s5.loc[s5["country"] == c, "accuracy"] for c in big}
for c, g in groups.items():
    print(f"  {c}: n = {len(g)}, median = {g.median():.3f} "
          f"(all students: {student.loc[student.country == c, 'accuracy'].median():.3f})")
H, p_kw = stats.kruskal(*groups.values())
n, k = sum(len(g) for g in groups.values()), len(groups)
print(f"  Kruskal-Wallis H = {H:.2f}, df = {k - 1}, p = {p_kw:.4g}, epsilon^2 = {H / ((n ** 2 - 1) / (n + 1)):.3f}")
pairs = []
for a, b in combinations(big, 2):
    u, p = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
    ps = u / (len(groups[a]) * len(groups[b]))
    pairs.append([a, b, u, p, ps, 2 * ps - 1])
pw = pd.DataFrame(pairs, columns=["A", "B", "U", "p", "P(A>B)", "rank-biserial r"])
pw["p (Holm)"] = multipletests(pw["p"], method="holm")[1]
print(pw.round(4).to_string(index=False))

# ---------- 3. Holm adjustment of the five main tests ----------
print("\n3. Main hypothesis tests with Holm adjustment")
def chi2(col):
    c2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df[col], df["correct"]))
    return c2, p
p_main = {"H1 level": chi2("question_level")[1], "H2 country": chi2("student_country")[1],
          "H3 topic": chi2("topic")[1],
          "H4 activity": stats.spearmanr(s5["n_answers"], s5["accuracy"])[1], "H5 countries (KW)": p_kw}
holm = multipletests(list(p_main.values()), method="holm")
print(pd.DataFrame({"p": p_main.values(), "p (Holm)": holm[1], "rejected": holm[0]}, index=p_main.keys()).to_string())

# ---------- 4. predictive models without the influence of duplicates ----------
print("\n4. Cross-validated ROC-AUC (mean +- SD over 5 folds)")
base = ["student_country", "question_level", "topic", "subtopic"]
cols = base + ["question_id", "student_id"]
def model(feats, clf):
    return Pipeline([("pre", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), feats)])), ("m", clf)])
lr = lambda C=1.0: LogisticRegression(max_iter=3000, C=C)
specs = {"M1 logistic regression": (base, lr()),
         "M1 random forest": (base, RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1)),
         "M2 + question": (base + ["question_id"], lr(0.5)),
         "M3 + question + student": (cols, lr(0.5))}
dd = df[cols + ["correct"]].drop_duplicates()
dup_group = df.groupby(cols + ["correct"]).ngroup()     # all copies of a row share one group
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
settings = {"all rows, random folds": (df[cols], df["correct"], skf, None),
            "de-duplicated rows": (dd[cols], dd["correct"], skf, None),
            "duplicates in the same fold": (df[cols], df["correct"], sgkf, dup_group)}
rows = []
for name, (feats, clf) in specs.items():
    row = {"model": name}
    for sname, (X, y, cv, g) in settings.items():
        r = cross_validate(model(feats, clf), X.astype(str), y, cv=cv, groups=g, scoring="roc_auc")
        row[sname] = f"{r['test_score'].mean():.3f} ± {r['test_score'].std():.3f}"
    rows.append(row)
print(f"  de-duplicated rows: {len(dd)}, share correct {dd['correct'].mean():.3f}")
print(pd.DataFrame(rows).set_index("model").to_string())

# ---------- 5. Figure S1 with readable labels ----------
X = df[base].astype(str)
m1 = model(base, lr()).fit(X, df["correct"])
names = m1.named_steps["pre"].get_feature_names_out()
pretty = {"student_country": "Country", "question_level": "Level", "topic": "Topic", "subtopic": "Subtopic"}
def label(n):
    n = n.replace("oh__", "")
    for k, v in pretty.items():
        if n.startswith(k + "_"):
            return f"{v}: {n[len(k) + 1:]}"
    return n
coef = pd.Series(m1.named_steps["m"].coef_[0], index=[label(n) for n in names]).sort_values()
top = pd.concat([coef.head(10), coef.tail(10)])
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top.index, top.values, color=["#f47230" if v < 0 else "#257de0" for v in top.values])
ax.axvline(0, color="#333333", lw=1)
ax.set_xlabel("Logistic-regression coefficient (log-odds)")
ax.set_title("Largest coefficients of model M1", fontweight="bold")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("output/figS1_coefficients.png", dpi=200)
print("\n5. Figure S1 saved to output/figS1_coefficients.png")

# ---------- 6. data for mixed_model.R and a Python cross-check ----------
df[["student_id", "question_id", "correct", "question_level", "topic", "student_country"]].to_csv(
    "output/mathe_clean_for_R.csv", index=False)
print("\n6. output/mathe_clean_for_R.csv written; variance components by variational Bayes (statsmodels):")
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
vb = BinomialBayesMixedGLM.from_formula("correct ~ 1", {"student": "0 + C(student_id)", "question": "0 + C(question_id)"},
                                        df).fit_vb()
sd = np.exp(vb.vcp_mean)
var = sd ** 2
print(f"  SD student = {sd[0]:.3f}, SD question = {sd[1]:.3f}; latent-scale shares: "
      f"student {var[0] / (var.sum() + np.pi ** 2 / 3):.3f}, question {var[1] / (var.sum() + np.pi ** 2 / 3):.3f}")

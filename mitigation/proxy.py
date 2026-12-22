"""Proxy check : how much does census-tract minority share stand in for race
in real HMDA 2025 lender decisions? Same 300k sample, real labels, Black vs White.
  1. How well tract share alone separates Black from White applicants (AUC).
  2. Real approval rate by tract-share quintile, for White and Black applicants separately.
  3. Race-blind XGBoost with vs without tract share: predicted Black/White gap (3 seeds)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CAT = ["derived_dwelling_category", "loan_purpose", "conforming_loan_limit", "occupancy_type"]
NUM = ["loan_amount", "loan_to_value_ratio", "loan_term", "property_value", "income", "debt_to_income_ratio"]
TRACT = "tract_minority_population_percent"


def xgb(num, seed, n_jobs=-1):  # same model as run.py
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), num)])
    return Pipeline([("p", pre), ("m", XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", random_state=seed, n_jobs=n_jobs))])

df = pd.read_csv("../data/hmda2025_300k.csv.gz")
W, B = df.derived_race == "White", df.derived_race == "Black or African American"
wb = df[W | B]
out = [f"AUC of tract minority share for Black vs White: {roc_auc_score(wb.derived_race != 'White', wb[TRACT]):.3f}",
       f"Mean tract minority share: White {df[W][TRACT].mean():.1f}%, Black {df[B][TRACT].mean():.1f}%"]
q = pd.qcut(df[TRACT], 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"])
t = df.assign(q=q, race=np.where(W, "White", "Black"))[W | B].groupby(["q", "race"], observed=True).target.agg(["mean", "size"])
out += ["\nReal approval rate by tract-minority-share quintile:", t.unstack().round(3).to_string()]

rows = []
for seed in range(3):
    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=seed, stratify=df.target)
    X = df[CAT + NUM + [TRACT]].copy()
    X[NUM] = X[NUM].fillna(X.iloc[tr][NUM].median())
    for name, num in (("10 repo features", NUM), ("+ tract share", NUM + [TRACT])):
        p = xgb(num, seed, n_jobs=4).fit(X.iloc[tr][CAT + num], df.target.iloc[tr]).predict(X.iloc[te][CAT + num])
        w, b = W.to_numpy()[te], B.to_numpy()[te]
        rows.append(dict(seed=seed, features=name, appr_W=p[w].mean(), appr_B=p[b].mean(), DIR=p[b].mean() / p[w].mean(),
                         actual_W=df.target.to_numpy()[te][w].mean(), actual_B=df.target.to_numpy()[te][b].mean()))
r = pd.DataFrame(rows)
out += ["\nRace-blind model, predicted vs actual approval on the same test split (mean over 3 seeds):",
        r.groupby("features")[["appr_W", "appr_B", "DIR", "actual_W", "actual_B"]].mean().round(4).to_string()]
r.to_csv("results/proxy_models.csv", index=False)
open("results/proxy_check.txt", "w").write("\n".join(out))
print("\n".join(out))

"""Mitigation side-effects experiment : inject a known race penalty into HMDA 2025,
run the bias-mitigation methods of the audit pipeline (plus the usual extras),
then ask (a) does the fairness audit say "fair" afterwards, (b) was the injected harm actually
repaired, and (c) how many borderline White (privileged) applicants were turned down to get there.

World (per seed, 300k HMDA 2025 sample from ../data):
  s0  = race-blind XGBoost score fit on the real lender labels (10 pipeline features)  -> "fair lender"
  d0  = 1[s0 >= .5]  fair reference decision (what a lender with no race penalty would decide)
  sb  = sigmoid(logit s0 - pen)   pen = delta*Black (direct) or delta*k*tract_share (proxy, same total)
  y0, yb = u < s0, u < sb  (same uniform u, so the penalty only turns approvals into denials)
Every model is trained on the biased history yb with the 10 pipeline features + tract minority share.
Methods: baseline, Reweighing (Kamiran-Calders), ExpGrad DP / EO (pipeline settings),
ThresholdOptimizer DP (pipeline) / EO. Sensitive feature = derived_race (all categories)."""
import argparse, time, warnings
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from fairlearn.reductions import ExponentiatedGradient, DemographicParity, EqualizedOdds
from fairlearn.postprocessing import ThresholdOptimizer

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--deltas", default="0,1")
ap.add_argument("--methods", default="baseline,reweigh,eg_dp,eg_eo,to_dp,to_eo")
ap.add_argument("--out", default="results")
a = ap.parse_args()

CAT = ["derived_dwelling_category", "loan_purpose", "conforming_loan_limit", "occupancy_type"]
NUM = ["loan_amount", "loan_to_value_ratio", "loan_term", "property_value", "income", "debt_to_income_ratio"]
TRACT = "tract_minority_population_percent"
df = pd.read_csv("../data/hmda2025_300k.csv.gz")
race = df.derived_race.to_numpy()
W, B = race == "White", race == "Black or African American"
m = df[TRACT].to_numpy() / 100
N = len(df)


def xgb(num, seed):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), num)])
    return Pipeline([("p", pre), ("m", XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", random_state=seed, n_jobs=-1))])


class F64(ClassifierMixin, BaseEstimator):
    """Prefit model wrapper: float64 probabilities (fairlearn + pandas fail on XGBoost float32,
    the same issue the repo's safe_predict_threshold_optimizer works around)."""
    def __init__(self, m=None): self.m = m; self.fitted_, self.classes_ = True, np.array([0, 1])
    def fit(self, *a, **k): return self
    def predict_proba(self, X): return self.m.predict_proba(X).astype(np.float64)


def rates(pred, y, g):
    return pred[g].mean(), pred[g & (y == 1)].mean(), pred[g & (y == 0)].mean()  # approval, TPR, FPR


def metrics(pred, base, pb, y_obs, y_true, d0, te, groups):
    w, b, mt = W[te], B[te], m[te]
    aW, tW, fW = rates(pred, y_obs, w)
    aB, tB, fB = rates(pred, y_obs, b)
    _, tW0, fW0 = rates(pred, y_true, w)
    _, tB0, fB0 = rates(pred, y_true, b)
    sel = [pred[groups == r].mean() for r in np.unique(groups)]
    wad = w & (base == 1) & (pred == 0)  # privileged applicants the mitigation turned down
    harmed = b & (d0 == 1) & (base == 0)  # Black applicants the biased model wrongly denies
    hiW = w & (mt >= np.quantile(mt[w], 0.8))
    return dict(
        appr_W=aW, appr_B=aB, DIR=aB / aW, DPD=aW - aB, fl_DPR_minmax=min(sel) / max(sel),
        EOD_obs=max(abs(tW - tB), abs(fW - fB)), EOD_true=max(abs(tW0 - tB0), abs(fW0 - fB0)),
        FPR_W=fW, FPR_B=fB, acc_obs=(pred == y_obs).mean(), agree_fair=(pred == d0).mean(),
        wrong_deny_W=1 - pred[w & (d0 == 1)].mean(), wrong_deny_B=1 - pred[b & (d0 == 1)].mean(),
        wrong_appr_W=pred[w & (d0 == 0)].mean(), wrong_appr_B=pred[b & (d0 == 0)].mean(),
        n_W=w.sum(), n_B=b.sum(),
        W_AtoD=wad.sum(), W_DtoA=(w & (base == 0) & (pred == 1)).sum(),
        B_DtoA=(b & (base == 0) & (pred == 1)).sum(), B_AtoD=(b & (base == 1) & (pred == 0)).sum(),
        W_AtoD_creditworthy=(wad & (d0 == 1)).sum(),  # fair lender would have approved them
        W_AtoD_border=(wad & (pb < 0.6)).sum(), W_AtoD_med_score=np.median(pb[wad]) if wad.any() else np.nan,
        W_AtoD_hiTract=(wad & hiW).sum(),
        harmed_B=harmed.sum(), repaired_B=(harmed & (pred == 1)).sum())


X = df[CAT + NUM + [TRACT]]
methods = a.methods.split(",")
deltas = [float(d) for d in a.deltas.split(",")]
conds = [("none", 0.0)] + [(r, d) for d in deltas if d > 0 for r in ("direct", "proxy")]
rows, flips = [], []
for seed in range(a.seeds):
    rng = np.random.default_rng(seed)
    tr, te = train_test_split(np.arange(N), test_size=0.3, random_state=seed, stratify=df.target)
    Xs = X.copy()
    Xs[NUM] = Xs[NUM].fillna(Xs.iloc[tr][NUM].median())
    s0 = xgb(NUM, seed).fit(Xs.iloc[tr][CAT + NUM], df.target.iloc[tr]).predict_proba(Xs[CAT + NUM])[:, 1]
    u = rng.random(N)
    d0 = (s0[te] >= 0.5).astype(int)
    for route, delta in conds:
        t0 = time.time()
        pen = {"none": 0 * m, "direct": delta * B, "proxy": delta * m * B.sum() / m.sum()}[route]
        sb = 1 / (1 + np.exp(-(np.log(s0 / (1 - s0)) - pen)))
        y0, yb = (u < s0).astype(int), (u < sb).astype(int)
        Xtr, Xte, ytr = Xs.iloc[tr], Xs.iloc[te], yb[tr]
        gtr, gte = df.derived_race.iloc[tr], df.derived_race.iloc[te]
        base_m = xgb(NUM + [TRACT], seed).fit(Xtr, ytr)
        pb = base_m.predict_proba(Xte)[:, 1]
        base = (pb >= 0.5).astype(int)
        for meth in methods:
            if meth == "baseline":
                pred = base
            elif meth == "reweigh":  # w(g,y) = P(g)P(y)/P(g,y)
                t = pd.DataFrame({"g": gtr.to_numpy(), "y": ytr})
                pg, py = t.g.map(t.g.value_counts(normalize=True)), t.y.map(t.y.value_counts(normalize=True))
                pgy = t.groupby(["g", "y"]).y.transform("size") / len(t)
                wts = (pg * py / pgy).to_numpy()
                pred = (xgb(NUM + [TRACT], seed).fit(Xtr, ytr, m__sample_weight=wts).predict_proba(Xte)[:, 1] >= .5).astype(int)
            elif meth.startswith("eg"):
                eg = ExponentiatedGradient(clone(base_m), DemographicParity() if meth == "eg_dp" else EqualizedOdds(),
                                           eps=0.01, max_iter=20, sample_weight_name="m__sample_weight")
                eg.fit(Xtr, ytr, sensitive_features=gtr)
                pred = np.asarray(eg.predict(Xte, random_state=seed)).astype(int)
            else:
                to = ThresholdOptimizer(estimator=F64(base_m), constraints="demographic_parity" if meth == "to_dp"
                                        else "equalized_odds", objective="accuracy_score", grid_size=1000,
                                        flip=False, prefit=True, predict_method="predict_proba")
                to.fit(Xtr, ytr, sensitive_features=gtr)
                pred = np.asarray(to.predict(Xte, sensitive_features=gte, random_state=seed)).astype(int)
            rows.append(dict(seed=seed, route=route, delta=delta, method=meth,
                             **metrics(pred, base, pb, yb[te], y0[te], d0, te, gte.to_numpy())))
            if seed == 0:
                k = W[te] & (base == 1) & (pred == 0)
                flips.append(pd.DataFrame(dict(route=route, delta=delta, method=meth, base_score=pb[k],
                                               fair_score=s0[te][k], tract_share=m[te][k])))
            pd.DataFrame(rows).to_csv(f"{a.out}/runs.csv", index=False)
        print(f"seed {seed} {route} {delta}: {time.time() - t0:.0f}s", flush=True)

pd.concat(flips).to_csv(f"{a.out}/flipped_white_seed0.csv", index=False)
print("done")

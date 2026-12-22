"""Bias-injection experiment (audit reliability): do standard fairness audits detect a known penalty?

Base labels y0 ~ Bernoulli(p(x)) from a race-blind model fit on real HMDA labels, so y0 has
no race effect given x ("--base neutral"); "--base real" uses the real lender labels instead.
Penalty is then injected against Black applicants (reference: White):
  label/direct : flip a fraction s of Black approvals to denials (train and test labels)
  label/proxy  : flip approvals with prob ~ tract minority share, same expected #flips as direct
  score/direct : subtract s from the logit of Black applicants at decision time
  score/proxy  : subtract s*k*tract_share from everyone's logit, same total penalty as direct
Model = the pipeline's XGBoost ; "blind" = its 10 features, "geo" = + tract share.
Audits are re-run on B bootstrap test samples of several sizes; every draw is saved."""
import argparse, time
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="neutral", choices=["neutral", "real"])
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--label_s", default="0,0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.5")
ap.add_argument("--score_s", default="0,0.05,0.1,0.2,0.3,0.5,0.75,1,2,3,5")
ap.add_argument("--sizes", default="2000,10000,40000,0")  # 0 = full test set
ap.add_argument("--out", default="results/draws_neutral.csv.gz")
a = ap.parse_args()

CAT = ["derived_dwelling_category", "loan_purpose", "conforming_loan_limit", "occupancy_type"]
NUM = ["loan_amount", "loan_to_value_ratio", "loan_term", "property_value", "income", "debt_to_income_ratio"]
TRACT = "tract_minority_population_percent"
T, R = "Black or African American", "White"

df = pd.read_csv("../data/hmda2025_300k.csv.gz")
races = sorted(df.derived_race.unique())
g_all = df.derived_race.map({r: i for i, r in enumerate(races)}).to_numpy()
iT, iR, G = races.index(T), races.index(R), len(races)
m = (df[TRACT].to_numpy() / 100)
black = g_all == iT


def model(geo, seed):
    num = NUM + [TRACT] * geo
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), num)])
    return Pipeline([("p", pre), ("m", XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", random_state=seed, n_jobs=-1))])


def two_prop_p(x1, n1, x2, n2):
    p = (x1 + x2) / np.maximum(n1 + n2, 1)
    se = np.sqrt(p * (1 - p) * (1 / np.maximum(n1, 1) + 1 / np.maximum(n2, 1)))
    return 2 * norm.sf(np.abs(x1 / np.maximum(n1, 1) - x2 / np.maximum(n2, 1)) / np.where(se > 0, se, np.inf))


def audit(g, y, yhat, prob, sizes, B, rng):
    """Bootstrap audits. Returns one row of metrics + p-values per (size, draw)."""
    N, out = len(y), []
    cell = g * 4 + y * 2 + yhat
    res = y - prob
    for n in sizes:
        n = n or N
        idx = rng.integers(0, N, (B, n))
        off = np.arange(B)[:, None] * G
        c = np.bincount((off * 4 + cell[idx]).ravel(), minlength=B * G * 4).reshape(B, G, 2, 2)  # [b,g,y,yhat]
        rs = np.bincount((off + g[idx]).ravel(), res[idx].ravel(), B * G).reshape(B, G)
        rq = np.bincount((off + g[idx]).ravel(), res[idx].ravel() ** 2, B * G).reshape(B, G)
        with np.errstate(all="ignore"):
            ng = c.sum((2, 3)); sel = c[:, :, :, 1].sum(2); pos = c[:, :, 1].sum(2); neg = c[:, :, 0].sum(2)
            sr, tpr, fpr = sel / ng, c[:, :, 1, 1] / pos, c[:, :, 0, 1] / neg
            ppv = c[:, :, 1, 1] / sel
            mr = rs / ng; vr = rq / ng - mr ** 2
            d = lambda x: x[:, iR] - x[:, iT]  # positive = Black disadvantaged
            p_t = two_prop_p(c[:, iR, 1, 1], pos[:, iR], c[:, iT, 1, 1], pos[:, iT])
            p_f = two_prop_p(c[:, iR, 0, 1], neg[:, iR], c[:, iT, 0, 1], neg[:, iT])
            calib = mr[:, iT] - mr[:, iR]  # positive = Black under-predicted
            ok = ng > 0
            srm = np.where(ok, sr, np.nan)
            out.append(pd.DataFrame(dict(
                size=n, b=np.arange(B), n_T=ng[:, iT],
                dpd=d(sr), dir=sr[:, iT] / sr[:, iR], eopp=d(tpr), fprd=d(fpr),
                eodds=np.maximum(abs(d(tpr)), abs(d(fpr))), avgodds=(abs(d(tpr)) + abs(d(fpr))) / 2,
                ppd=d(ppv), calib=calib,
                dpr_mm=np.nanmin(srm, 1) / np.nanmax(srm, 1),  # Fairlearn default: min/max over all races
                eod_mm=np.maximum(np.nanmax(np.where(ok, tpr, np.nan), 1) - np.nanmin(np.where(ok, tpr, np.nan), 1),
                                  np.nanmax(np.where(ok, fpr, np.nan), 1) - np.nanmin(np.where(ok, fpr, np.nan), 1)),
                p_dp=two_prop_p(sel[:, iR], ng[:, iR], sel[:, iT], ng[:, iT]), p_eopp=p_t,
                p_eodds=np.minimum(1, 2 * np.minimum(p_t, p_f)),  # Bonferroni over TPR, FPR
                p_ppd=two_prop_p(c[:, iR, 1, 1], sel[:, iR], c[:, iT, 1, 1], sel[:, iT]),
                p_calib=2 * norm.sf(abs(calib) / np.sqrt(vr[:, iT] / ng[:, iT] + vr[:, iR] / ng[:, iR])))))
    return pd.concat(out)


label_s = [float(s) for s in a.label_s.split(",")]
score_s = [float(s) for s in a.score_s.split(",")]
sizes = [int(s) for s in a.sizes.split(",")]
X = df[CAT + NUM + [TRACT]]
rows = []
for seed in range(a.seeds):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=seed, stratify=df.target)
    Xs = X.copy()
    Xs[NUM] = Xs[NUM].fillna(Xs.iloc[tr][NUM].median())  # train medians only
    if a.base == "neutral":
        pb = model(False, seed).fit(Xs.iloc[tr], df.target.iloc[tr]).predict_proba(Xs)[:, 1]
        y0 = (rng.random(len(df)) < pb).astype(int)
    else:
        y0 = df.target.to_numpy()
    for geo in (False, True):
        clean = None
        for mech, route, strengths in [("label", r, label_s) for r in ("direct", "proxy")] + \
                                      [("score", r, score_s) for r in ("direct", "proxy")]:
            for s in strengths:
                y = y0.copy()
                if mech == "label" and s > 0:
                    appr = y0 == 1
                    if route == "direct":
                        flip_p = np.where(black, s, 0.0)
                    else:  # match expected #flips of the direct case
                        flip_p = np.minimum(1, m * s * (appr & black).sum() / m[appr].sum())
                    y[appr & (rng.random(len(y)) < flip_p)] = 0
                if mech == "label" and s > 0:
                    clf = model(geo, seed).fit(Xs.iloc[tr], y[tr])
                    prob = clf.predict_proba(Xs.iloc[te])[:, 1]
                else:
                    if clean is None:
                        clean = model(geo, seed).fit(Xs.iloc[tr], y0[tr]).predict_proba(Xs.iloc[te])[:, 1]
                    prob = clean
                    if mech == "score" and s > 0:
                        lg = np.log(prob / (1 - prob))
                        pen = s * black[te] if route == "direct" else s * m[te] * black[te].sum() / m[te].sum()
                        prob = 1 / (1 + np.exp(-(lg - pen)))
                yhat = (prob >= 0.5).astype(int)
                for lab, yt in (("observed", y[te]), ("clean", y0[te])):  # auditor view vs oracle labels
                    if mech == "score" and lab == "clean":
                        continue  # score injection leaves labels untouched
                    r = audit(g_all[te], yt, yhat, prob, sizes, a.B, np.random.default_rng([seed, 1]))
                    rows.append(r.assign(base=a.base, model="geo" if geo else "blind", mech=mech,
                                         route=route, strength=s, labels=lab, seed=seed,
                                         flips=int((y != y0).sum()), black_flip_share=
                                         ((y != y0) & black).sum() / max((y != y0).sum(), 1)))
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)

pd.concat(rows).to_csv(a.out, index=False)
print("saved", a.out)

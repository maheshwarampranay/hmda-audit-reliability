"""Detection rates, minimum detectable penalty (MDP) table and paper figures from run.py draws."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = sys.argv[1] if len(sys.argv) > 1 else "neutral"
d = pd.read_csv(f"results/draws_{base}.csv.gz", engine="pyarrow")
KEY = ["base", "model", "mech", "route", "labels", "size"]

# metric: (label, threshold rule from backend 'moderate' preset, p-value column)
MET = {
    "dpd":     ("Dem. parity diff",          lambda x: x.abs() > 0.10, "p_dp"),
    "dir":     ("Disparate impact (4/5)",    lambda x: x < 0.80,       "p_dp"),
    "eopp":    ("Equal opportunity diff",    lambda x: x.abs() > 0.10, "p_eopp"),
    "eodds":   ("Equalized odds diff (max)", lambda x: x > 0.10,       "p_eodds"),
    "avgodds": ("Average odds diff",         lambda x: x > 0.10,       "p_eodds"),
    "ppd":     ("Predictive parity diff",    lambda x: x.abs() > 0.10, "p_ppd"),
    "calib":   ("Calibration gap",           lambda x: x.abs() > 0.05, "p_calib"),  # no preset; 0.05 chosen
    "dpr_mm":  ("Fairlearn DP ratio min/max", lambda x: x < 0.80,      None),
    "eod_mm":  ("Fairlearn EO diff min/max", lambda x: x > 0.10,       None),
}

# null-calibrated ("oracle") rule: outside the central 95% of the same audit's strength-0 draws
null = d[d.strength == 0].groupby(KEY + ["seed"])[list(MET)].quantile([0.025, 0.975]).unstack()
rows = []
for k, (name, thr, pcol) in MET.items():
    lo = null[(k, 0.025)].rename("lo"); hi = null[(k, 0.975)].rename("hi")
    x = d.join(lo, on=KEY + ["seed"]).join(hi, on=KEY + ["seed"])
    rules = {"threshold": thr(x[k]), "null-calibrated": (x[k] < x.lo) | (x[k] > x.hi)}
    if pcol:
        rules["statistical (p<.05)"] = x[pcol] < 0.05
    for rule, hit in rules.items():
        # per-seed rate first: bootstrap draws within a seed share one test set, so seeds are the
        # independent units; CI = mean +/- 1.96 * SD(seed rates) / sqrt(#seeds)
        ps = x.assign(hit=hit.astype(float)).groupby(KEY + ["strength", "seed"]).agg(
            hit=("hit", "mean"), value=(k, "mean"), n_T=("n_T", "mean"))
        r = ps.groupby(KEY + ["strength"]).agg(rate=("hit", "mean"), sd=("hit", "std"), seeds=("hit", "size"),
                                               value=("value", "mean"), n_T=("n_T", "mean")).reset_index()
        rows.append(r.assign(metric=k, metric_name=name, rule=rule))
rates = pd.concat(rows)
h = 1.96 * rates.sd.fillna(0) / np.sqrt(rates.seeds)
rates["ci_lo"], rates["ci_hi"] = (rates.rate - h).clip(0, 1), (rates.rate + h).clip(0, 1)
rates.to_csv(f"results/detection_rates_{base}.csv", index=False)

# who actually loses approvals: Black / White predicted approval recovered from dpd = W-B, dir = B/W
e = d[(d.labels == "observed") & (d["size"] == d["size"].max())].groupby(
    ["model", "mech", "route", "strength"])[["dpd", "dir"]].mean()
e["approval_White"] = e.dpd / (1 - e.dir); e["approval_Black"] = e.dir * e.approval_White
e = e.reset_index()
for c in ["approval_White", "approval_Black"]:
    e["d_" + c] = e[c] - e.groupby(["model", "mech", "route"])[c].transform("first")  # change vs strength 0
e.round(4).to_csv(f"results/realized_effects_{base}.csv", index=False)


def mdp(r):
    fa = r.loc[r.strength == 0, "rate"].iloc[0]
    if fa > 0.05:
        return f"false alarm {fa:.0%}"
    ok = r[(r.strength > 0) & (r.rate >= 0.8)]
    return f"{ok.strength.min():g}" if len(ok) else "not detected"


tab = rates.groupby(KEY + ["metric", "rule"]).apply(mdp, include_groups=False).rename("mdp").reset_index()
tab.to_csv(f"results/mdp_long_{base}.csv", index=False)
full = tab[(tab["size"] == tab["size"].max()) & (tab.labels == "observed") & (tab.model == "blind")]
wide = full.pivot_table(index=["rule", "metric"], columns=["mech", "route"], values="mdp", aggfunc="first")
wide.to_csv(f"results/mdp_table_{base}.csv")
print(wide.to_string())

# ---------- figures (blind model, observed labels, full test set) ----------
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SHOW = ["dir", "dpd", "eopp", "eodds", "ppd", "calib", "dpr_mm", "eod_mm"]
MK = "osD^vPX*"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "lines.linewidth": 2})
sel = rates[(rates.model == "blind") & (rates.labels == "observed") & (rates["size"] == rates["size"].max())]
RULES = ["threshold", "statistical (p<.05)", "null-calibrated"]


def curve(ax, r, k, i, ls="-", label=True):
    r = r.sort_values("strength")
    ax.plot(r.strength, r.rate, ls, color=COL[i], marker=MK[i], ms=4, label=MET[k][0] if label else None)


fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
for i, mech in enumerate(["label", "score"]):
    for j, rule in enumerate(RULES):
        ax = axes[i, j]
        for m, k in enumerate(SHOW):
            r = sel[(sel.mech == mech) & (sel.route == "direct") & (sel.rule == rule) & (sel.metric == k)]
            if len(r):
                curve(ax, r, k, m)
        ax.axhline(0.8, color="#9c9c9c", lw=0.8, ls=":")
        ax.set_title(f"{mech} injection · {rule}", fontsize=8)
        ax.set_xlabel("flip rate p" if mech == "label" else "logit penalty δ")
        if mech == "score":
            ax.set_xscale("symlog", linthresh=0.1); ax.set_xlim(left=0)
    axes[i, 0].set_ylabel("detection rate")
axes[0, 0].set_ylim(-0.03, 1.03)
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(f"results/fig_detection_curves_{base}.png", dpi=300)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for j, mech in enumerate(["label", "score"]):
    ax = axes[j]
    for m, k in enumerate(SHOW):
        if k not in ("dir", "eodds", "calib", "ppd"):
            continue
        for route, ls in (("direct", "-"), ("proxy", "--")):
            r = sel[(sel.mech == mech) & (sel.route == route) & (sel.rule == "null-calibrated") & (sel.metric == k)]
            curve(ax, r, k, m, ls, label=(route == "direct"))
    ax.axhline(0.8, color="#9c9c9c", lw=0.8, ls=":")
    ax.set_title(f"{mech} injection · null-calibrated rule\nsolid = direct (race), dashed = proxy (tract share)", fontsize=8)
    ax.set_xlabel("flip rate p" if mech == "label" else "logit penalty δ (total matched)")
    if mech == "score":
        ax.set_xscale("symlog", linthresh=0.1); ax.set_xlim(left=0)
axes[0].set_ylabel("detection rate"); axes[0].set_ylim(-0.03, 1.03)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(f"results/fig_direct_vs_proxy_{base}.png", dpi=300)

# audit size: detection of DIR / calibration under score/direct, null-calibrated rule
fig, ax = plt.subplots(figsize=(3.5, 2.8))
s = rates[(rates.model == "blind") & (rates.labels == "observed") & (rates.mech == "score") &
          (rates.route == "direct") & (rates.rule == "null-calibrated") & (rates.metric == "dir")]
for i, (n, r) in enumerate(s.groupby("size")):
    r = r.sort_values("strength")
    ax.plot(r.strength, r.rate, color=COL[i], marker=MK[i], ms=4, label=f"n={n:,} (≈{r.n_T.mean():.0f} Black)")
ax.set_xscale("symlog", linthresh=0.1); ax.set_xlim(left=0); ax.axhline(0.8, color="#9c9c9c", lw=0.8, ls=":")
ax.set_xlabel("logit penalty δ"); ax.set_ylabel("detection rate"); ax.legend(frameon=False, fontsize=6, loc="lower right")
ax.set_title("Disparate impact ratio, by audit size", fontsize=8)
fig.tight_layout(); fig.savefig(f"results/fig_audit_size_{base}.png", dpi=300)
print("figures saved")

# ---------- paper table: false alarm + MDP (with realized Black approval drop), blind model, full test ----------
fx = e[e.model == "blind"].set_index(["mech", "route", "strength"])["d_approval_Black"]
pt = {}
for (k, rule), r in sel.groupby(["metric", "rule"]):
    if rule == "statistical (p<.05)":
        continue
    row = {"false alarm (no bias)": f"{r[r.strength == 0].rate.iloc[0]:.0%}"}
    for mech in ["score", "label"]:
        for route in ["direct", "proxy"]:
            q = r[(r.mech == mech) & (r.route == route)]
            fa, ok = q[q.strength == 0].rate.iloc[0], q[(q.strength > 0) & (q.rate >= 0.8)]
            row[f"{mech}/{route}"] = ("— (false alarms)" if fa > 0.05 else "not detected" if ok.empty else
                                      f"{ok.strength.min():g} ({100 * fx[mech, route, ok.strength.min()]:+.1f} pp)")
    pt[(rule, MET[k][0])] = row
pt = pd.DataFrame(pt).T.rename_axis(["rule", "metric"])
pt.to_csv(f"results/table_paper_{base}.csv")
print(pt.to_markdown())

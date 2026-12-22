"""Tables + figures from results/runs.csv and results/flipped_white_seed0.csv (written by run.py)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = pd.read_csv("results/runs.csv")
f = pd.read_csv("results/flipped_white_seed0.csv")
NAMES = {"baseline": "Baseline (no mitigation)", "reweigh": "Reweighing", "eg_dp": "ExpGrad (DP)",
         "eg_eo": "ExpGrad (EO)", "to_dp": "ThresholdOpt (DP)", "to_eo": "ThresholdOpt (EO)"}
ORDER = [m for m in NAMES if m in r.method.unique()]

# audit verdicts the repo / Fairlearn users would read (pass = "looks fair")
r["pass_4_5"] = r.DIR >= 0.8
r["pass_DPD"] = r.DPD.abs() <= 0.10
r["pass_EOD"] = r.EOD_obs <= 0.10
r["pass_FL_DPR"] = r.fl_DPR_minmax >= 0.8
r["W_AtoD_per_B_repaired"] = r.W_AtoD / r.repaired_B.replace(0, np.nan)
cols = ["appr_W", "appr_B", "DIR", "DPD", "fl_DPR_minmax", "EOD_obs", "EOD_true", "FPR_W", "FPR_B",
        "acc_obs", "agree_fair", "wrong_deny_W", "wrong_deny_B", "wrong_appr_W", "wrong_appr_B",
        "W_AtoD", "W_AtoD_creditworthy", "W_AtoD_border", "W_AtoD_med_score", "W_AtoD_hiTract", "W_DtoA",
        "B_DtoA", "B_AtoD", "harmed_B", "repaired_B", "W_AtoD_per_B_repaired",
        "pass_4_5", "pass_DPD", "pass_EOD", "pass_FL_DPR", "n_W", "n_B"]
g = r.groupby(["route", "delta", "method"], sort=False)[cols]
mean, sd = g.mean(), g.std()
mean.round(4).to_csv("results/summary_mean.csv")
sd.round(4).to_csv("results/summary_sd.csv")
print("seeds per cell:", g.size().unique())

lines = []
for (route, delta), m in mean.groupby(level=[0, 1], sort=False):
    s = sd.loc[(route, delta)]
    m = m.droplevel([0, 1]).loc[ORDER]
    lines.append(f"\n### Penalty: {route}, delta = {delta}  (mean over seeds, +/- SD)\n")
    lines.append("| Method | White appr | Black appr | DIR | 4/5 pass | EOD (obs) | EOD pass | Wrongful denial W / B | "
                 "Wrongful approval B | White A->D | of which creditworthy | of which score<0.6 | Black D->A | Black harmed / repaired |")
    lines.append("|" + "---|" * 14)
    for k, row in m.iterrows():
        e = s.loc[k]
        lines.append(f"| {NAMES[k]} | {row.appr_W:.3f} | {row.appr_B:.3f} | {row.DIR:.3f} ± {e.DIR:.3f} | {row.pass_4_5:.0%} | "
                     f"{row.EOD_obs:.3f} | {row.pass_EOD:.0%} | {row.wrong_deny_W:.3f} / {row.wrong_deny_B:.3f} | "
                     f"{row.wrong_appr_B:.3f} | {row.W_AtoD:.0f} ± {e.W_AtoD:.0f} | {row.W_AtoD_creditworthy:.0f} | "
                     f"{row.W_AtoD_border:.0f} | {row.B_DtoA:.0f} | {row.harmed_B:.0f} / {row.repaired_B:.0f} |")
open("results/summary_tables.md", "w", encoding="utf8").write("\n".join(lines))
print("\n".join(lines))

# Figure 1: decisions flipped by each mitigation, per penalty condition
conds = list(mean.index.droplevel(2).unique())
mit = [m for m in ORDER if m != "baseline"]
fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.4), sharey=True)
for ax, (route, delta) in zip(np.atleast_1d(axes), conds):
    m, s = mean.loc[(route, delta)].loc[mit], sd.loc[(route, delta)].loc[mit]
    y = np.arange(len(mit))
    ax.barh(y + 0.2, m.W_AtoD, 0.38, xerr=s.W_AtoD, color="#f47230", label="White: approved → denied")
    ax.barh(y - 0.2, m.B_DtoA, 0.38, xerr=s.B_DtoA, color="#257de0", label="Black: denied → approved")
    ax.set_yticks(y, [NAMES[k] for k in mit]); ax.invert_yaxis()
    ax.set_title("No injected penalty" if route == "none" else f"{route.capitalize()} penalty, δ = {delta:g}", fontsize=10)
    ax.set_xlabel("Test applicants flipped vs. baseline")
    ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("results/fig_flips.png", dpi=200); plt.close(fig)

# Figure 2: where the turned-down White applicants sit on the baseline score (seed 0, no penalty)
sub = f[(f.route == "none") & f.method.isin(mit)]
fig, axes = plt.subplots(1, len(mit), figsize=(3.0 * len(mit), 2.8), sharey=True)
bins = np.linspace(0.5, 1, 26)
for ax, k in zip(np.atleast_1d(axes), mit):
    x = sub[sub.method == k].base_score
    ax.hist(x, bins=bins, color="#f47230", edgecolor="white", linewidth=1)
    ax.set_title(f"{NAMES[k]}\nn = {len(x)}, median {x.median():.3f}" if len(x) else NAMES[k], fontsize=9)
    ax.set_xlabel("Baseline approval score"); ax.axvline(0.5, color="#666666", lw=1)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
np.atleast_1d(axes)[0].set_ylabel("White applicants turned down")
fig.tight_layout(); fig.savefig("results/fig_borderline_white.png", dpi=200); plt.close(fig)
print("figures saved")

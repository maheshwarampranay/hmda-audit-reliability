"""Paper figures (vector PDF) built only from saved experiment outputs.
Run from figures/:  python make_figures.py
Inputs: ../injection/results/*_neutral.csv, ../mitigation/results/runs.csv
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = "."
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# ---------------------------------------------------------------- Fig. 1: study design
fig, ax = plt.subplots(figsize=(6.8, 2.3))
ax.set_xlim(-2, 102); ax.set_ylim(-1, 35); ax.axis("off")
def box(x, y, w, h, title, body, edge=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#f4f8fd", ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.25)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
box(0, 9, 15, 20, "HMDA 2025", "300k sample\nactions 1 / 3\n10 race-blind\nfeatures +\ntract share")
box(19, 9, 16, 20, "Fair lender", "race-blind\nXGBoost score\n$s_0(x)$; labels\n$y_0\\sim$Bern$(s_0)$")
box(39, 9, 17, 20, "Inject bias", "direct: $-\\delta$ on\nBlack logit\nproxy: $-\\delta k\\,t$\n(tract share $t$)", edge=ORANGE)
box(60, 19, 18, 13, "A. Audit", "9 metrics x 3 rules\n5 seeds x 200 boot.\n-> detection, MDP")
box(60, 1, 18, 14, "B. Mitigate", "Reweighing,\nExpGrad, ThreshOpt\n(DP / EO)")
box(82, 9, 18, 20, "Compare to\nground truth", "\nwas bias caught?\nwho was flipped?\nwrongful denials\nby group", edge=AQUA)
arrow(15.6, 19, 18.4, 19); arrow(35.6, 19, 38.4, 19)
arrow(56.6, 21, 59.4, 25); arrow(56.6, 17, 59.4, 9)
arrow(78.6, 25, 81.4, 21); arrow(78.6, 9, 81.4, 15)
fig.savefig(f"{OUT}/fig1_design.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: DIR detection vs realized harm
det = pd.read_csv("../injection/results/detection_rates_neutral.csv")
eff = pd.read_csv("../injection/results/realized_effects_neutral.csv")
sel = det[(det.model == "blind") & (det.mech == "score") & (det.labels == "observed")
          & (det["size"] == det["size"].max()) & (det.metric == "dir")]
eff = eff[(eff.model == "blind") & (eff.mech == "score")][["route", "strength", "d_approval_Black"]]
sel = sel.merge(eff, on=["route", "strength"])
sel["harm"] = -sel.d_approval_Black * 100
sel = sel[sel.harm <= 15]
rules = [("statistical (p<.05)", "(a) z-test of no difference"),
         ("threshold", "(b) four-fifths rule (DIR<0.8)"),
         ("null-calibrated", "(c) null-calibrated (oracle)")]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.15), sharey=True)
for ax, (rule, title) in zip(axes, rules):
    for route, col, mk, lab in [("direct", BLUE, "o", "Direct (race)"), ("proxy", ORANGE, "s", "Proxy (tract share)")]:
        s = sel[(sel.rule == rule) & (sel.route == route)].sort_values("harm")
        ax.fill_between(s.harm, s.ci_lo.clip(0, 1), s.ci_hi.clip(0, 1), color=col, alpha=0.15, lw=0)
        ax.plot(s.harm, s.rate, color=col, lw=1.6, marker=mk, ms=4, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(0.8, color=INK2, lw=0.7, ls=":")
    ax.set_title(title); ax.set_xlabel("Drop in Black approval (pp)"); ax.set_xlim(-0.3, 15)
axes[0].set_ylabel("Detection rate"); axes[0].set_ylim(-0.03, 1.05)
axes[0].text(7.5, 0.62, "fires at every strength,\nincluding no injected bias", ha="center", fontsize=6.5, color=INK2)
axes[1].legend(loc="center left", bbox_to_anchor=(0.0, 0.5), frameon=False)
fig.tight_layout(w_pad=0.8)
fig.savefig(f"{OUT}/fig3_detection.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: who is flipped by mitigation
runs = pd.read_csv("../mitigation/results/runs.csv")
meth = [("reweigh", "Reweighing"), ("eg_dp", "ExpGrad (DP)"), ("eg_eo", "ExpGrad (EO)"),
        ("to_dp", "ThreshOpt (DP)"), ("to_eo", "ThreshOpt (EO)")]
conds = [("none", "(a) No injected bias"), ("direct", "(b) Direct penalty, $\\delta$=1")]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
for ax, (route, title) in zip(axes, conds):
    g = runs[runs.route == route].groupby("method")[["W_AtoD", "B_DtoA"]].agg(["mean", "std"])
    ys = range(len(meth))
    for off, colname, col, lab in [(-0.19, "B_DtoA", BLUE, "Black: denied $\\to$ approved"),
                                   (0.19, "W_AtoD", ORANGE, "White: approved $\\to$ denied")]:
        m = [g.loc[k, (colname, "mean")] for k, _ in meth]
        e = [g.loc[k, (colname, "std")] for k, _ in meth]
        ax.barh([y + off for y in ys], m, 0.36, xerr=e, color=col, label=lab,
                error_kw=dict(ecolor=INK, lw=0.8, capsize=0))
    ax.set_yticks(list(ys)); ax.set_yticklabels([l for _, l in meth])
    ax.set_title(title); ax.set_xlabel("Test applicants flipped vs. baseline"); ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.savefig(f"{OUT}/fig4_flips.pdf"); plt.close(fig)
print("figures written to", OUT)

"""Builds the paper figures. Run from figures/: python make_figures.py
Optional arguments: <repo folder> <output folder>. The _narrow files are for the IEEE column width."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

REPO = sys.argv[1] if len(sys.argv) > 1 else ".."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
BLUE, ORANGE, GREEN, GREY, INK, INK2 = "#257de0", "#f47230", "#00a383", "#8a8a8a", "#191919", "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 7, "axes.titlesize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelsize": 7, "axes.linewidth": 0.7})

# ------------------------------------------------------------ Fig. 1: workflow
FILL = {GREY: "#f6f6f6", BLUE: "#f1f7fe", ORANGE: "#fef5ef", GREEN: "#effaf7"}
STEPS = {
    1: ("1. Collect data", "US mortgage applications\nfrom 2025", GREY),
    2: ("2. Clean and prepare", "Ten loan and applicant\ndetails; race kept aside", GREY),
    3: ("3. Build a fair lender", "A model that\nnever sees race", BLUE),
    4: ("4. Add known bias", "By race, by neighbourhood,\nor none", ORANGE),
    5: ("5. Audit the lender", "Do the usual fairness\nchecks raise an alarm?", BLUE),
    6: ("6. Try to fix the bias", "Apply five bias-reduction\nmethods", BLUE),
    7: ("7. Compare outcomes", "What did the audit miss?\nWho gained, who lost?", GREEN),
    8: ("8. Report", "Six questions every\naudit should answer", GREEN),
}

def workflow(size, H, w, h, pos, lines, name):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off")
    for k, (x, y) in pos.items():
        title, body, col = STEPS[k]
        ww = w[k] if isinstance(w, dict) else w
        ax.add_patch(FancyBboxPatch((x, y), ww, h, boxstyle="round,pad=0,rounding_size=1.4", fc=FILL[col], ec=col, lw=1.1))
        ax.text(x + ww / 2, y + h * 0.86, title, ha="center", va="top", fontsize=7.3, weight="bold", color=INK)
        ax.text(x + ww / 2, y + h * 0.54, body, ha="center", va="top", fontsize=6.6, color=INK, linespacing=1.25)
    for pts in lines:
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=INK2, lw=1, solid_capstyle="butt")
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1, shrinkA=0, shrinkB=0))
    fig.savefig(f"{OUT}/{name}"); plt.close(fig)

# wide version (Springer)
pos = {1: (1, 47), 2: (35, 47), 3: (69, 47), 4: (69, 24), 5: (35, 24), 6: (1, 24), 7: (1, 1), 8: (42, 1)}
wid = {**{k: 30 for k in range(1, 9)}, 7: 34}
workflow((4.8, 2.3), 65, wid, 17, pos, [
    [(31, 55.5), (35, 55.5)], [(65, 55.5), (69, 55.5)], [(84, 47), (84, 41)],
    [(69, 32.5), (65, 32.5)], [(35, 32.5), (31, 32.5)], [(16, 24), (16, 18)], [(35, 9.5), (42, 9.5)]], "fig1_workflow.pdf")

# narrow version (IEEE column)
pos = {1: (1, 83), 2: (52, 83), 3: (52, 56), 4: (1, 56), 5: (1, 29), 6: (52, 29), 7: (52, 2), 8: (1, 2)}
workflow((3.45, 2.95), 103, 47, 19, pos, [
    [(48, 92.5), (52, 92.5)], [(75.5, 83), (75.5, 75)], [(52, 65.5), (48, 65.5)], [(24.5, 56), (24.5, 48)],
    [(48, 38.5), (52, 38.5)], [(75.5, 29), (75.5, 21)], [(52, 11.5), (48, 11.5)]], "fig1_workflow_narrow.pdf")

# ------------------------------------------------------------ Fig. 2: whose decision changes after a fix?
runs = pd.read_csv(f"{REPO}/mitigation/results/runs.csv")
meth = [("reweigh", "Reweighing"), ("eg_dp", "Training, equal approvals"), ("eg_eo", "Training, equal errors"),
        ("to_dp", "Cut-offs, equal approvals"), ("to_eo", "Cut-offs, equal errors")]
def changes(size, name, narrow=False):
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True, sharex=True)
    for ax, route, title in zip(axes, ["none", "direct"], ["(a) Lender was fair", "(b) Lender was biased"]):
        g = runs[runs.route == route].groupby("method")[["W_AtoD", "B_DtoA"]].agg(["mean", "std"])
        for off, c, col, lab in [(-0.2, "B_DtoA", BLUE, "Black: denied → approved"), (0.2, "W_AtoD", ORANGE, "White: approved → denied")]:
            ax.barh([i + off for i in range(5)], [g.loc[k, (c, "mean")] for k, _ in meth], 0.36,
                    xerr=[g.loc[k, (c, "std")] for k, _ in meth], color=col, label=lab, error_kw=dict(ecolor=INK, lw=0.7))
        ax.set_yticks(range(5)); ax.set_yticklabels([n.replace(", ", ",\n") if narrow else n for _, n in meth]); ax.set_title(title)
        ax.set_xlim(0, 1050); ax.set_xticks([0, 500, 1000] if narrow else [0, 250, 500, 750, 1000])
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.supxlabel("Number of applicants whose decision changed", fontsize=7, x=0.64, y=0.01)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.03, 1, 0.89), pad=0.3)
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.savefig(f"{OUT}/{name}"); plt.close(fig)

changes((4.8, 1.85), "fig2_changes.pdf"); changes((3.45, 2.2), "fig2_changes_narrow.pdf", True)

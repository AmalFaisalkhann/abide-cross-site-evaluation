"""Builds all figures and tables for the paper from the saved result files (no models are run here).
Usage: python make_figures.py [RESULTS_DIR] [OUT_DIR]
RESULTS_DIR must contain: abide_subjects_table.csv, loio_per_institution.csv, unseen_vs_matched_comparison.csv,
random_split_summary.csv, results_summary.json, combat_loio_per_institution.csv, combat_unseen_vs_matched.csv,
combat_results_summary.json."""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R = sys.argv[1] if len(sys.argv) > 1 else "."
O = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(O, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300})
BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#E69F00", "#7f7f7f", "#009E73", "#D55E00"

subj = pd.read_csv(os.path.join(R, "abide_subjects_table.csv"))
Bp = pd.read_csv(os.path.join(R, "loio_per_institution.csv"))
Cp = pd.read_csv(os.path.join(R, "unseen_vs_matched_comparison.csv"))
A = pd.read_csv(os.path.join(R, "random_split_summary.csv"), index_col=0)
Bc = pd.read_csv(os.path.join(R, "combat_loio_per_institution.csv"))
Cc = pd.read_csv(os.path.join(R, "combat_unseen_vs_matched.csv"))
Sp = json.load(open(os.path.join(R, "results_summary.json")))
Sc = json.load(open(os.path.join(R, "combat_results_summary.json")))
assert not Sp["quick_test"] and not Sc["quick_test"], "quick-test files must not be used for figures"
assert list(Bp.institution) == list(Bc.institution) == list(Cp.institution) == list(Cc.institution)

N = Bp["n"].values.astype(float)
baseline = Sp["loio_pooled"]["always_control_acc"] * 100

def save(fig, name):
    fig.savefig(os.path.join(O, name + ".png"), bbox_inches="tight"); fig.savefig(os.path.join(O, name + ".pdf"), bbox_inches="tight"); plt.close(fig)

def boot_pooled_ci(acc, n, B=2000, seed=20261208):
    correct = np.rint(acc * n); rng = np.random.default_rng(seed); k = len(n)
    idx = rng.integers(0, k, size=(B, k))
    return np.percentile(correct[idx].sum(1) / n[idx].sum(1), [2.5, 97.5]) * 100

# ---------------- Figure 1: design schematic ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.axis("off")
inst_cols = ["#cfe3f1", "#f6dcb0", "#d3ebe1", "#f2d0c0", "#e3d6ec", "#dcdcdc"]
widths = [3, 2, 2.5, 1.5, 2, 1]
titles = [("A. Random split", "random 20% of people from every institution"),
          ("B. Unseen institution (primary)", "one whole institution held out"),
          ("C. Size-matched random holdout", "random people, same size and class mix as B")]
rng = np.random.default_rng(3)
for row, (t, sub) in enumerate(titles):
    y0 = 2.1 - row * 1.0
    ax.text(0, y0 + 0.42, t, fontsize=9, fontweight="bold", va="bottom"); ax.text(6.2, y0 + 0.42, sub, fontsize=8, color=GREY, va="bottom")
    x = 0
    for j, (w, c) in enumerate(zip(widths, inst_cols)):
        ax.add_patch(Rectangle((x, y0), w * 0.98, 0.38, facecolor=c, edgecolor="white"))
        if row == 0:      # a slice from every institution
            ax.add_patch(Rectangle((x + w * 0.98 * 0.78, y0), w * 0.98 * 0.22, 0.38, facecolor=BLUE, edgecolor="white", alpha=0.9))
        if row == 1 and j == 1:
            ax.add_patch(Rectangle((x, y0), w * 0.98, 0.38, facecolor=BLUE, edgecolor="white", alpha=0.9))
        if row == 2:
            xs = rng.uniform(x, x + w * 0.98 - 0.12, size=int(round(w * 1.0)))
            for xx in xs: ax.add_patch(Rectangle((xx, y0), 0.12, 0.38, facecolor=BLUE, edgecolor="white", alpha=0.9))
        x += w
    if row == 1: ax.text(widths[0] + widths[1] / 2 * 0.98, y0 + 0.19, "held out", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
ax.add_patch(Rectangle((0, -0.55), 0.3, 0.22, facecolor=BLUE)); ax.text(0.4, -0.44, "test people", va="center", fontsize=8)
ax.add_patch(Rectangle((2.2, -0.55), 0.3, 0.22, facecolor="#cfe3f1")); ax.text(2.6, -0.44, "training people (colors = institutions)", va="center", fontsize=8)
ax.set_xlim(-0.2, 15); ax.set_ylim(-0.7, 3.0)
save(fig, "fig1_design")

# ---------------- Figure 2: per-institution accuracy ----------------
order = np.argsort(-N); names = Bp.institution.values[order]
fig, ax = plt.subplots(figsize=(6.4, 5.4)); yy = np.arange(len(names))[::-1]; h = 0.38
unseen = Bp.accuracy.values[order] * 100; matched = Cp.accuracy_matched.values[order] * 100; msd = Cp.accuracy_matched_sd.values[order] * 100
small = N[order] < 30
b1 = ax.barh(yy + h / 2, unseen, h, color=BLUE, label="Unseen institution (held out)")
b2 = ax.barh(yy - h / 2, matched, h, color=ORANGE, xerr=msd, capsize=1.5, error_kw={"lw": 0.7}, label="Size-matched random holdout (mean, SD over repeats)")
for i, sm in enumerate(small):
    if sm:
        for b in (b1[i], b2[i]): b.set_hatch("////"); b.set_edgecolor("white")
ax.axvline(baseline, color=GREY, ls="--", lw=1, label="Always-predict-control baseline (53.5%)")
ax.set_yticks(yy); ax.set_yticklabels([f"{n}  (n={int(m)})" for n, m in zip(names, N[order])], fontsize=8)
ax.set_xlabel("Accuracy (%)"); ax.set_xlim(0, 100)
ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.45, -0.10), ncol=1, fontsize=8)
ax.text(0.0, -0.36, "Hatched bars: institutions with fewer than 30 people (scores are unreliable).", transform=ax.transAxes, fontsize=7.5, color=GREY)
save(fig, "fig2_per_institution_accuracy")

# ---------------- Figure 3: headline accuracies and key differences ----------------
ci_plain = np.array(Sp["loio_pooled_acc_ci_institutions"]) * 100
ci_combat = boot_pooled_ci(Bc.accuracy.values, N)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
rows = [("Always predict control", baseline, None, GREY),
        ("Random 80/20 splits\n(mean; 2.5-97.5% of splits)", Sp["random_split"]["accuracy"] * 100, (A.loc["accuracy", "p2.5"] * 100, A.loc["accuracy", "p97.5"] * 100), BLUE),
        ("Unseen institution", Sp["loio_pooled"]["accuracy"] * 100, tuple(ci_plain), BLUE),
        ("Unseen institution + ComBat", Sc["loio_pooled_combat"]["accuracy"] * 100, tuple(ci_combat), GREEN),
        ("Size-matched random\nholdout (mean)", Sc["matched_acc_plain"] * 100, None, ORANGE)]
for i, (lab, v, ci, c) in enumerate(rows[::-1]):
    a1.plot(v, i, "o", color=c, ms=6)
    if ci is not None: a1.plot(ci, [i, i], "-", color=c, lw=1.8)
a1.set_yticks(range(len(rows))); a1.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.5)
a1.set_xlabel("Accuracy (%)"); a1.set_xlim(50, 76); a1.set_title("(a) Pooled accuracy", loc="left")
diffs = [("H1: unseen minus matched\nholdout (no harmonization)", Sp["matched_weighted_acc_diff"] * 100, [v * 100 for v in Sp["matched_weighted_acc_diff_ci"]]),
         ("H1 with ComBat", Sc["unseen_minus_matched_combat"] * 100, [v * 100 for v in Sc["unseen_minus_matched_combat_ci"]]),
         ("H2: ComBat minus no\nharmonization (unseen)", Sc["h2_acc_change"] * 100, [v * 100 for v in Sc["h2_acc_change_ci_institutions"]])]
for i, (lab, v, ci) in enumerate(diffs[::-1]):
    a2.plot(v, i, "o", color=RED, ms=6); a2.plot(ci, [i, i], "-", color=RED, lw=1.8)
a2.axvline(0, color="k", lw=0.8); a2.set_yticks(range(len(diffs))); a2.set_yticklabels([d[0] for d in diffs[::-1]], fontsize=7.5)
a2.set_xlabel("Difference in accuracy (percentage points)"); a2.set_xlim(-8, 5); a2.set_title("(b) Differences, 95% interval", loc="left")
fig.text(0.5, -0.04, "Intervals are bootstrap over institutions (panel b and unseen-institution rows).", ha="center", fontsize=7.5, color=GREY)
fig.tight_layout(); save(fig, "fig3_headline_results")

# ---------------- Figure 4: site identifiability and sensitivity-specificity gap ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [0.8, 1.4]})
vals = [Sc["site_identification_after_combat"]["before_combat_accuracy"] * 100, Sc["site_identification_after_combat"]["accuracy"] * 100]
a1.bar([0, 1], vals, color=[BLUE, GREEN], width=0.55)
a1.axhline(Sc["site_identification_after_combat"]["chance"] * 100, color=GREY, ls="--", lw=1); a1.text(1.45, Sc["site_identification_after_combat"]["chance"] * 100 + 2, "chance (guess largest)", ha="right", fontsize=7.5, color=GREY)
for i, v in enumerate(vals): a1.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
a1.set_xticks([0, 1]); a1.set_xticklabels(["No\nharmonization", "After\nComBat"]); a1.set_ylim(0, 100)
a1.set_ylabel("Accuracy identifying the institution (%)"); a1.set_title("(a) Site is identifiable", loc="left")
big = N >= 30; ids = Bp.institution.values[big]
gap_p = (Bp.sensitivity.values[big] - Bp.specificity.values[big]) * 100; gap_c = (Bc.sensitivity.values[big] - Bc.specificity.values[big]) * 100
o = np.argsort(gap_p); ids, gap_p, gap_c = ids[o], gap_p[o], gap_c[o]
for i in range(len(ids)): a2.plot([gap_p[i], gap_c[i]], [i, i], color="#cccccc", lw=1.5, zorder=1)
a2.scatter(gap_p, range(len(ids)), color=BLUE, s=28, label="No harmonization", zorder=2); a2.scatter(gap_c, range(len(ids)), color=GREEN, s=28, label="With ComBat", zorder=2)
a2.axvline(0, color="k", lw=0.8); a2.set_yticks(range(len(ids))); a2.set_yticklabels(ids, fontsize=7.5)
a2.set_xlabel("Sensitivity minus specificity (points)"); a2.set_title("(b) Exploratory: decision balance, institutions n >= 30", loc="left", fontsize=9)
a2.legend(frameon=False, loc="lower right", fontsize=7.5)
fig.tight_layout(); save(fig, "fig4_site_signal_and_balance")

# ---------------- Tables ----------------
subj["institution"] = subj.site.str.replace(r"_\d$", "", regex=True)
t1 = subj.groupby("institution").agg(n=("y", "size"), n_autism=("y", "sum"), pct_male=("sex", lambda s: round(100 * (s == 1).mean(), 1)),
        age_mean=("age", "mean"), age_min=("age", "min"), age_max=("age", "max"), mean_fd=("mean_fd", "mean"),
        scan_timepoints_min=("n_timepoints", "min"), scan_timepoints_max=("n_timepoints", "max")).reset_index()
t1["n_control"] = t1.n - t1.n_autism
t1 = t1[["institution", "n", "n_autism", "n_control", "pct_male", "age_mean", "age_min", "age_max", "mean_fd", "scan_timepoints_min", "scan_timepoints_max"]].sort_values("n", ascending=False).round(2)
tot = dict(institution="All", n=len(subj), n_autism=int(subj.y.sum()), n_control=int((1 - subj.y).sum()), pct_male=round(100 * (subj.sex == 1).mean(), 1), age_mean=round(subj.age.mean(), 2),
           age_min=subj.age.min(), age_max=subj.age.max(), mean_fd=round(subj.mean_fd.mean(), 2), scan_timepoints_min=subj.n_timepoints.min(), scan_timepoints_max=subj.n_timepoints.max())
t1 = pd.concat([t1, pd.DataFrame([tot])], ignore_index=True); t1.to_csv(os.path.join(O, "table1_dataset.csv"), index=False)

t2 = Bp[["institution", "n", "n_asd", "n_tc", "accuracy", "sensitivity", "specificity", "auc"]].merge(
    Bc[["institution", "accuracy", "sensitivity", "specificity", "auc"]], on="institution", suffixes=("_plain", "_combat"))
t2["small_site"] = t2.n < 30
t2 = t2.sort_values("n", ascending=False).round(3); t2.to_csv(os.path.join(O, "table2_per_institution_results.csv"), index=False)

def row(name, d, extra=""):
    return dict(analysis=name, accuracy=round(d["accuracy"] * 100, 1), balanced_accuracy=round(d["balanced_acc"] * 100, 1),
                sensitivity=round(d["sensitivity"] * 100, 1), specificity=round(d["specificity"] * 100, 1), auc=round(d["auc"], 3), note=extra)
t3 = [dict(analysis="Always predict control", accuracy=round(baseline, 1), note="majority-class baseline"),
      dict(analysis="Random 80/20 splits (50 repeats)", **{k: round(Sp["random_split"][v] * (100 if k != "auc" else 1), 3 if k == "auc" else 1) for k, v in
           [("accuracy", "accuracy"), ("balanced_accuracy", "balanced_acc"), ("sensitivity", "sensitivity"), ("specificity", "specificity"), ("auc", "auc")]}, note="mean over repeats"),
      dict(analysis="Random 80/20 splits + ComBat (50 repeats)", accuracy=round(Sc["random_split_combat"]["accuracy"] * 100, 1), balanced_accuracy=round(Sc["random_split_combat"]["balanced_acc"] * 100, 1),
           sensitivity=round(Sc["random_split_combat"]["sensitivity"] * 100, 1), specificity=round(Sc["random_split_combat"]["specificity"] * 100, 1), auc=round(Sc["random_split_combat"]["auc"], 3), note="mean over repeats"),
      dict(analysis="Size-matched random holdout (20 repeats per institution)", accuracy=round(Sc["matched_acc_plain"] * 100, 1), note="weighted mean over institutions; only accuracy was saved"),
      dict(analysis="Size-matched random holdout + ComBat", accuracy=round(Sc["matched_acc_combat"] * 100, 1), note="weighted mean over institutions; only accuracy was saved"),
      row("Unseen institution (primary)", Sp["loio_pooled"], f"95% CI (institutions) {ci_plain[0]:.1f}-{ci_plain[1]:.1f}"),
      row("Unseen institution + ComBat", Sc["loio_pooled_combat"], f"95% CI (institutions) {ci_combat[0]:.1f}-{ci_combat[1]:.1f}"),
      row("Motion only (mean FD), unseen institution", Sp["motion_only_pooled"], "diagnostic"),
      *[row("Sensitivity: " + s["analysis"], s) for s in Sp["sensitivity"]]]
cb_path = os.path.join(R, "confound_baseline.json")
if os.path.exists(cb_path):
    cb = json.load(open(cb_path)); u = cb["unseen_institution"]
    t3.append(dict(analysis="Confound-only (age, sex, motion), unseen institution", accuracy=round(u["accuracy"] * 100, 1), balanced_accuracy=round(u["balanced_acc"] * 100, 1),
                   auc=round(u["auc"], 3), note="exploratory; no brain features"))
pd.DataFrame(t3).to_csv(os.path.join(O, "table3_summary.csv"), index=False)

# Table 4: characteristics by diagnostic group (descriptive tests; not part of the pre-specified analyses)
from scipy.stats import mannwhitneyu, chi2_contingency
g1, g0 = subj[subj.y == 1], subj[subj.y == 0]
def mw(col):
    a, b = g1[col].dropna(), g0[col].dropna(); return mannwhitneyu(a, b).pvalue
tab_sex = pd.crosstab(subj.y, subj.sex == 1)
rows4 = [dict(characteristic="n", autism=len(g1), control=len(g0), p_value=""),
         dict(characteristic="male (%)", autism=round(100 * (g1.sex == 1).mean(), 1), control=round(100 * (g0.sex == 1).mean(), 1), p_value=f"{chi2_contingency(tab_sex)[1]:.3g} (chi-square)"),
         dict(characteristic="age, mean (SD)", autism=f"{g1.age.mean():.1f} ({g1.age.std():.1f})", control=f"{g0.age.mean():.1f} ({g0.age.std():.1f})", p_value=f"{mw('age'):.3g} (Mann-Whitney)"),
         dict(characteristic="full-scale IQ, mean (SD)", autism=f"{g1.fiq.mean():.1f} ({g1.fiq.std():.1f})", control=f"{g0.fiq.mean():.1f} ({g0.fiq.std():.1f})", p_value=f"{mw('fiq'):.3g} (Mann-Whitney; IQ missing for {int(subj.fiq.isna().sum())})"),
         dict(characteristic="mean framewise displacement, median [IQR] (mm)", autism=f"{g1.mean_fd.median():.3f} [{g1.mean_fd.quantile(.25):.3f}-{g1.mean_fd.quantile(.75):.3f}]", control=f"{g0.mean_fd.median():.3f} [{g0.mean_fd.quantile(.25):.3f}-{g0.mean_fd.quantile(.75):.3f}]", p_value=f"{mw('mean_fd'):.3g} (Mann-Whitney)")]
pd.DataFrame(rows4).to_csv(os.path.join(O, "table4_group_characteristics.csv"), index=False)
print("figures and tables written to", O); print(sorted(os.listdir(O)))
print("ComBat pooled CI (institutions):", np.round(ci_combat, 2))

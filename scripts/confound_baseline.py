"""Exploratory confound-only baseline (added after the main results were seen).
Predicts diagnosis from age, sex and head motion only (no brain connectivity), to show how much of the
reported accuracy could come from sample composition.
Usage: python confound_baseline.py RESULTS_DIR   (needs abide_subjects_table.csv)"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

R = sys.argv[1] if len(sys.argv) > 1 else "."
SEED = 20261208
d = pd.read_csv(os.path.join(R, "abide_subjects_table.csv"))
d["inst"] = d.site.str.replace(r"_\d$", "", regex=True)
y = d.y.values.astype(int); inst = d.inst.values
base = np.column_stack([d.age.values, (d.sex.values == 2).astype(float), d.mean_fd.values])
assert np.isfinite(base).all()
site_onehot = pd.get_dummies(d.inst).values.astype(float)
make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

def metrics(yt, yp, s):
    return dict(accuracy=float((yt == yp).mean()), balanced_acc=float(balanced_accuracy_score(yt, yp)), auc=float(roc_auc_score(yt, s)))

# Unseen institution: age, sex, motion only (the institution is unknown, so no site indicators)
pred = np.full(len(y), -1); score = np.full(len(y), np.nan)
for g in sorted(set(inst)):
    te = inst == g; tr = ~te
    m = make().fit(base[tr], y[tr]); pred[te] = m.predict(base[te]); score[te] = m.decision_function(base[te])
unseen = metrics(y, pred, score)
correct = (pred == y).astype(float); n_i = np.array([(inst == g).sum() for g in sorted(set(inst))], float)
c_i = np.array([correct[inst == g].sum() for g in sorted(set(inst))])
rng = np.random.default_rng(SEED); idx = rng.integers(0, len(n_i), size=(2000, len(n_i)))
ci = np.percentile(c_i[idx].sum(1) / n_i[idx].sum(1), [2.5, 97.5])

# Random 80/20 splits (same splits as the main analysis): age, sex, motion AND institution indicators
strata = pd.Series(inst).astype(str) + "_" + pd.Series(y).astype(str)
rows = []
X2 = np.hstack([base, site_onehot])
for tr, te in StratifiedShuffleSplit(n_splits=50, test_size=0.2, random_state=SEED).split(base, strata):
    m = make().fit(X2[tr], y[tr]); rows.append(metrics(y[te], m.predict(X2[te]), m.decision_function(X2[te])))
rand_site = pd.DataFrame(rows).mean().to_dict()
rows = []
for tr, te in StratifiedShuffleSplit(n_splits=50, test_size=0.2, random_state=SEED).split(base, strata):
    m = make().fit(base[tr], y[tr]); rows.append(metrics(y[te], m.predict(base[te]), m.decision_function(base[te])))
rand_nosite = pd.DataFrame(rows).mean().to_dict()

out = dict(note="exploratory; added after main results were seen", features="age, female, mean framewise displacement",
           unseen_institution=unseen, unseen_institution_acc_ci_institutions=[float(v) for v in ci],
           random_split_with_institution_indicators=rand_site, random_split_without_institution_indicators=rand_nosite,
           majority_baseline=float(1 - y.mean()))
json.dump(out, open(os.path.join(R, "confound_baseline.json"), "w"), indent=2)
print(json.dumps(out, indent=2))

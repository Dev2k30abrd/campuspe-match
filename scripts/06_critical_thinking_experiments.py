"""Experiments that back the written answers in reports/critical_thinking.md."""
import sys, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from matcher.features import PairFeaturizer, ALL_FEATURES
from matcher.modeling import FoldCache, make_estimator, metrics, score_to_label
from matcher.monitor import drift_report, psi
from sklearn.metrics import f1_score

df = pd.read_csv(ROOT / "data" / "pairs.csv"); dev = df[df.split == "dev"].reset_index(drop=True)
test = df[df.split == "test"].reset_index(drop=True); unseen = df[df.split == "unseen_category"].reset_index(drop=True)
R = json.load(open(ROOT / "reports" / "results.json")); kw = R["champion"]["params"]; out = {}
cache = FoldCache(dev)
base, _, oof = cache.cv(lambda: make_estimator("hgb", **kw)); out["group_cv_baseline"] = base
# Q1a: random (leaky) split vs group split
rows = []
for tr, va in KFold(5, shuffle=True, random_state=0).split(dev):
    F = PairFeaturizer().fit(dev.iloc[tr]); m = make_estimator("hgb", **kw).fit(F.transform(dev.iloc[tr]), dev.score_true.iloc[tr])
    rows.append(metrics(dev.score_true.iloc[va], m.predict(F.transform(dev.iloc[va]))))
out["random_split_cv"] = pd.DataFrame(rows).mean().to_dict()
# Q1b: label permutation test (should collapse to chance)
rng = np.random.RandomState(0); dp = dev.copy(); dp["score_true"] = rng.permutation(dp.score_true.values)
c2 = FoldCache(dp); out["permuted_label_cv"], _, _ = c2.cv(lambda: make_estimator("hgb", **kw))
# Q1c: trivial accuracy references
lab = score_to_label(test.score_true); out["majority_class_accuracy_test"] = float(pd.Series(lab).value_counts(normalize=True).max())
# Q1d: leakage trap -> add the (label-derived) clean score as a feature -> "accuracy" explodes: what a leak looks like
Xd = np.c_[np.vstack([f[2] for f in cache.folds[:1]])[:0].reshape(0, 0)] if False else None
F = PairFeaturizer().fit(dev); Xtr, Xte = F.transform(dev), F.transform(test)
leak = make_estimator("hgb", **kw).fit(np.c_[Xtr, dev.score_clean], dev.score_true); pl = leak.predict(np.c_[Xte, test.score_clean])
out["leaky_model_test"] = metrics(test.score_true, pl)
# Q3: improvements without new data
ens_rows = []
for tr, va, Xa, Xb in cache.folds:
    y = dev.score_true.values; ps = [make_estimator(n, **R["best_by_model"][n]["params"]).fit(Xa, y[tr]).predict(Xb) for n in ("ridge", "rf", "hgb")]
    ens_rows.append(metrics(y[va], np.mean(ps, 0)))
out["ensemble_cv"] = pd.DataFrame(ens_rows).mean().to_dict()
names = PairFeaturizer().fit(dev).feature_names_
mono = {"req_cov": 1, "mand_cov": 1, "mand_any": 1, "mand_applied": 1, "exp_ratio": 1, "exp_deficit": -1, "edu_gap": -1, "mand_neg": -1, "mand_absent": -1}
cst = [mono.get(n, 0) for n in names]; mrows = []
for tr, va, Xa, Xb in cache.folds:
    m = HistGradientBoostingRegressor(learning_rate=kw.get("learning_rate", .05), max_leaf_nodes=kw.get("max_leaf_nodes", 7), l2_regularization=kw.get("l2", 0), max_iter=300, min_samples_leaf=20, monotonic_cst=cst, random_state=0).fit(Xa, dev.score_true.values[tr])
    mrows.append(metrics(dev.score_true.values[va], m.predict(Xb)))
out["monotonic_hgb_cv"] = pd.DataFrame(mrows).mean().to_dict()
# Q5: drift detection: PSI of engineered features, test (in-dist) vs unseen categories vs simulated format shift
Xu = pd.DataFrame(F.transform(unseen), columns=F.feature_names_); Xdv = pd.DataFrame(Xtr, columns=F.feature_names_); Xt = pd.DataFrame(Xte, columns=F.feature_names_)
shift = test.assign(resume=test.resume.str.replace(r"\n", " ", regex=True), job_description=test.job_description.str.replace(r"\n", " ", regex=True))
Xs = pd.DataFrame(F.transform(shift), columns=F.feature_names_)
B = joblib.load(ROOT / "models" / "matcher.joblib"); M = B["model"]
def mae(X, d): return float(np.mean(np.abs(np.clip(M.predict(X.values), 0, 100) - d.score_true)))
out["drift"] = {"in_distribution_test": dict(max_psi=drift_report(Xdv, Xt)["max_psi"], mae=mae(Xt, test)),
                "unseen_job_categories": dict(**drift_report(Xdv, Xu), mae=mae(Xu, unseen)),
                "format_shift_newlines_removed": dict(**drift_report(Xdv, Xs), mae=mae(Xs, shift))}
json.dump(out, open(ROOT / "reports" / "critical_thinking_results.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))

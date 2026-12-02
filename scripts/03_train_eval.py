"""Model comparison, tuning, ablation, final training and evaluation.
Usage: python scripts/03_train_eval.py   (~10 min on 1 CPU). Writes reports/*, models/matcher.joblib"""
import sys, json, time, pathlib, itertools
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor
from sklearn.metrics import confusion_matrix
from matcher.features import PairFeaturizer, GROUPS
from matcher.modeling import *
from matcher.synth import LABELS

R = ROOT / "reports"; FIG = R / "figures"
df = pd.read_csv(ROOT / "data" / "pairs.csv")
dev, test, unseen = (df[df.split == s].reset_index(drop=True) for s in ("dev", "test", "unseen_category"))
log, RES = [], {}
def add(exp, model, params, mean, std, note=""):
    log.append(dict(exp_id=f"E{len(log)+1:02d}", stage=exp, model=model, params=json.dumps(params), cv_mae=mean["mae"], cv_mae_std=std["mae"],
                    cv_macro_f1=mean["macro_f1"], cv_macro_f1_std=std["macro_f1"], cv_qwk=mean["qwk"], cv_severe_err=mean["severe_err"], note=note))
    print(log[-1]["exp_id"], exp, model, params, f"MAE={mean['mae']:.2f} F1={mean['macro_f1']:.3f}", flush=True)

# ---------------------------------------------------------------- 1. baselines + approaches (5-fold GroupKFold by JD)
t0 = time.time(); cache = FoldCache(dev); print("featurised folds", round(time.time()-t0), "s", flush=True)
m, s, _ = cache.cv(lambda: DummyRegressor(strategy="mean")); add("baseline", "mean-score (majority-style)", {}, m, s, "no information")
m, s, oof_cos = cv_text_model(dev, lambda: CosineBaseline()); add("baseline", "tfidf-cosine+isotonic", {}, m, s, "lexical overlap only")
m, s, _ = cv_text_model(dev, lambda: TextProductRidge(1.0)); add("approach", "ridge on tfidf(resume)*tfidf(JD)", {"alpha": 1.0}, m, s, "pure NLP, no lexicon/rules")
for name in ("ridge", "rf", "hgb"):
    m, s, _ = cache.cv(lambda n=name: make_estimator(n)); add("approach-default", name, {}, m, s, "engineered features, default params")

# ---------------------------------------------------------------- 2. tuning (feature folds are reused: no leakage, same folds)
grids = {"ridge": [dict(alpha=a) for a in (1, 100)],
         "rf": [dict(min_samples_leaf=a, max_features=b) for a, b in itertools.product((3, 8), (0.5,))],
         "hgb": [dict(learning_rate=a, max_leaf_nodes=b, l2=c) for a, b, c in itertools.product((0.05,), (7, 15, 31), (0.0, 1.0))]}
best = {}
for name, grid in grids.items():
    for kw in grid:
        m, s, _ = cache.cv(lambda n=name, k=kw: make_estimator(n, **k)); add("tuning", name, kw, m, s)
        if name not in best or m["mae"] < best[name][0]:
            best[name] = (m["mae"], kw, m, s)
RES["best_by_model"] = {n: dict(params=v[1], cv_mean=v[2], cv_std=v[3]) for n, v in best.items()}
champ = min(best, key=lambda n: best[n][0]); kw = best[champ][1]
RES["champion"] = dict(model=champ, params=kw)
print("CHAMPION", champ, kw, flush=True)

# ---------------------------------------------------------------- 3. feature-group ablation (champion)
abl = {}
base_m, base_s, oof_champ = cache.cv(lambda: make_estimator(champ, **kw)); abl["all_features"] = base_m
for g in GROUPS:
    c = FoldCache(dev, drop_groups=(g,)); m, s, _ = c.cv(lambda: make_estimator(champ, **kw)); abl["minus_" + g] = m; add("ablation", champ, {"drop": g}, m, s)
c = FoldCache(dev, drop_groups=tuple(g for g in GROUPS if g != "text")); m, s, _ = c.cv(lambda: make_estimator(champ, **kw)); abl["only_text_sim"] = m; add("ablation", champ, {"keep": "text only"}, m, s)
c = FoldCache(dev, drop_groups=("text",)); 
RES["ablation"] = abl

# ---------------------------------------------------------------- 4. final model: fit on dev, evaluate on untouched test + unseen categories
F = PairFeaturizer().fit(dev); Xd, Xt, Xu = F.transform(dev), F.transform(test), F.transform(unseen)
final = make_estimator(champ, **kw).fit(Xd, dev.score_true)
pd_, pt, pu = final.predict(Xd), final.predict(Xt), final.predict(Xu)
RES["train"], RES["test"], RES["unseen_category"] = metrics(dev.score_true, pd_), metrics(test.score_true, pt), metrics(unseen.score_true, pu)
RES["cv_champion"] = base_m
joblib.dump(dict(featurizer=F, model=final, champion=champ, params=kw, feature_names=list(F.feature_names_),
                 train_stats=pd.DataFrame(Xd, columns=F.feature_names_).describe().to_dict()), ROOT / "models" / "matcher.joblib", compress=3)
# other models on the same test set (for the final comparison table)
cmp = {}
Xt_cache = {}
for name in ("ridge", "rf", "hgb"):
    mm = make_estimator(name, **best[name][1]).fit(Xd, dev.score_true); cmp[name] = dict(test=metrics(test.score_true, mm.predict(Xt)), unseen=metrics(unseen.score_true, mm.predict(Xu)))
for nm, est in (("tfidf-cosine+isotonic", CosineBaseline()), ("ridge on tfidf product", TextProductRidge(1.0))):
    est.fit(dev, dev.score_true); cmp[nm] = dict(test=metrics(test.score_true, est.predict(test)), unseen=metrics(unseen.score_true, est.predict(unseen)))
cmp["mean"] = dict(test=metrics(test.score_true, np.full(len(test), dev.score_true.mean())), unseen=metrics(unseen.score_true, np.full(len(unseen), dev.score_true.mean())))
RES["test_comparison"] = cmp

# per category / per candidate type / per seniority / per format
test = test.assign(pred=np.clip(pt, 0, 100)); unseen = unseen.assign(pred=np.clip(pu, 0, 100))
allp = pd.concat([test.assign(grp="test"), unseen.assign(grp="unseen_category")])
def sub(g, col):
    return {str(k): metrics(v.score_true, v.pred) | {"n": len(v)} for k, v in g.groupby(col)}
RES["by_category"] = sub(allp, "job_category"); RES["by_cand_type"] = sub(test, "cand_type"); RES["by_seniority"] = sub(test, "seniority")
RES["by_resume_fmt"] = sub(test, "resume_fmt"); RES["by_jd_fmt"] = sub(test, "jd_fmt")
test.to_csv(ROOT / "reports" / "test_predictions.csv", index=False); unseen.to_csv(ROOT / "reports" / "unseen_predictions.csv", index=False)

# ---------------------------------------------------------------- 5. over/under-fitting: learning curve on JD-grouped subsamples
lc = []
jds = dev.jd_id.unique(); rng = np.random.RandomState(1); rng.shuffle(jds)
for frac in (0.1, 0.2, 0.4, 0.7, 1.0):
    sel = dev[dev.jd_id.isin(set(jds[: max(5, int(frac * len(jds)))]))]
    Fq = PairFeaturizer().fit(sel); mq = make_estimator(champ, **kw).fit(Fq.transform(sel), sel.score_true)
    lc.append(dict(frac=frac, n=len(sel), train_mae=metrics(sel.score_true, mq.predict(Fq.transform(sel)))["mae"],
                   test_mae=metrics(test.score_true, mq.predict(Fq.transform(test)))["mae"],
                   test_f1=metrics(test.score_true, mq.predict(Fq.transform(test)))["macro_f1"]))
RES["learning_curve"] = lc

# ---------------------------------------------------------------- 6. permutation importance (group level, test set)
perm = permutation_importance(final, Xt, test.score_true, n_repeats=8, random_state=0, scoring="neg_mean_absolute_error")
imp = pd.Series(perm.importances_mean, index=F.feature_names_).sort_values(ascending=False)
RES["perm_importance_top"] = imp.head(15).round(3).to_dict()
imp.to_csv(R / "permutation_importance.csv")

# ---------------------------------------------------------------- 7. confidence / selective prediction
def confidence(score, info):
    d = np.minimum(np.abs(score - PART_T), np.abs(score - SUIT_T)) / 15.0
    return np.clip(d, 0, 1) * (0.5 + 0.5 * info)
info_idx = F.feature_names_.index("info_completeness")
conf = confidence(np.clip(pt, 0, 100), Xt[:, info_idx]); err = (score_to_label(pt) != score_to_label(test.score_true.to_numpy()))
bins = [(0, .33, "Low"), (.33, .66, "Medium"), (.66, 1.01, "High")]
RES["confidence_bins"] = {n: dict(n=int(((conf >= a) & (conf < b)).sum()), error_rate=float(err[(conf >= a) & (conf < b)].mean())) for a, b, n in bins}
test["conf"] = conf; test.to_csv(ROOT / "reports" / "test_predictions.csv", index=False)

# ---------------------------------------------------------------- figures
yl = score_to_label(test.score_true); pl = score_to_label(pt)
cm = confusion_matrix(yl, pl, labels=LABELS)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].imshow(cm, cmap="Blues"); ax[0].set_xticks(range(3)); ax[0].set_yticks(range(3)); ax[0].set_xticklabels(["Unsuit.", "Partial", "Suit."]); ax[0].set_yticklabels(["Unsuit.", "Partial", "Suit."])
for i in range(3):
    for j in range(3): ax[0].text(j, i, cm[i, j], ha="center", va="center")
ax[0].set_title("Confusion matrix (test)"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true")
ax[1].scatter(test.score_true, np.clip(pt, 0, 100), s=6, alpha=.4); ax[1].plot([0, 100], [0, 100], "r--"); ax[1].axvline(40, c="gray", lw=.5); ax[1].axvline(70, c="gray", lw=.5)
ax[1].set_xlabel("true rubric score"); ax[1].set_ylabel("predicted score"); ax[1].set_title(f"{champ}: MAE {RES['test']['mae']:.1f}")
cats = pd.DataFrame(RES["by_category"]).T.sort_values("macro_f1"); ax[2].barh(cats.index, cats.macro_f1, color=["tab:red" if c in ("Cybersecurity Analyst", "Mobile Developer", "Accountant / Finance Analyst") else "tab:blue" for c in cats.index])
ax[2].set_title("Macro-F1 by job category (red = never seen in training)"); ax[2].set_xlim(0.5, 1)
plt.tight_layout(); plt.savefig(FIG / "evaluation_overview.png", dpi=130); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
a = pd.Series({k: v["mae"] for k, v in abl.items()}); ax[0].barh(a.index, a.values); ax[0].set_title("Ablation: CV MAE (lower better)")
l = pd.DataFrame(lc); ax[1].plot(l.n, l.train_mae, "o-", label="train MAE"); ax[1].plot(l.n, l.test_mae, "s-", label="test MAE"); ax[1].legend(); ax[1].set_xlabel("# training pairs"); ax[1].set_title("Learning curve")
imp.head(12)[::-1].plot.barh(ax=ax[2]); ax[2].set_title("Permutation importance (MAE increase)")
plt.tight_layout(); plt.savefig(FIG / "ablation_learning_importance.png", dpi=130); plt.close()
pd.DataFrame(log).to_csv(R / "experiment_log.csv", index=False)
json.dump(RES, open(R / "results.json", "w"), indent=1, default=float)
print("DONE", json.dumps({k: RES[k] for k in ("test", "unseen_category")}, default=float)[:600])

"""Post-deployment monitoring helpers (drift + degradation signals that need no labels)."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate drift, >0.25 major drift."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pe = np.histogram(e, qs)[0] / len(e) + 1e-4
    pa = np.histogram(a, qs)[0] / len(a) + 1e-4
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(train_feats: pd.DataFrame, live_feats: pd.DataFrame, top=8):
    r = {c: psi(train_feats[c], live_feats[c]) for c in train_feats.columns}
    s = pd.Series(r).sort_values(ascending=False)
    return {"max_psi": float(s.max()), "n_features_psi_gt_0.25": int((s > 0.25).sum()), "top_drifted": s.head(top).round(3).to_dict()}


def live_health(preds: pd.DataFrame):
    """preds: columns score, confidence_level, assessment_status, n_unseen_requirements, exp_not_stated (bool)."""
    return {"mean_score": float(preds.score.mean()), "share_low_confidence": float((preds.confidence_level == "Low").mean()),
            "share_insufficient_info": float((preds.assessment_status != "ok").mean()),
            "share_unseen_requirements": float((preds.n_unseen_requirements > 0).mean()),
            "share_exp_not_stated": float(preds.exp_not_stated.mean())}

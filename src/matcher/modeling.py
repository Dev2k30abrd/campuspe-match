"""Training / evaluation utilities shared by scripts and the inference module."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import (cohen_kappa_score, f1_score, mean_absolute_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import PairFeaturizer
from .synth import SUIT_T, PART_T, LABELS

LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def score_to_label(s):
    s = np.asarray(s)
    return np.where(s >= SUIT_T, "Suitable", np.where(s >= PART_T, "Partially Suitable", "Unsuitable"))


def metrics(y_score, p_score, prefix=""):
    y_score, p_score = np.asarray(y_score, float), np.clip(np.asarray(p_score, float), 0, 100)
    yl, pl = score_to_label(y_score), score_to_label(p_score)
    yi, pi = np.array([LABEL2ID[x] for x in yl]), np.array([LABEL2ID[x] for x in pl])
    p, r, f, _ = precision_recall_fscore_support(yi, pi, labels=[0, 1, 2], zero_division=0)
    out = {"mae": mean_absolute_error(y_score, p_score), "rmse": float(np.sqrt(np.mean((y_score - p_score) ** 2))),
           "r2": r2_score(y_score, p_score), "accuracy": float((yi == pi).mean()),
           "macro_f1": f1_score(yi, pi, average="macro"), "qwk": cohen_kappa_score(yi, pi, weights="quadratic"),
           "severe_err": float((np.abs(yi - pi) == 2).mean()), "adjacent_err": float((np.abs(yi - pi) == 1).mean()),
           "f1_unsuit": f[0], "f1_partial": f[1], "f1_suit": f[2], "recall_suit": r[2], "precision_suit": p[2]}
    return {prefix + k: float(v) for k, v in out.items()}


class CosineBaseline(BaseEstimator, RegressorMixin):
    """Baseline 2: pure lexical TF-IDF cosine -> score via isotonic calibration (no skills, no rules)."""

    def fit(self, X, y):
        self.tf_ = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit(
            list(pd.unique(X["resume"])) + list(pd.unique(X["job_description"])))
        self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(self._cos(X), y)
        return self

    def _cos(self, X):
        a, b = self.tf_.transform(X["resume"]), self.tf_.transform(X["job_description"])
        return np.asarray(a.multiply(b).sum(1)).ravel()

    def predict(self, X):
        return self.iso_.predict(self._cos(X))


class TextProductRidge(BaseEstimator, RegressorMixin):
    """Approach 'pure NLP': Ridge on the element-wise product of resume and JD TF-IDF vectors.
    No lexicon, no parsing -- shows what lexical overlap alone can learn."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.tf_ = TfidfVectorizer(sublinear_tf=True, min_df=3, stop_words="english", max_features=8000).fit(
            list(pd.unique(X["resume"])) + list(pd.unique(X["job_description"])))
        self.m_ = Ridge(alpha=self.alpha).fit(self._f(X), y)
        return self

    def _f(self, X):
        return self.tf_.transform(X["resume"]).multiply(self.tf_.transform(X["job_description"])).tocsr() * 50

    def predict(self, X):
        return self.m_.predict(self._f(X))


def make_estimator(name, **kw):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=kw.get("alpha", 1.0)))
    if name == "rf":
        return RandomForestRegressor(n_estimators=kw.get("n_estimators", 120), min_samples_leaf=kw.get("min_samples_leaf", 3),
                                     max_features=kw.get("max_features", 0.5), n_jobs=-1, random_state=0)
    if name == "hgb":
        return HistGradientBoostingRegressor(learning_rate=kw.get("learning_rate", 0.05), max_iter=kw.get("max_iter", 300),
                                             max_leaf_nodes=kw.get("max_leaf_nodes", 15), l2_regularization=kw.get("l2", 1.0),
                                             min_samples_leaf=kw.get("min_samples_leaf", 20), random_state=0)
    raise ValueError(name)


class FoldCache:
    """Fit the (leak-free) featurizer once per outer fold, so many estimators/grids can reuse it."""

    def __init__(self, df, n_splits=5, drop_groups=()):
        self.df, self.folds = df.reset_index(drop=True), []
        for tr, va in GroupKFold(n_splits).split(self.df, groups=self.df["jd_id"]):
            F = PairFeaturizer(drop_groups=drop_groups).fit(self.df.iloc[tr])
            self.folds.append((tr, va, F.transform(self.df.iloc[tr]), F.transform(self.df.iloc[va])))

    def cv(self, make_est):
        y = self.df["score_true"].to_numpy()
        oof, rows = np.zeros(len(y)), []
        for tr, va, Xtr, Xva in self.folds:
            m = make_est().fit(Xtr, y[tr])
            p = m.predict(Xva)
            oof[va] = p
            rows.append(metrics(y[va], p))
        r = pd.DataFrame(rows)
        return r.mean().to_dict(), r.std().to_dict(), oof


def cv_text_model(df, make_est, n_splits=5):
    df = df.reset_index(drop=True)
    y, oof, rows = df["score_true"].to_numpy(), np.zeros(len(df)), []
    for tr, va in GroupKFold(n_splits).split(df, groups=df["jd_id"]):
        m = make_est().fit(df.iloc[tr], y[tr])
        oof[va] = m.predict(df.iloc[va])
        rows.append(metrics(y[va], oof[va]))
    r = pd.DataFrame(rows)
    return r.mean().to_dict(), r.std().to_dict(), oof

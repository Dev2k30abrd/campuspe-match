"""Pair features. All learned components (TF-IDF vocab, LSA) are fit ONLY on the training
fold inside `PairFeaturizer.fit` -> no leakage through vectorizer statistics. The lexicon
and rules are label-free."""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .parsing import parse_jd, parse_resume, find_skills, unseen_in_resume
from .taxonomy import ROLES

_ROLE_NAMES = list(ROLES)
_SK2ROLE = {}
for _i, _r in enumerate(_ROLE_NAMES):
    for _k, _w in (("core", 1.0), ("secondary", 0.6), ("extra", 0.3)):
        for _s in ROLES[_r][_k]:
            _SK2ROLE.setdefault(_s, np.zeros(len(_ROLE_NAMES)))[_i] = max(_SK2ROLE.get(_s, np.zeros(len(_ROLE_NAMES)))[_i], _w)

GROUPS = {
    "skills": ["req_cov", "mand_cov", "mand_any", "mand_applied", "mand_listed", "mand_weak", "mand_neg", "mand_absent",
               "n_mand", "unseen_cov", "n_unseen", "opt_cov", "n_opt", "skill_jaccard", "no_mand_detected",
               "listed_jd_share", "n_listed_only_log"],
    "exp": ["exp_req", "exp_known", "exp_ratio", "exp_deficit", "exp_unknown_req"],
    "edu": ["edu_req_known", "edu_known", "edu_gap", "edu_unknown_req", "field_known", "field_match"],
    "affinity": ["role_cos", "role_top_match"],
    "resume_quality": ["n_skills_log", "n_words_log", "listed_only_ratio", "skill_density", "certs", "has_exp_section",
                       "has_projects", "jd_words_log", "info_completeness"],
    "text": ["tfidf_raw_cos", "tfidf_norm_cos", "lsa_cos"],
}
ALL_FEATURES = [f for g in GROUPS.values() for f in g]


@lru_cache(maxsize=60000)
def normalize_text(t):
    """Replace every lexicon alias by its canonical token (aliasing-robust text)."""
    t = t or ""
    hits = find_skills(t)
    out, last = [], 0
    for c, a, b in hits:
        out.append(t[last:a]); out.append(" sk_" + re.sub(r"\W+", "_", c) + " "); last = b
    out.append(t[last:])
    return "".join(out).lower()


def _role_vec(skills):
    v = np.zeros(len(_ROLE_NAMES))
    for s in skills:
        if s in _SK2ROLE:
            v += _SK2ROLE[s]
    return v


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def pair_facts(resume: str, jd: str) -> dict:
    """Structured comparison of one resume with one JD (also drives the explanation)."""
    r, j = parse_resume(resume), parse_jd(jd)
    rs = r["skills"]
    mand_rows = []
    for s in j["mandatory"]:
        d = rs.get(s)
        mand_rows.append((s, d["status"] if d else "absent", d["strength"] if d else 0.0))
    opt_rows = []
    for s in j["optional"]:
        d = rs.get(s)
        opt_rows.append((s, d["status"] if d else "absent", d["strength"] if d else 0.0))
    un_rows = [(u, "applied" if unseen_in_resume(u, r["lower"]) else "absent") for u in j["unseen_mandatory"]]
    un_opt_rows = [(u, "applied" if unseen_in_resume(u, r["lower"]) else "absent") for u in j["unseen_optional"]]
    return dict(r=r, j=j, mand=mand_rows, opt=opt_rows, un=un_rows, un_opt=un_opt_rows)


def facts_to_features(f: dict) -> dict:
    r, j = f["r"], f["j"]
    mand, opt, un = f["mand"], f["opt"], f["un"]
    n_m, n_u, n_o = len(mand), len(un), len(f["opt"]) + len(f["un_opt"])
    frac = lambda st: (sum(1 for _, s, _ in mand if s == st) / n_m) if n_m else 0.0
    mand_cov = (sum(x for _, _, x in mand) / n_m) if n_m else 0.0
    un_cov = (sum(1 for _, s in un if s == "applied") / n_u) if n_u else 0.0
    tot = n_m + n_u
    req_cov = ((sum(x for _, _, x in mand) + sum(1 for _, s in un if s == "applied")) / tot) if tot else 0.5
    opt_all = [x for _, _, x in opt] + [1.0 if s == "applied" else 0.0 for _, s in f["un_opt"]]
    opt_cov = float(np.mean(opt_all)) if opt_all else 0.5
    rset = {k for k, d in r["skills"].items() if d["status"] != "negated"}
    jset = set(j["mandatory"]) | set(j["optional"])
    jac = len(rset & jset) / len(rset | jset) if (rset | jset) else 0.0
    # experience
    er, ce = j["exp_req"], r["exp_years"]
    exp_known = ce is not None
    exp_req = er if er is not None else 0.0
    exp_ratio = (min(ce / er, 2.0) if (exp_known and er and er > 0) else (1.0 if (not er) else 0.5))
    exp_def = max(er - ce, 0.0) if (exp_known and er) else 0.0
    exp_unk = float((not exp_known) and bool(er and er > 0)) * (er or 0.0)
    # education
    ereq, elv = j["edu_req"], r["edu_level"]
    edu_gap = max(ereq - elv, 0) if (ereq is not None and elv is not None) else 0
    jf, rf = j["edu_fields"], r["edu_fields"]
    # role affinity
    rv, jv = _role_vec(rset), _role_vec(jset)
    listed = {k for k, d in r["skills"].items() if d["status"] == "listed"}
    listed_jd_share = len(listed & jset) / len(listed) if listed else 0.0
    comp = np.mean([1.0 if r["has_exp_section"] else 0, 1.0 if exp_known else 0, 1.0 if elv is not None else 0,
                    1.0 if r["n_skills"] > 0 else 0, 1.0 if r["n_words"] > 40 else 0])
    return {
        "req_cov": req_cov, "mand_cov": mand_cov, "mand_any": (sum(1 for _, s, _ in mand if s not in ("absent", "negated")) / n_m) if n_m else 0.0,
        "mand_applied": frac("applied"), "mand_listed": frac("listed"), "mand_weak": frac("weak"), "mand_neg": frac("negated"),
        "mand_absent": frac("absent"), "n_mand": n_m, "unseen_cov": un_cov if n_u else req_cov, "n_unseen": n_u,
        "opt_cov": opt_cov, "n_opt": n_o, "skill_jaccard": jac, "no_mand_detected": float(tot == 0),
        "listed_jd_share": listed_jd_share, "n_listed_only_log": np.log1p(len(listed)),
        "exp_req": exp_req, "exp_known": float(exp_known), "exp_ratio": exp_ratio, "exp_deficit": exp_def, "exp_unknown_req": exp_unk,
        "edu_req_known": float(ereq is not None), "edu_known": float(elv is not None), "edu_gap": float(edu_gap),
        "edu_unknown_req": float(ereq is not None and elv is None),
        "field_known": float(bool(jf) and bool(rf)), "field_match": float(bool(jf & rf)) if (jf and rf) else 0.0,
        "role_cos": _cos(rv, jv), "role_top_match": float(rv.any() and jv.any() and int(rv.argmax()) == int(jv.argmax())),
        "n_skills_log": np.log1p(r["n_skills"]), "n_words_log": np.log1p(r["n_words"]), "listed_only_ratio": r["listed_only_ratio"],
        "skill_density": r["n_skills"] / max(r["n_words"], 1) * 100, "certs": r["certs"],
        "has_exp_section": float(r["has_exp_section"]), "has_projects": float(r["has_projects"]),
        "jd_words_log": np.log1p(j["n_words"]), "info_completeness": float(comp),
    }


class PairFeaturizer(BaseEstimator, TransformerMixin):
    """X: DataFrame with columns `resume`, `job_description`."""

    def __init__(self, drop_groups=(), n_lsa=40):
        self.drop_groups = drop_groups
        self.n_lsa = n_lsa

    def fit(self, X, y=None):
        docs = list(pd.unique(X["resume"])) + list(pd.unique(X["job_description"]))
        self.tf_raw_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000, stop_words="english").fit(docs)
        norm = [normalize_text(d) for d in docs]
        self.tf_norm_ = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, min_df=2, token_pattern=r"sk_\w+|[a-z]{3,}").fit(norm)
        Z = self.tf_norm_.transform(norm)
        k = min(self.n_lsa, Z.shape[1] - 1)
        self.svd_ = TruncatedSVD(k, random_state=0).fit(Z)
        drop = set(self.drop_groups)
        self.feature_names_ = [f for g, fs in GROUPS.items() if g not in drop for f in fs]
        return self

    def _text_feats(self, R, J):
        a, b = self.tf_raw_.transform(R), self.tf_raw_.transform(J)
        raw = np.asarray(a.multiply(b).sum(1)).ravel()
        Rn, Jn = [normalize_text(t) for t in R], [normalize_text(t) for t in J]
        an, bn = self.tf_norm_.transform(Rn), self.tf_norm_.transform(Jn)
        nrm = np.asarray(an.multiply(bn).sum(1)).ravel()
        la, lb = self.svd_.transform(an), self.svd_.transform(bn)
        den = np.linalg.norm(la, axis=1) * np.linalg.norm(lb, axis=1) + 1e-9
        return raw, nrm, (la * lb).sum(1) / den

    def transform(self, X):
        R, J = list(X["resume"]), list(X["job_description"])
        rows = [facts_to_features(pair_facts(r, j)) for r, j in zip(R, J)]
        df = pd.DataFrame(rows)
        raw, nrm, lsa = self._text_feats(R, J)
        df["tfidf_raw_cos"], df["tfidf_norm_cos"], df["lsa_cos"] = raw, nrm, lsa
        return df[self.feature_names_].to_numpy(dtype=float)

    def get_feature_names_out(self, *a):
        return np.array(self.feature_names_)

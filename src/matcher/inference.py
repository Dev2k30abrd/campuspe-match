"""predict(resume, job_description) -> JSON-serialisable dict.

Score meaning (0-100): the model's estimate of a rubric suitability score
(mandatory skills 62 %, optional skills 8 %, experience 20 %, education 10 %).
It is NOT a probability. >=70 Suitable, 40-69 Partially Suitable, <40 Unsuitable.

Missing information is never treated as a mismatch:
  * skill not mentioned            -> "not_evidenced"      (cannot confirm absence)
  * resume says "no experience in" -> "confirmed_mismatch"
  * years / degree not stated      -> "not_stated"         (information gap)
  * years / degree stated, too low -> "below_requirement"  (confirmed gap)
"""
import json
import pathlib

import numpy as np
import pandas as pd

from .features import GROUPS, pair_facts
from .synth import PART_T, SUIT_T

MODEL_PATH = pathlib.Path(__file__).resolve().parents[2] / "models" / "matcher.joblib"
_BUNDLE = None
_LVL = {1: "Diploma", 2: "Bachelor's", 3: "Master's", 4: "PhD"}
_GROUP_LABEL = {"skills": "skill coverage of the job requirements", "exp": "years of experience vs requirement",
                "edu": "education vs requirement", "affinity": "overall domain/role similarity",
                "resume_quality": "resume completeness and keyword-density signals", "text": "overall text similarity"}
MAX_CHARS = 200_000
SCORE_MEANING = ("Estimated suitability on a 0-100 rubric scale (not a probability): >=70 Suitable, 40-69 Partially Suitable, "
                 "<40 Unsuitable. Weights: mandatory skills 62%, optional skills 8%, experience 20%, education 10%.")


def _bundle():
    global _BUNDLE
    if _BUNDLE is None:
        import joblib
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH} missing. Run: python scripts/01_make_dataset.py && python scripts/03_train_eval.py")
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def label_from_score(s):
    return "Suitable" if s >= SUIT_T else "Partially Suitable" if s >= PART_T else "Unsuitable"


def confidence_from(score, info):
    d = min(abs(score - PART_T), abs(score - SUIT_T)) / 15.0
    c = float(np.clip(d, 0, 1) * (0.5 + 0.5 * info))
    return c, ("High" if c >= 0.66 else "Medium" if c >= 0.33 else "Low")


def _clean(x, cap=MAX_CHARS):
    if x is None:
        return ""
    if isinstance(x, bytes):
        x = x.decode("utf-8", "ignore")
    return str(x)[:cap].replace("\x00", " ")


def predict(resume: str, job_description: str, explain: bool = True) -> dict:
    resume, jd = _clean(resume), _clean(job_description)
    B = _bundle()
    F, model, names = B["featurizer"], B["model"], B["feature_names"]
    facts = pair_facts(resume, jd)
    r, j = facts["r"], facts["j"]
    warnings, gaps = [], []
    n_req = len(facts["mand"]) + len(facts["un"])
    insufficient = r["n_words"] < 15 or (n_req == 0 and j["exp_req"] is None and j["edu_req"] is None)
    if r["n_words"] < 15:
        warnings.append("Resume is too short to assess reliably.")
    if n_req == 0:
        warnings.append("No explicit requirements were detected in the job description; result relies on text similarity only.")
    X = F.transform(pd.DataFrame({"resume": [resume], "job_description": [jd]}))
    raw = float(model.predict(X)[0])
    score = float(np.clip(raw, 0, 100))
    info = float(X[0, names.index("info_completeness")]) if "info_completeness" in names else 0.5
    conf_v, conf_l = confidence_from(score, info)
    if insufficient:
        conf_v, conf_l = min(conf_v, 0.2), "Low"

    matched, partial, missing = [], [], []
    for s, st, _ in facts["mand"]:
        if st in ("applied", "listed"):
            matched.append({"skill": s, "evidence": "demonstrated in experience/projects" if st == "applied" else "listed in skills section only"})
        elif st == "weak":
            partial.append({"skill": s, "evidence": "weak evidence (basic / learning / coursework)"})
            missing.append({"requirement": s, "status": "partial_evidence"})
        elif st == "negated":
            missing.append({"requirement": s, "status": "confirmed_mismatch", "detail": "resume states no experience with it"})
        else:
            missing.append({"requirement": s, "status": "not_evidenced", "detail": "not mentioned in resume (absence not confirmed)"})
    for u, st in facts["un"]:
        if st == "applied":
            matched.append({"skill": u, "evidence": "literal match (skill outside the known lexicon)"})
        else:
            missing.append({"requirement": u, "status": "not_evidenced", "detail": "not mentioned in resume; skill outside the known lexicon"})
    optional_matched = [s for s, st, _ in facts["opt"] if st in ("applied", "listed")] + [u for u, st in facts["un_opt"] if st == "applied"]

    er, ce = j["exp_req"], r["exp_years"]
    if er is None:
        exp = {"required_years": None, "candidate_years": ce, "status": "no_requirement_stated"}
    elif ce is None:
        exp = {"required_years": er, "candidate_years": None, "status": "not_stated"}
        gaps.append("Years of experience are not stated in the resume (information gap, not a confirmed mismatch).")
    else:
        exp = {"required_years": er, "candidate_years": ce, "status": "meets_requirement" if ce >= er else "below_requirement"}
        exp["note"] = "confirmed gap" if ce < er else "ok"
    exp["source"] = r["exp_source"]
    ereq, elv = j["edu_req"], r["edu_level"]
    if ereq is None:
        qual = {"required": None, "candidate": _LVL.get(elv), "status": "no_requirement_stated"}
    elif elv is None:
        qual = {"required": _LVL[ereq], "candidate": None, "status": "not_stated"}
        gaps.append("Education is not stated in the resume (information gap, not a confirmed mismatch).")
    else:
        qual = {"required": _LVL[ereq], "candidate": _LVL[elv], "status": "meets_requirement" if elv >= ereq else "below_requirement"}
    if j["edu_fields"] and r["edu_fields"]:
        qual["field_match"] = bool(j["edu_fields"] & r["edu_fields"])

    if r["n_skills"] >= 12 and r["listed_only_ratio"] > 0.8:
        warnings.append("Many skills are only listed, with no supporting experience/project context (possible keyword stuffing); listed-only skills count less.")
    if j["unseen_mandatory"]:
        warnings.append("Some requirements are outside the known skill lexicon and were matched literally: " + ", ".join(j["unseen_mandatory"]))

    factors = []
    if explain:
        mu = {n: B["train_stats"][n]["mean"] for n in names}
        for g, fs in GROUPS.items():
            idx = [names.index(f) for f in fs if f in names]
            if not idx:
                continue
            Xn = X.copy()
            for i in idx:
                Xn[0, i] = mu[names[i]]
            factors.append((g, score - float(np.clip(model.predict(Xn)[0], 0, 100))))
        factors.sort(key=lambda t: -abs(t[1]))
    top = [{"factor": _GROUP_LABEL[g], "effect_on_score": round(d, 1)} for g, d in factors[:4] if abs(d) >= 1.0]

    n_m = len(facts["mand"]) + len(facts["un"])
    parts = [f"Score {score:.0f}/100 -> {label_from_score(score)} (confidence {conf_l})."]
    if n_m:
        parts.append(f"{len(matched)} of {n_m} mandatory requirements have evidence in the resume.")
    ms = [m["requirement"] for m in missing if m["status"] == "not_evidenced"]
    if ms:
        parts.append("Not evidenced: " + ", ".join(ms[:6]) + ".")
    cm = [m["requirement"] for m in missing if m["status"] == "confirmed_mismatch"]
    if cm:
        parts.append("Resume explicitly lacks: " + ", ".join(cm) + ".")
    if exp["status"] == "below_requirement":
        parts.append(f"Experience {ce:g}y is below the required {er:g}y.")
    elif exp["status"] == "not_stated" and er:
        parts.append("Experience is not stated, so it could not be verified.")
    if qual["status"] == "below_requirement":
        parts.append(f"Education ({qual['candidate']}) is below the requirement ({qual['required']}).")
    if top:
        parts.append("Main drivers: " + "; ".join(f"{t['factor']} ({t['effect_on_score']:+.0f})" for t in top) + ".")
    return json.loads(json.dumps({
        "score": round(score, 1), "suitability": label_from_score(score), "confidence": {"value": round(conf_v, 2), "level": conf_l},
        "assessment_status": "insufficient_information" if insufficient else "ok",
        "matched_skills": matched, "partially_matched_skills": partial, "optional_skills_matched": optional_matched,
        "missing_mandatory_requirements": missing,
        "experience_assessment": exp, "qualification_assessment": qual,
        "information_gaps": gaps, "warnings": warnings, "top_factors": top,
        "explanation": " ".join(parts), "score_meaning": SCORE_MEANING,
    }, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

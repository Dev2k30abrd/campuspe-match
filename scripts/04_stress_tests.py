"""Robustness / adversarial evaluation of the trained model (run after 03_train_eval.py)."""
import sys, json, re, random, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib
from matcher.features import PairFeaturizer
from matcher.modeling import score_to_label
from matcher.taxonomy import SKILLS
from matcher.parsing import parse_jd

B = joblib.load(ROOT / "models" / "matcher.joblib"); F, M = B["featurizer"], B["model"]
test = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
def pred(res, jd): return np.clip(M.predict(F.transform(pd.DataFrame({"resume": res, "job_description": jd}))), 0, 100)
rng = random.Random(0); S = test.sample(300, random_state=0).reset_index(drop=True)
base = pred(S.resume, S.job_description); out = {}
def delta(name, new_res, new_jd=None):
    p = pred(new_res, S.job_description if new_jd is None else new_jd)
    out[name] = dict(mean_abs_delta=float(np.mean(np.abs(p - base))), label_flip_rate=float(np.mean(score_to_label(p) != score_to_label(base))), mean_delta=float(np.mean(p - base)))
    return p
# 1 invariance perturbations
delta("lowercase_resume", [r.lower() for r in S.resume])
delta("uppercase_resume", [r.upper() for r in S.resume])
delta("extra_whitespace_blank_lines", [re.sub(r"\n", "\n\n  ", r) for r in S.resume])
delta("append_irrelevant_hobby_paragraph", [r + "\nInterests: cricket, travelling, photography. References available on request." for r in S.resume])
def alias_swap(t):
    def f(m):
        w = m.group(0).lower()
        for c, al in SKILLS.items():
            if w == c and len(al) > 1: return rng.choice(al[1:])
        return m.group(0)
    return re.sub(r"[A-Za-z][A-Za-z0-9+#./-]*", f, t)
delta("alias_substitution_resume", [alias_swap(r) for r in S.resume])
# 2 keyword stuffing on truly-unsuitable pairs
U = test[test.label == "Unsuitable"].sample(150, random_state=1).reset_index(drop=True)
pu0 = pred(U.resume, U.job_description)
stuff = [r + "\nSkills: " + ", ".join(parse_jd(j)["mandatory"] + parse_jd(j)["optional"]) for r, j in zip(U.resume, U.job_description)]
pu1 = pred(stuff, U.job_description)
out["keyword_stuffing_unsuitable"] = dict(n=len(U), pct_suitable_before=float((pu0 >= 70).mean()), pct_suitable_after=float((pu1 >= 70).mean()),
                                         pct_not_unsuitable_after=float((pu1 >= 40).mean()), mean_score_before=float(pu0.mean()), mean_score_after=float(pu1.mean()))
# 3 negation: strong candidates told to lack 2 mandatory skills
G = test[(test.label == "Suitable") & (test.cand_type == "strong")].sample(120, random_state=2).reset_index(drop=True)
g0 = pred(G.resume, G.job_description)
def neg(r, j):
    m = parse_jd(j)["mandatory"][:2]
    return r + "\n" + " ".join(f"No hands-on experience with {s}." for s in m) if m else r
g1 = pred([neg(r, j) for r, j in zip(G.resume, G.job_description)], G.job_description)
out["negation_on_suitable"] = dict(n=len(G), mean_score_before=float(g0.mean()), mean_score_after=float(g1.mean()), pct_dropped=float((g1 < g0 - 1).mean()))
# 4 information removal (missing != mismatch)
def strip_info(r):
    keep = [l for l in r.split("\n") if not re.search(r"\b(20\d\d|19\d\d|years?|b\.?tech|b\.?e\b|bsc|b\.?sc|bca|bachelor|master|mba|diploma|m\.?tech|university|education)\b", l, re.I)]
    return "\n".join(keep)
p = delta("remove_experience_and_education_lines", [strip_info(r) for r in S.resume])
# 5 robustness to garbage input
junk = ["", "   ", "asdf qwer zxcv " * 50, "Résumé: उम्मीदवार 数据科学家 Python SQL", "A" * 150000, "\x00\x01 Python \n\n\n", "12345 67890"]
ok = 0
from matcher.inference import predict
for t in junk:
    try:
        o = predict(t, "Data Scientist. Requirements: Python, SQL, 2+ years."); json.dumps(o); ok += 1
    except Exception as e: print("FAIL", repr(t[:20]), e)
out["garbage_inputs_handled"] = f"{ok}/{len(junk)}"
# 6 latency
import time; t0 = time.time(); [predict(r, j) for r, j in zip(S.resume[:30], S.job_description[:30])]; out["latency_sec_per_prediction"] = (time.time() - t0) / 30
json.dump(out, open(ROOT / "reports" / "stress_results.json", "w"), indent=1)
print(json.dumps(out, indent=1))

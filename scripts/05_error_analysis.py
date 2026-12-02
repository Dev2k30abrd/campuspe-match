"""Root-cause analysis of misclassified test + unseen-category pairs. Writes reports/error_analysis.md and error_cases.csv"""
import sys, json, pathlib, textwrap
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from matcher.features import pair_facts
from matcher.modeling import score_to_label
from matcher.synth import SUIT_T, PART_T

RES = json.load(open(ROOT / "reports" / "results.json"))
T = pd.read_csv(ROOT / "reports" / "test_predictions.csv"); U = pd.read_csv(ROOT / "reports" / "unseen_predictions.csv")
T["grp"], U["grp"] = "test", "unseen_category"; D = pd.concat([T, U], ignore_index=True)
D["pred_label"] = score_to_label(D.pred); E = D[D.label != D.pred_label].copy()
def nearest_t(x): return min(abs(x - PART_T), abs(x - SUIT_T))
def diagnose(r):
    m = json.loads(r.meta); f = pair_facts(r.resume, r.job_description); tags = []; det = {}
    req = m["jd"]["mand"]; owned = m["owned"]
    for s, st, _ in f["mand"]: det[s] = st
    if score_to_label(r.score_clean) != r.label: tags.append("annotator-noise flipped label")
    if nearest_t(r.pred) < 5 and nearest_t(r.score_true) < 5: tags.append("boundary case (<5 pts from threshold)")
    miss = [s for s in req if owned.get(s, 0) == 1.0 and det.get(s, "absent") in ("absent",) and s not in m.get("negated", [])]
    if miss: tags.append("skill extraction miss (owned skill not detected): " + ",".join(miss[:3]))
    fake = [s for s in req if owned.get(s, 0) == 0 and det.get(s) in ("applied", "listed")]
    if fake: tags.append("false credit (inflated/listed-only skill): " + ",".join(fake[:3]))
    half = [s for s in req if owned.get(s, 0) == 0.5 and det.get(s) in ("applied", "listed")]
    if half: tags.append("proficiency ambiguity (beginner credited as full): " + ",".join(half[:3]))
    ce, te, er = f["r"]["exp_years"], m["true_exp"], m["jd"]["exp_req"]
    if ce is None and er and te < er: tags.append("experience not stated while truly below requirement")
    elif ce is not None and abs(ce - te) > 1.5: tags.append(f"experience mis-parsed (parsed {ce:g}y vs true {te}y)")
    if m["jd"]["edu_req"] and not m["edu_stated"] and m["edu"] < m["jd"]["edu_req"]: tags.append("education not stated while truly below requirement")
    if m["jd"]["un_m"]: tags.append("JD has out-of-lexicon skills")
    if not tags: tags.append("residual model error")
    return tags
E["tags"] = E.apply(diagnose, axis=1)
E["primary"] = E.tags.apply(lambda t: t[0].split(":")[0].split(" (")[0])
cnt = E.primary.value_counts()
E["err_type"] = np.where(E.pred > E.score_true, "over-estimate", "under-estimate")
E["sev"] = np.where((E.label == "Suitable") & (E.pred_label == "Unsuitable") | (E.label == "Unsuitable") & (E.pred_label == "Suitable"), "severe", "adjacent")
E.drop(columns=["resume", "job_description"]).to_csv(ROOT / "reports" / "error_cases.csv", index=False)
L = ["# Error analysis", "", f"Errors are class errors (true vs predicted suitability) on the held-out **test** split ({len(T)} pairs) and the **unseen job-category** split ({len(U)} pairs).",
     f"Total misclassified: {len(E)} / {len(D)} ({len(E)/len(D):.1%}); severe (Suitable<->Unsuitable): {(E.sev=='severe').sum()}; over-estimates {(E.err_type=='over-estimate').sum()}, under-estimates {(E.err_type=='under-estimate').sum()}.", "",
     "## Root-cause distribution (first matching tag, automated diagnosis against the generator's latent ground truth)", "", "| root cause | errors | share |", "|---|---|---|"]
for k, v in cnt.items(): L.append(f"| {k} | {v} | {v/len(E):.0%} |")
L += ["", "Any-tag prevalence among errors (an error can carry several tags):", ""]
anyc = pd.Series([t.split(":")[0].split(" (")[0] for ts in E.tags for t in ts]).value_counts()
for k, v in anyc.items(): L.append(f"- {k}: {v} ({v/len(E):.0%})")
L += ["", "## Performance across profiles and job categories", "", "| slice | n | MAE | macro-F1 | severe-err |", "|---|---|---|---|---|"]
for name, d in (("candidate type", RES["by_cand_type"]), ("seniority", RES["by_seniority"]), ("resume format", RES["by_resume_fmt"]), ("JD format", RES["by_jd_fmt"]), ("job category", RES["by_category"])):
    for k, v in d.items(): L.append(f"| {name}: {k} | {v['n']} | {v['mae']:.1f} | {v['macro_f1']:.2f} | {v['severe_err']:.1%} |")
# pick 6 diverse worked examples
picked, seen = [], set()
for _, r in E.assign(gap=(E.pred - E.score_true).abs()).sort_values("gap", ascending=False).iterrows():
    if r.primary in seen and len(picked) >= 3: continue
    picked.append(r); seen.add(r.primary)
    if len(picked) == 6: break
L += ["", "## Worked examples (largest errors, one per distinct root cause where possible)", ""]
for i, r in enumerate(picked, 1):
    m = json.loads(r.meta)
    L += [f"### Case {i}: {r.job_category} ({r.grp}) -- true **{r.label}** ({r.score_true:.0f}) vs predicted **{r.pred_label}** ({r.pred:.0f})", "",
          f"- Candidate type (generator): `{r.cand_type}`; JD seniority `{r.seniority}`; required years {m['jd']['exp_req']}, true years {m['true_exp']}",
          f"- Mandatory skills required: {', '.join(m['jd']['mand'] + m['jd']['un_m'])}",
          f"- Truly owned (1=full, .5=beginner): " + json.dumps({k: v for k, v in m['owned'].items() if k in m['jd']['mand'] + m['jd']['un_m']}),
          f"- Diagnosis: " + "; ".join(r.tags), "", "```", textwrap.shorten(r.resume.replace("\n", " | "), 650), "```", ""]
fix = {"annotator-noise flipped label": "Irreducible with this label source; quantify with inter-annotator agreement (collect 2 labels on 200 pairs) and report an accuracy ceiling.",
       "boundary case": "Report scores/confidence rather than hard classes near thresholds; target: <=20% of Low-confidence predictions auto-decided.",
       "skill extraction miss": "Add fuzzy matching (edit distance<=1 on tokens >=6 chars) + alias mining from unmatched JD tokens; target: recall of owned required skills 0.90 -> 0.95.",
       "false credit": "Penalise listed-only skills in dense lists and add an evidence-in-context feature (skill co-occurs with a verb/project); target: stuffing success rate < 10%.",
       "proficiency ambiguity": "Add proficiency cues (years-per-skill, 'led', 'architected' vs 'assisted'); target: reduce beginner-as-full credit by half.",
       "experience not stated": "Ask for / infer tenure from dated roles; surface as information gap (already done) and route to manual review.",
       "education not stated": "Same: information gap; route to manual review.",
       "experience mis-parsed": "Handle overlapping part-time roles & career breaks; add unit tests per date format; target: tenure within 1y for 95% of dated resumes.",
       "JD has out-of-lexicon skills": "Grow lexicon from corpus (skill-phrase mining) and use sentence embeddings offline for semantic matching of unseen skills.",
       "residual model error": "Inspect with SHAP-like occlusion; consider more training pairs per hard slice."}
L += ["## Recommended measurable improvements", ""] + [f"- **{k}** -> {v}" for k, v in fix.items()]
open(ROOT / "reports" / "error_analysis.md", "w").write("\n".join(L)); print("\n".join(L)[:6000])

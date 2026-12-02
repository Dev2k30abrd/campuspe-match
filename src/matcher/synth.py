"""Synthetic dataset generator (resume, job description) -> suitability.

WHY SYNTHETIC: no public dataset has (resume, JD, human suitability label) triples with
licensing suitable for redistribution, and CampusPe supplies none. We therefore generate
candidate profiles and JDs from a *latent structured world* (true skills, true proficiency,
true experience, true education) and render them to noisy free text in 3 resume styles and
3 JD styles. The label comes from the latent truth (NOT from the rendered text), so the
model must recover it from unstructured text -- parsing errors, aliasing, missing info and
keyword stuffing are real sources of difficulty.

LABEL = rubric score (mandatory skills 62%, optional 8%, experience 20%, education 10%)
+ Gaussian annotator-noise (sd=4 points) -> thresholds (>=70 Suitable, >=40 Partial).
Documented limitation: labels encode OUR rubric, not real recruiter judgement.
"""
import json
import random
import re

import numpy as np
import pandas as pd

from .taxonomy import ROLES, SEEN_ROLES, UNSEEN_ROLES, SKILLS, NOVEL_SKILLS

REF_YEAR = 2026
SUIT_T, PART_T = 70.0, 40.0
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]

_ACR = {"sql", "aws", "gcp", "css", "html", "seo", "sem", "gst", "nlp", "llm", "rag", "etl", "oop", "sdlc", "ios",
        "ml", "dsa", "ci/cd", "siem", "sap", "hris", "owasp", "ppc", "api", "uml", "bpmn", "erp"}
_NOUNS = {
 "Data Scientist": ["churn prediction models", "demand forecasting pipeline", "customer segmentation study", "fraud scoring model"],
 "ML Engineer": ["model serving platform", "training pipeline", "recommendation service", "inference APIs"],
 "Data Analyst": ["sales dashboards", "weekly KPI reports", "cohort analysis", "reporting automation"],
 "Backend Developer": ["order management service", "payment APIs", "inventory backend", "auth service"],
 "Frontend Developer": ["customer portal UI", "admin dashboard", "checkout flow", "design-system components"],
 "Full-Stack Developer": ["booking web app", "e-commerce platform", "internal tools suite", "SaaS dashboard"],
 "DevOps Engineer": ["deployment pipelines", "cluster setup", "infra automation", "release process"],
 "Mobile Developer": ["delivery app", "banking app screens", "offline-first app", "fitness tracker app"],
 "QA Engineer": ["regression suite", "release test cycles", "test plans", "bug triage process"],
 "Cybersecurity Analyst": ["SOC alert triage", "vulnerability scans", "security audits", "incident playbooks"],
 "Business Analyst": ["requirement workshops", "process maps", "BRD documents", "UAT cycles"],
 "Digital Marketing Specialist": ["lead-gen campaigns", "organic traffic growth", "newsletter programme", "brand campaigns"],
 "HR Executive": ["hiring drives", "joining formalities", "engagement activities", "monthly payroll cycle"],
 "Accountant / Finance Analyst": ["month-end closing", "GST returns", "vendor payments", "audit schedules"],
}
_FIELDS = {"cs": ["Computer Science", "Information Technology", "Computer Applications"],
           "data": ["Data Science", "Statistics", "Mathematics"],
           "eng": ["Electronics Engineering", "Electrical Engineering"],
           "business": ["Commerce", "Business Administration", "Management", "Finance"]}
_TECH_ROLES_FIELDS = ["cs", "cs", "data", "eng"]
_BIZ_ROLES = {"Digital Marketing Specialist", "HR Executive", "Accountant / Finance Analyst", "Business Analyst"}
_COMPANIES = ["Zentech Solutions", "BlueOrbit Pvt Ltd", "Nexa Labs", "Infraline Systems", "Kaveri Digital", "Orion Retail",
              "PixelForge", "Medhavi Analytics", "Sutra Finserv", "Lotus Software", "Arka Consulting", "Vistara Tech"]
_UNIS = ["CSVTU Bhilai", "NIT Raipur", "Pune University", "VIT Vellore", "Delhi University", "Anna University", "IIIT Hyderabad"]
_FIRST = ["Aarav", "Diya", "Rohan", "Ananya", "Kabir", "Meera", "Vikram", "Sneha", "Arjun", "Isha", "Neha", "Rahul", "Priya", "Aditya"]
_LAST = ["Sharma", "Verma", "Patel", "Nair", "Iyer", "Singh", "Reddy", "Gupta", "Das", "Mishra", "Kulkarni", "Joshi"]
_HOBBIES = ["cricket", "travelling", "photography", "reading", "chess", "music", "badminton", "blogging"]
_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_VERBS = ["Developed", "Built", "Implemented", "Designed", "Delivered", "Maintained", "Improved", "Automated"]


def surf(skill, rng):
    if skill not in SKILLS:  # novel (out-of-lexicon) skill: keep verbatim
        return skill
    al = SKILLS[skill]
    s = skill if rng.random() < 0.6 else rng.choice(al)
    if s in _ACR:
        return s.upper()
    return " ".join(w.capitalize() if w not in ("and",) else w for w in s.split(" "))


def _join(items):
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ------------------------------------------------------------------------------ JD
def gen_jd(rng, role, jd_id):
    R = ROLES[role]
    sen = rng.choices(["junior", "mid", "senior"], [0.35, 0.40, 0.25])[0]
    exp_req = {"junior": rng.choice([0, 0, 1]), "mid": rng.choice([2, 3, 4]), "senior": rng.choice([5, 6, 8])}[sen]
    k_core = rng.randint(3, min(5, len(R["core"])))
    mand = rng.sample(R["core"], k_core) + rng.sample(R["secondary"], rng.randint(0, 2))
    pool = [s for s in R["secondary"] + R["extra"] if s not in mand]
    opt = rng.sample(pool, min(len(pool), rng.randint(2, 4)))
    un_m = rng.sample(NOVEL_SKILLS, rng.choice([1, 2])) if rng.random() < 0.30 else []
    un_o = rng.sample([n for n in NOVEL_SKILLS if n not in un_m], 1) if rng.random() < 0.20 else []
    edu_req = rng.choices([None, 2, 3, 1], [0.2, 0.6, 0.1, 0.1])[0]
    fld = "business" if role in _BIZ_ROLES and role != "Business Analyst" else rng.choice(_TECH_ROLES_FIELDS)
    edu_txt = {None: None, 1: "Diploma or equivalent in a relevant discipline", 2: f"Bachelor's degree in {rng.choice(_FIELDS[fld])} or related field",
               3: f"Master's degree in {rng.choice(_FIELDS[fld])} or related field"}[edu_req]
    title = {"junior": "Junior ", "mid": "", "senior": "Senior "}[sen] + role
    if exp_req == 0 and sen == "junior" and rng.random() < 0.5:
        exp_txt = rng.choice(["Freshers are welcome to apply", "Entry-level role, 0-1 years of experience", "No prior experience required"])
        exp_req = 0
    else:
        exp_txt = rng.choice([f"{exp_req}+ years of experience in a similar role", f"{exp_req}-{exp_req + 2} years of relevant experience",
                              f"Minimum {exp_req} years of professional experience"])
    M = [surf(s, rng) for s in mand] + un_m
    O = [surf(s, rng) for s in opt] + un_o
    rng.shuffle(M)
    fmt = rng.choice(["A", "B", "C"])
    resp = [f"{rng.choice(_VERBS)} and own {rng.choice(_NOUNS[role])}", "Collaborate with cross-functional teams",
            "Write clean, documented work and participate in reviews", "Take ownership of deliverables and timelines"]
    if fmt == "A":
        lines = [f"{title} - {rng.choice(_COMPANIES)}", f"About the role: We are hiring a {title} to join our growing team in {rng.choice(['Pune','Bengaluru','Mumbai','Remote'])}.",
                 "Responsibilities:"] + [f"- {r}" for r in resp[:3]] + ["Requirements:"]
        lines += [f"- Strong hands-on experience with {m}" if rng.random() < 0.5 else f"- Proficiency in {m}" for m in M]
        lines.append(f"- {exp_txt}")
        if edu_txt:
            lines.append(f"- {edu_txt}")
        if O:
            lines += ["Nice to have:"] + [f"- {o}" for o in O]
    elif fmt == "B":
        t = (f"We are looking for a {title}. {resp[0]}. You should have solid experience with {_join(M)}. {exp_txt}. ")
        if edu_txt:
            t += edu_txt + ". "
        if O:
            t += f"Knowledge of {_join(O)} is a plus. "
        t += resp[1] + "."
        lines = [t]
    else:
        lines = [f"Job Title: {title}", f"Required skills: {', '.join(M)}", f"Experience: {exp_txt}"]
        if edu_txt:
            lines.append(f"Education: {edu_txt}")
        if O:
            lines.append(f"Preferred: {', '.join(O)}")
        lines.append(f"Role: {resp[0]}.")
    meta = dict(jd_id=jd_id, role=role, seniority=sen, mand=mand, opt=opt, un_m=un_m, un_o=un_o,
                exp_req=exp_req, edu_req=edu_req, fmt=fmt)
    return "\n".join(lines), meta


# ------------------------------------------------------------------------------ candidate
def _typo(text, rng, p=0.012):
    def f(m):
        w = m.group(0)
        if len(w) >= 6 and rng.random() < p:
            i = rng.randint(1, len(w) - 3)
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w
    return re.sub(r"[A-Za-z]{6,}", f, text)


def gen_candidate(rng, jd_meta, ctype):
    role = jd_meta["role"]
    R = ROLES[role]
    mand, un_m = jd_meta["mand"], jd_meta["un_m"]
    allm = mand + un_m
    p_own = {"strong": rng.uniform(0.85, 1.0), "gaps": rng.uniform(0.5, 0.85), "weak": rng.uniform(0.1, 0.5),
             "cross": rng.uniform(0.0, 0.2)}[ctype]
    home = role if ctype != "cross" else rng.choice([r for r in ROLES if r != role])
    owned = {}
    for s in allm:
        if rng.random() < p_own:
            owned[s] = 1.0 if rng.random() > 0.2 else 0.5
    for s in jd_meta["opt"] + jd_meta["un_o"]:
        if rng.random() < (0.6 if ctype in ("strong", "gaps") else 0.2):
            owned[s] = 1.0
    H = ROLES[home]
    for s in H["core"]:
        if rng.random() < 0.65 and (ctype == "cross" or s not in allm):
            owned.setdefault(s, 1.0)
    for s in H["secondary"]:
        if rng.random() < 0.3 and (ctype == "cross" or s not in allm):
            owned.setdefault(s, 1.0)
    if rng.random() < 0.15:
        owned[rng.choice(NOVEL_SKILLS)] = 1.0
    missing = [s for s in allm if s not in owned]
    negated = [s for s in missing if rng.random() < 0.08]
    inflated = []
    if missing and rng.random() < 0.15:  # keyword inflation: skills pasted into the skills line without evidence
        k = len(missing) if rng.random() < 0.5 else min(len(missing), rng.randint(2, 6))
        inflated = rng.sample(missing, k)
    jd_exp = jd_meta["exp_req"]
    true_exp = {"strong": jd_exp + rng.randint(-1, 3), "gaps": jd_exp + rng.randint(-3, 2)}.get(ctype, rng.randint(0, 6))
    true_exp = int(np.clip(true_exp, 0, 15))
    edu = rng.choices([2, 3, 1, 4], [0.65, 0.2, 0.12, 0.03])[0]
    return dict(role=home, ctype=ctype, owned=owned, negated=negated, inflated=inflated, true_exp=true_exp, edu=edu)


def render_resume(rng, c):
    home = c["role"]
    skl = [s for s in c["owned"]]
    names = rng.choice(_FIRST) + " " + rng.choice(_LAST)
    lvl1 = [s for s in skl if c["owned"][s] == 1.0]
    lvl_half = [s for s in skl if c["owned"][s] == 0.5]
    in_list, in_bul = [], []
    for s in lvl1:
        a, b = rng.random() < 0.8, rng.random() < 0.7
        if not a and not b:
            a = True
        if a:
            in_list.append(s)
        if b:
            in_bul.append(s)
    fake = [s for s in c["inflated"]]
    list_items = [surf(s, rng) for s in in_list + fake]
    rng.shuffle(list_items)
    # experience entries
    yrs = c["true_exp"]
    fmt = rng.choices(["A", "B", "C"], [0.55, 0.25, 0.20])[0]
    exp_style = rng.choices(["dates", "stated", "both", "none"], [0.4, 0.2, 0.28, 0.12])[0]
    edu_stated = rng.random() > 0.10
    n_jobs = 0 if yrs == 0 else (1 if yrs < 4 else 2)
    jobs, cur_end = [], REF_YEAR + 0.9
    remaining = yrs
    for j in range(n_jobs):
        d = remaining if j == n_jobs - 1 else max(1, remaining // 2)
        end_y = int(cur_end)
        start_y = max(1990, end_y - d)
        present = (j == 0 and rng.random() < 0.5)
        end_txt = "Present" if present else f"{rng.choice(_MON)} {end_y}"
        jobs.append((f"{rng.choice(_MON)} {start_y}", end_txt))
        remaining -= d
        cur_end = start_y - 0.1
    bullets = []
    bs = in_bul[:]
    rng.shuffle(bs)
    while bs:
        k = min(len(bs), rng.randint(1, 3))
        grp, bs = bs[:k], bs[k:]
        bullets.append(f"{rng.choice(_VERBS)} {rng.choice(_NOUNS[home])} using {_join([surf(s, rng) for s in grp])}")
    weak_lines = []
    if lvl_half:
        w = [surf(s, rng) for s in lvl_half]
        weak_lines.append(rng.choice(["Basic knowledge of {}", "Familiar with {}", "Currently learning {}", "Exposure to {} through coursework"]).format(_join(w)))
    for s in c["negated"]:
        weak_lines.append(rng.choice(["No hands-on experience with {}", "Have not worked with {}", "No experience in {}"]).format(surf(s, rng)))
    dtxt = f"{max(1,int(yrs))}+ years of experience" if yrs else "Fresher"
    summary_bits = [f"{home} professional" if yrs else f"Aspiring {home}"]
    if exp_style in ("stated", "both"):
        summary_bits.append(dtxt)
    deg_name = {1: "Diploma", 2: rng.choice(["B.Tech", "B.E.", "B.Sc", "BCA", "Bachelor of Science"]),
                3: rng.choice(["M.Tech", "MBA", "M.Sc", "Master of Computer Applications"]), 4: "PhD"}[c["edu"]]
    fld_key = "business" if home in _BIZ_ROLES and home != "Business Analyst" else rng.choice(_TECH_ROLES_FIELDS)
    y2 = REF_YEAR - yrs - rng.randint(0, 1)
    edu_line = f"{deg_name} in {rng.choice(_FIELDS[fld_key])}, {rng.choice(_UNIS)}, {y2 - 4} - {y2}"
    L = [names, f"{names.split()[0].lower()}@mail.com | +91 9{rng.randint(10**8, 10**9 - 1)}"]
    if fmt == "A":
        L.append("Summary: " + ", ".join(summary_bits))
        L.append(rng.choice(["Skills", "Technical Skills", "Key Skills"]) + ": " + ", ".join(list_items))
        if weak_lines and rng.random() < 0.7:
            L.append(weak_lines.pop(0))
        if jobs and exp_style != "stated" and exp_style != "none":
            L.append("Experience")
            for (a, b), nb in zip(jobs, range(len(jobs))):
                L.append(f"{home} at {rng.choice(_COMPANIES)}, {a} - {b}")
                for bl in bullets[nb::len(jobs)]:
                    L.append("- " + bl)
        else:
            L.append("Experience")
            L += ["- " + b for b in bullets]
        L += ["- " + w for w in weak_lines]
        if rng.random() < 0.6:
            L += ["Projects", f"- Capstone: {rng.choice(_NOUNS[home])}"]
        if edu_stated:
            L += ["Education", edu_line]
        if rng.random() < 0.3:
            L += ["Certifications", "- Certified professional course, 2024"]
        if rng.random() < 0.7:
            L.append("Interests: " + ", ".join(rng.sample(_HOBBIES, 3)))
    elif fmt == "B":
        t = f"I am a {', '.join(summary_bits)}. "
        if bullets:
            t += " ".join(b + "." for b in bullets) + " "
        if list_items:
            t += f"My toolkit includes {', '.join(list_items)}. "
        t += " ".join(w + "." for w in weak_lines) + " "
        if edu_stated:
            t += f"I hold a {edu_line}. "
        if jobs and exp_style in ("dates", "both"):
            t += " ".join(f"Worked as {home} at {rng.choice(_COMPANIES)} ({a} - {b})." for a, b in jobs)
        L.append(t)
    else:
        L += ["Skills: " + " | ".join(list_items)]
        if jobs and exp_style != "stated" and exp_style != "none":
            L += [f"Experience: {home}, {a} - {b}" for a, b in jobs]
        elif exp_style in ("stated", "both"):
            L.append(f"Experience: {dtxt}")
        L += weak_lines
        if bullets:
            L += ["Work: " + "; ".join(bullets[:3])]
        if edu_stated:
            L.append("Education: " + edu_line)
    text = "\n".join(L)
    if rng.random() < 0.08:
        text = text.lower()
    exp_known = exp_style != "none" and not (yrs == 0 and fmt == "A" and False)
    return _typo(text, rng), dict(exp_style=exp_style, edu_stated=edu_stated, fmt=fmt)


# ------------------------------------------------------------------------------ label
def latent_score(rng, jd, c):
    allm = jd["mand"] + jd["un_m"]
    allo = jd["opt"] + jd["un_o"]
    mand = np.mean([c["owned"].get(s, 0.0) for s in allm])
    opt = np.mean([c["owned"].get(s, 0.0) for s in allo]) if allo else 1.0
    er = jd["exp_req"]
    exp_term = 1.0 if er <= 0 else min(c["true_exp"] / er, 1.0)
    er_ = jd["edu_req"]
    edu_term = 1.0 if er_ is None else (1.0 if c["edu"] >= er_ else 0.5 if c["edu"] == er_ - 1 else 0.2)
    s = 100 * (0.62 * mand + 0.08 * opt + 0.20 * exp_term + 0.10 * edu_term)
    if mand < 0.3:
        s *= 0.6
    clean = s
    s = float(np.clip(s + rng.gauss(0, 4.0), 0, 100))
    return s, clean, dict(mand=mand, opt=opt, exp_term=exp_term, edu_term=edu_term)


def to_label(score):
    return "Suitable" if score >= SUIT_T else "Partially Suitable" if score >= PART_T else "Unsuitable"


def build_dataset(roles, n_jd_per_role, per_jd, seed, jd_offset=0):
    rng = random.Random(seed)
    rows = []
    jid = jd_offset
    for role in roles:
        for _ in range(n_jd_per_role):
            jd_text, jm = gen_jd(rng, role, jid)
            ctypes = rng.choices(["strong", "gaps", "weak", "cross"], [0.30, 0.28, 0.20, 0.22], k=per_jd)
            for ct in ctypes:
                c = gen_candidate(rng, jm, ct)
                rt, rmeta = render_resume(rng, c)
                sc, clean, parts = latent_score(rng, jm, c)
                rows.append(dict(jd_id=jid, job_category=role, resume=rt, job_description=jd_text,
                                 score_true=round(sc, 2), score_clean=round(clean, 2), label=to_label(sc),
                                 cand_type=ct, jd_fmt=jm["fmt"], resume_fmt=rmeta["fmt"], seniority=jm["seniority"],
                                 meta=json.dumps(dict(jd=jm, owned=c["owned"], negated=c["negated"], inflated=c["inflated"],
                                                      true_exp=c["true_exp"], edu=c["edu"], parts=parts, **rmeta))))
            jid += 1
    return pd.DataFrame(rows)

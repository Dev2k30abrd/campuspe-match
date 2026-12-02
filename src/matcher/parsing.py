"""Information extraction from unstructured resume / JD text.

Extraction is deliberately rule-based and label-free. The ML model sits on top of
these facts (plus text-similarity features) and decides how much each fact matters.
Missing information is represented explicitly (None) and never silently treated as a
negative.
"""
import re
from functools import lru_cache

from .taxonomy import SKILLS

# Reference "today" for resolving "Present" in date ranges. Fixed for reproducibility.
REF_YEAR, REF_MONTH = 2026, 12


def set_reference_date(year: int, month: int):
    global REF_YEAR, REF_MONTH
    REF_YEAR, REF_MONTH = year, month
    parse_resume.cache_clear()
    parse_jd.cache_clear()


# ----------------------------------------------------------------------------- skills
_ALIAS2CANON = {}
for _c, _aliases in SKILLS.items():
    for _a in _aliases:
        _ALIAS2CANON[_a.lower()] = _c
_alts = sorted(_ALIAS2CANON, key=len, reverse=True)
_SKILL_RE = re.compile(
    r"(?<![a-z0-9+#])(" + "|".join(re.escape(a) for a in _alts) + r")(?![a-z0-9+#]|\.[a-z0-9])",
    re.I)
_AMBIG_FOLLOW = {"sem": re.compile(r"\s*\d")}  # "sem 5" = semester, not search marketing

WEAK_RE = re.compile(r"\b(basic|beginner|familiar(?:ity)?|(?<!machine )(?<!deep )learning|exposure|coursework|"
                     r"academic|theoretical|willing to learn|eager to learn|self[- ]taught basics|"
                     r"introductory|awareness)\b", re.I)
NEG_RE = re.compile(r"\b(no|not|without|never|lack(?:s|ing)?|zero|haven'?t)\b(?:\s+\w+){0,3}?\s+"
                    r"(experience|knowledge|exposure|familiarity|worked|used|hands[- ]on)\b", re.I)


def find_skills(text):
    """Return list of (canonical, start, end) for every lexicon hit in text."""
    out = []
    for m in _SKILL_RE.finditer(text):
        alias = m.group(1).lower()
        pat = _AMBIG_FOLLOW.get(alias)
        if pat and pat.match(text, m.end()):
            continue
        out.append((_ALIAS2CANON[alias], m.start(), m.end()))
    return out


# ----------------------------------------------------------------------------- sections
_RES_HEAD = re.compile(r"^\s*(?:#+\s*)?(skills?|technical skills|core competencies|key skills|tech stack|"
                       r"experience|work experience|professional experience|employment(?: history)?|internships?|"
                       r"projects?|academic projects?|education|academics|certifications?|summary|"
                       r"objective|profile|achievements|interests|hobbies|languages)\b\s*[:\-]?\s*(.*)$", re.I)
_SECTION_MAP = {"skill": "skills", "technical": "skills", "core": "skills", "key": "skills", "tech": "skills",
                "experience": "experience", "work": "experience", "professional": "experience",
                "employment": "experience", "internship": "experience",
                "project": "projects", "academic project": "projects",
                "education": "education", "academics": "education",
                "certification": "certs", "summary": "summary", "objective": "summary",
                "profile": "summary", "achievements": "other", "interests": "other",
                "hobbies": "other", "languages": "other"}


def _section_name(h):
    h = h.lower()
    for k, v in _SECTION_MAP.items():
        if h.startswith(k):
            return v
    return "other"


def _is_list_like(line):
    seps = len(re.findall(r"[,|;•·]", line))
    if seps < 3:
        return False
    words = len(line.split())
    return words / (seps + 1) <= 3.6


# ----------------------------------------------------------------------------- education
_EDU_PATTERNS = [
    (4, re.compile(r"\b(ph\.?\s?d|doctorate)\b", re.I)),
    (3, re.compile(r"\b(m\.?\s?tech|m\.?\s?e\.?(?=\s|,|$|\()|m\.?\s?sc|mba|m\.?\s?c\.?\s?a|master(?:'?s)?|post[- ]?graduat\w*|"
                   r"m\.?\s?s\.?(?=\s+in\b)|m\.?\s?com|pgdm)\b", re.I)),
    (2, re.compile(r"\b(b\.?\s?tech|b\.?\s?e\.?(?=\s|,|$|\()|b\.?\s?sc|b\.?\s?c\.?\s?a|b\.?\s?com|b\.?\s?b\.?\s?a|"
                   r"bachelor(?:'?s)?|undergraduate|graduate|b\.?\s?a\.?(?=\s+in\b)|degree)\b", re.I)),
    (1, re.compile(r"\b(diploma|polytechnic)\b", re.I)),
]
_FIELD_PATTERNS = {
    "cs": re.compile(r"computer|information technology|\bit\b|\bcse\b|software|bca|mca|informatics", re.I),
    "data": re.compile(r"data science|statistic|mathematic|analytics|artificial intelligence|\bai\b|machine learning", re.I),
    "eng": re.compile(r"engineering|electronics|electrical|mechanical|\bece\b|\beee\b", re.I),
    "business": re.compile(r"business|management|mba|commerce|b\.?com|finance|accounting|economics|marketing|"
                           r"human resources|\bhr\b|bba", re.I),
}
_EDU_LINE = re.compile(r"\b(b\.?\s?tech|b\.?\s?e\b|b\.?\s?sc|bca|mca|b\.?\s?com|bba|mba|m\.?\s?tech|m\.?\s?sc|"
                       r"bachelor|master|ph\.?\s?d|diploma|degree|university|college|institute|cgpa|gpa|school)\b", re.I)


def _edu_level(text):
    lvl = None
    for L, pat in _EDU_PATTERNS:
        if pat.search(text):
            lvl = L if lvl is None else max(lvl, L)
    return lvl


def _fields(text):
    return {k for k, p in _FIELD_PATTERNS.items() if p.search(text)}


# ----------------------------------------------------------------------------- experience
_MON = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
_MIDX = {m: i for i, m in enumerate(_MON.split("|"), 1)}
_RANGE = re.compile(
    r"(?:(?P<m1>" + _MON + r")[a-z]*\.?,?\s+)?(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?P<m2>" + _MON + r")[a-z]*\.?,?\s+)?(?P<y2>(?:19|20)\d{2}|present|current|till date|now|ongoing)", re.I)
_EXP_A = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:[\w/&-]+\s+){0,3}?experience", re.I)
_EXP_B = re.compile(r"experience\s*(?:of|:|-|–)?\s*(?:over\s+|around\s+|about\s+)?(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)
_EXP_M = re.compile(r"(\d+)\s*months?\s*(?:of\s+)?(?:[\w/&-]+\s+){0,2}?(?:experience|internship)", re.I)


def _months(y, m):
    return y * 12 + (m - 1)


def _experience(lines_with_sections):
    stated = []
    spans = []
    for line, sec in lines_with_sections:
        for m in _EXP_A.finditer(line):
            stated.append(float(m.group(1)))
        for m in _EXP_B.finditer(line):
            stated.append(float(m.group(1)))
        for m in _EXP_M.finditer(line):
            stated.append(int(m.group(1)) / 12.0)
        if re.search(r"\bfresher\b|no (?:prior )?(?:work )?experience", line, re.I):
            stated.append(0.0)
        if sec in ("education", "projects", "certs") or _EDU_LINE.search(line):
            continue
        weight = 0.5 if re.search(r"\bintern", line, re.I) else 1.0
        for m in _RANGE.finditer(line):
            y1 = int(m.group("y1"))
            mo1 = _MIDX.get((m.group("m1") or "jan")[:3].lower(), 1)
            e = m.group("y2").lower()
            if e.isdigit():
                y2, mo2 = int(e), _MIDX.get((m.group("m2") or "dec")[:3].lower(), 12)
            else:
                y2, mo2 = REF_YEAR, REF_MONTH
            s, t = _months(y1, mo1), _months(y2, mo2)
            if t >= s and (t - s) <= 12 * 45:
                spans.append((s, t, weight))
    date_years = None
    if spans:
        spans.sort()
        total, cs, ce, cw = 0.0, None, None, 1.0
        for s, t, w in spans:
            if cs is None:
                cs, ce, cw = s, t, w
            elif s <= ce:
                ce, cw = max(ce, t), max(cw, w)
            else:
                total += (ce - cs) * cw
                cs, ce, cw = s, t, w
        total += (ce - cs) * cw
        date_years = total / 12.0
    cands = [x for x in [max(stated) if stated else None, date_years] if x is not None]
    if not cands:
        return None, None
    src = "stated" if stated and (date_years is None or max(stated) >= date_years) else "dates"
    return round(max(cands), 2), src


# ----------------------------------------------------------------------------- resume
@lru_cache(maxsize=50000)
def parse_resume(text: str) -> dict:
    text = text or ""
    lines = [l.strip() for l in re.split(r"[\r\n]+", text) if l.strip()]
    sec = "other"
    tagged = []
    for l in lines:
        m = _RES_HEAD.match(l)
        if m and len(l.split()) <= 12 or (m and m.group(2)):
            sec = _section_name(m.group(1))
            rest = m.group(2).strip()
            if rest:
                tagged.append((rest, sec))
            continue
        tagged.append((l, sec))

    skills = {}
    for line, s in tagged:
        hits = find_skills(line)
        if not hits:
            continue
        listy = _is_list_like(line) or s == "skills"
        for canon, a, b in hits:
            window = re.split(r"[.;]\s|\s[-\u2013]\s", line[max(0, a - 70):a])[-1]
            negated = bool(NEG_RE.search(window))
            weak = bool(WEAK_RE.search(window)) and not negated
            d = skills.setdefault(canon, dict(applied=0, listed=0, weak=0, negated=0))
            if negated:
                d["negated"] += 1
            elif weak:
                d["weak"] += 1
            elif listy:
                d["listed"] += 1
            else:
                d["applied"] += 1
    for canon, d in skills.items():
        if d["negated"] > 0 and d["applied"] < 2:
            # explicit "no experience with X" outweighs a single/list mention: contradictory evidence -> weak, else negated
            if d["applied"] + d["listed"] > 0:
                d["status"], d["strength"] = "weak", 0.2
            else:
                d["status"], d["strength"] = "negated", 0.0
        elif d["applied"] > 0:
            d["status"], d["strength"] = "applied", 1.0
        elif d["listed"] > 0:
            d["status"], d["strength"] = "listed", 0.7
        elif d["weak"] > 0:
            d["status"], d["strength"] = "weak", 0.4
        else:
            d["status"], d["strength"] = "negated", 0.0

    exp_years, exp_src = _experience(tagged)
    edu_lines = [l for l, s in tagged if s == "education" or _EDU_LINE.search(l)]
    edu_text = " ".join(edu_lines)
    certs = sum(1 for l, s in tagged if s == "certs" or re.search(r"\b(certified|certification|certificate)\b", l, re.I))
    n_words = len(text.split())
    n_listed_only = sum(1 for d in skills.values() if d["status"] == "listed")
    return dict(
        skills=skills,
        exp_years=exp_years, exp_source=exp_src,
        edu_level=_edu_level(edu_text) if edu_text else None,
        edu_fields=_fields(edu_text) if edu_text else set(),
        certs=min(certs, 10), n_words=n_words,
        n_skills=len([d for d in skills.values() if d["status"] != "negated"]),
        listed_only_ratio=(n_listed_only / len(skills)) if skills else 0.0,
        has_exp_section=any(s == "experience" for _, s in tagged),
        has_projects=any(s == "projects" for _, s in tagged),
        lower=text.lower(),
    )


# ----------------------------------------------------------------------------- JD
_MAND_HEAD = re.compile(r"^\s*(?:#+\s*)?(requirements?|required(?: skills| qualifications)?|must[- ]haves?|mandatory|"
                        r"qualifications?|what you(?:'|’)?ll need|what we(?:'|’)?re looking for|you have|essential|"
                        r"key skills|skills required|eligibility|minimum qualifications)\b\s*[:\-]?\s*(.*)$", re.I)
_OPT_HEAD = re.compile(r"^\s*(?:#+\s*)?(preferred(?: skills| qualifications)?|nice[- ]to[- ]haves?|good to have|bonus(?: points)?|"
                       r"desirable|added advantage|optional|plus(?:es)?)\b\s*[:\-]?\s*(.*)$", re.I)
_RESP_HEAD = re.compile(r"^\s*(?:#+\s*)?(responsibilit\w+|what you(?:'|’)?ll do|about(?: the)? (?:role|us|company|job)|"
                        r"role|duties|job description|overview|benefits|perks|we offer|why join us|location|salary|"
                        r"company)\b\s*[:\-]?\s*(.*)$", re.I)
_OPT_INLINE = re.compile(r"\b(preferred|nice to have|nice-to-have|bonus|good to have|added advantage|desirable|a plus|is a plus|"
                         r"would be a plus|optional)\b", re.I)
_MAND_INLINE = re.compile(r"\b(must|required|mandatory|essential|should have|need to have|minimum)\b", re.I)
_STOP_CAP = set("""The A An We You Our Your They This That These Those Strong Good Excellent Ability Knowledge Experience
Experienced Proficiency Proficient Hands Working Understanding Familiarity Familiar Bachelor Bachelors Master Masters
Degree Years Year Minimum Preferred Required Requirements Responsibilities Skills Skill Role Team Company Join Looking
Candidate Candidates Must Should Nice Plus Bonus Basic Advanced Solid Deep Proven Track Record Eligibility Qualifications
Software Engineering Computer Science Information Technology Data Fresher Freshers Remote Hybrid India Mumbai Bangalore
Pune Delhi Hyderabad Chennai And Or With For In Of To On At Strong Ownership Communication Written Verbal English Apply
Equal Opportunity Employer Full Time Part Intern Internship Job Senior Junior Lead Manager Executive Analyst Developer
Engineer Specialist Scientist Title Applications Business Finance Digital Marketing Mathematics Electronics Electrical Management Administration Commerce Mobile Backend Frontend DevOps Cybersecurity Accountant Ltd Pvt Labs Statistics Technology Location Salary Benefits Perks Overview About Description Duties Education Preferably""".split())
_TECHY = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Za-z][A-Za-z0-9]*[.+#][A-Za-z0-9.+#]+|[A-Z]{2,}[a-z0-9]*)\b")
_CAP_MID = re.compile(r"(?<=[a-z,;:(/] )([A-Z][a-zA-Z0-9]{2,})\b")


def _unseen_candidates(line):
    for _c, a, b in sorted(find_skills(line), key=lambda x: -x[1]):
        line = line[:a] + " " * (b - a) + line[b:]
    c = set()
    for m in _TECHY.finditer(line):
        c.add(m.group(0))
    for m in _CAP_MID.finditer(line):
        c.add(m.group(1))
    out = []
    for t in c:
        if t in _STOP_CAP or len(t) < 3:
            continue
        if find_skills(t):
            continue
        if t.isdigit():
            continue
        out.append(t)
    return out


@lru_cache(maxsize=20000)
def parse_jd(text: str) -> dict:
    text = text or ""
    raw_lines = [l.strip(" \t•-*·") for l in re.split(r"[\r\n]+", text) if l.strip()]
    lines = []
    for l in raw_lines:  # sentence-level classification for narrative JDs
        lines += [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", l) if x.strip()]
    sec = None
    has_mand_section = any(_MAND_HEAD.match(l) and len(l.split()) <= 10 for l in lines)
    mand, opt = {}, {}
    un_m, un_o = set(), set()
    exp_lines, edu_lines = [], []
    for li, l in enumerate(lines):
        mh, oh, rh = _MAND_HEAD.match(l), _OPT_HEAD.match(l), _RESP_HEAD.match(l)
        body = l
        if oh and (len(l.split()) <= 10 or oh.group(2)):
            sec, body = "opt", oh.group(2)
        elif mh and (len(l.split()) <= 10 or mh.group(2)):
            sec, body = "mand", mh.group(2)
        elif rh and (len(l.split()) <= 10 or rh.group(2)):
            sec, body = "resp", rh.group(2)
        if not body:
            continue
        # classify the line
        if _OPT_INLINE.search(body):
            kind = "opt"
        elif _MAND_INLINE.search(body):
            kind = "mand"
        elif sec == "opt":
            kind = "opt"
        elif sec == "mand":
            kind = "mand"
        elif sec == "resp":
            kind = "opt" if has_mand_section else "mand"
        else:
            kind = "mand"
        target, un = (mand, un_m) if kind == "mand" else (opt, un_o)
        for canon, a, b in find_skills(body):
            target[canon] = target.get(canon, 0) + 1
        is_edu = bool(re.search(r"\b(degree|b\.?\s?tech|bachelor|master|mba|diploma|ph\.?d|graduate|education)\b", body, re.I))
        is_head = li == 0 or re.match(r"\s*(job title|about|role)\b", body, re.I) is not None
        if kind in ("mand", "opt") and not is_edu and not is_head:
            for u in _unseen_candidates(body):
                un.add(u)
        if re.search(r"\b(years?|yrs?|fresher|entry[- ]level)\b", body, re.I):
            exp_lines.append((body, kind))
        if re.search(r"\b(degree|b\.?\s?tech|bachelor|master|mba|diploma|ph\.?d|graduate|b\.?e\b|b\.?sc|bca|mca|m\.?tech)\b", body, re.I):
            edu_lines.append((body, kind))
    # optional never overrides mandatory
    for k in list(opt):
        if k in mand:
            del opt[k]
    un_o -= un_m
    # experience requirement
    exp_req = None
    for body, kind in exp_lines:
        if re.search(r"\b(fresher|freshers|entry[- ]level|no (?:prior )?experience (?:required|needed|necessary))\b", body, re.I):
            exp_req = 0.0 if exp_req is None else min(exp_req, 0.0)
            continue
        if kind == "opt" and exp_req is not None:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", body, re.I)
        if m:
            v = float(m.group(1))
        else:
            m = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", body, re.I)
            if not m:
                continue
            v = float(m.group(1))
        if v > 20:
            continue
        exp_req = v if exp_req is None else max(exp_req, v)
    # education requirement
    lv = [(_edu_level(b), k) for b, k in edu_lines]
    lv = [x for x, k in lv if x is not None and k == "mand"]
    edu_req = min(lv) if lv else None
    edu_text = " ".join(b for b, k in edu_lines)
    return dict(mandatory=sorted(mand), optional=sorted(opt),
                unseen_mandatory=sorted(un_m)[:8], unseen_optional=sorted(un_o)[:6],
                exp_req=exp_req, edu_req=edu_req, edu_fields=_fields(edu_text),
                has_mand_section=has_mand_section, n_words=len(text.split()), lower=text.lower())


def unseen_in_resume(name: str, resume_lower: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])", resume_lower) is not None

# Dataset preparation methodology

## Why synthetic
No public dataset provides *(resume, job description, human suitability label)* triples with redistribution-safe licences, and CampusPe supplies none. We generate data with a **latent-world simulator** (`src/matcher/synth.py`).

## Generation process
1. **JD generator**: 14 job families (11 "seen" + 3 held-out: Cybersecurity Analyst, Mobile Developer, Accountant/Finance Analyst), 3 seniority levels, 4-7 mandatory skills, 2-4 optional skills, experience and education requirement, 3 JD writing styles (sectioned, narrative paragraph, compact "Key: value"). 30% of JDs contain 1-2 mandatory **out-of-lexicon** skills (e.g. Dagster, DuckDB).
2. **Candidate generator** (per JD, 4 types: strong 30%, gaps 28%, weak 20%, cross-domain 22%): true skill ownership with proficiency (1.0 full / 0.5 beginner), true experience years, education level, optional explicit negations ("No hands-on experience with X"), and **keyword inflation** (15% of candidates paste JD skills into the skills line with no evidence; half paste *all* missing skills).
3. **Renderer**: 3 resume styles (sectioned, narrative paragraph, minimal), dated roles, summary-stated years, aliases (sklearn/scikit-learn), 12% resumes with no experience info, 10% with no education, typos (1.2% of long tokens, including skill names), lower-casing, hobby/filler text.
4. **Ground-truth label** (from the *latent* profile, never from rendered text):
   `score = 100 x (0.62 x mandatory_coverage + 0.08 x optional_coverage + 0.20 x min(exp/required,1) + 0.10 x education_fit)`, x0.6 if mandatory coverage < 30%, + Gaussian annotator noise (sd = 4 points).
   Classes: **Suitable >= 70, Partially Suitable 40-69, Unsuitable < 40.**
5. Size: 5,240 pairs = 4,400 seen-category (3,300 dev / 1,100 test, split by JD id so no JD appears in both) + 840 unseen-category (never used for training, tuning or EDA). Class mix (dev): 40% / 25% / 35%.

## Assumptions, limitations, biases
- **Labels encode our rubric, not real recruiter judgement.** Measured accuracy is accuracy at recovering that rubric from text. Real data would be noisier and the weights different. This is limitation #1.
- Generated text is cleaner and more regular than real resumes (e.g. JD mandatory-skill extraction precision/recall is 0.98/1.00 here; expect lower on real JDs).
- Skill lexicon (about 175 skills) is hand-built, India-centric tech/business; it is label-free but limits coverage. Out-of-lexicon skills fall back to literal matching.
- Biases deliberately **not** modelled/used: name, gender, college prestige, location are never features (names are random and ignored). Education enters only as a level versus the JD requirement. Real data may encode demographic bias that this synthetic set cannot reveal.
- Data quality issues handled: duplicates (JD text reused across candidates by design, so we split by JD id), missing info (explicit unknown flags), inconsistent aliases, typos, keyword stuffing, section-less text.
- Seeds: dataset seeds 42 (seen) and 777 (unseen); split seed 0.

## Reproduce
`python scripts/01_make_dataset.py` writes `data/pairs.csv` (includes latent `meta` JSON used only for evaluation and error analysis, never as a feature).

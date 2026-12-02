# Exploratory & statistical findings (DEV split only, n=3300)

Figure: `reports/figures/eda_findings.png` (panels F1-F6).

1. **F1. Labels are imbalanced and driven by candidate type.** Classes: {'Suitable': 0.404, 'Unsuitable': 0.351, 'Partially Suitable': 0.245}. Median score by candidate type: {'cross': 20.8, 'gaps': 67.4, 'strong': 86.1, 'weak': 26.7} (Kruskal-Wallis H=2202, p=0.0e+00). Consequence: accuracy alone is misleading; we report macro-F1, per-class recall and quadratic-weighted kappa.

2. **F2. Mandatory-skill coverage is the dominant signal** (Spearman rho=0.83, p<1e-100). Mean score by coverage quartile: {Interval(-0.01, 0.25, closed='right'): 20.3, Interval(0.25, 0.5, closed='right'): 50.6, Interval(0.5, 0.75, closed='right'): 68.8, Interval(0.75, 1.0, closed='right'): 82.6}. Within-bin std stays 10-17 points, i.e. experience/education still matter.

3. **F3. Misleading relationship: number of listed skills.** Raw Spearman(skill count, score)=0.51, but after controlling for required-skill coverage it is 0.10. Keyword-inflated resumes (10% of data) list more skills (10 vs 8) yet score lower (45 vs 57). A model that rewards skill count would be exploitable.

4. **F4. Lexical similarity is a weak, confounded proxy.** Spearman(TF-IDF cosine, score)=0.60. 22% of 'weak' same-role candidates have above-median cosine yet are Unsuitable: same-domain vocabulary overlaps even when mandatory skills are absent. Aliases (sklearn vs scikit-learn) also break pure lexical overlap.

5. **F5. Experience matters only relative to the requirement.** Among JDs with a requirement, Spearman(raw years, score)=0.34 vs Spearman(years/required, score)=0.31. Because the requirement is a JD-specific threshold, we engineer ratio/deficit/known-flag features (the trees learn the interaction); raw correlations alone understate its effect.

6. **F6. Missing information is common.** 13% of resumes state no experience at all and 10% omit education. Label mix vs. missing experience: chi2=1.3, p=0.53 (no significant difference, so absence of info is not itself evidence of unsuitability); parser exp-extraction rate by resume format: {'A': 0.81, 'B': 0.59, 'C': 0.81}. Missing is encoded explicitly (exp_known flag) rather than imputed as 0.

7. **F7. Anomalies.** 16 pairs have >=90% required-skill coverage but score <55 (almost all because of an experience/education gap or beginner-level credit); 1 pairs have <=20% coverage yet score >=60 (skills outside the lexicon or annotator noise). Out-of-lexicon skills appear in 30% of JDs.

8. **F8. Category-level label prior differs** (Suitable share ranges 0.35-0.45) because JD requirement counts and seniority vary; a per-category threshold would hide this, so we evaluate per category (see error analysis).


## Data quality issues found and handled
- Typos in 1.2% of long tokens (incl. skill names): handled by lexicon matching on tokens, residual misses analysed in error analysis.
- Alias variation (sklearn / scikit-learn / ML): canonicalisation via lexicon before TF-IDF.
- Section-less narrative resumes/JDs: sentence-level classification of requirement vs preferred cues.
- Inflated skill lists: evidence-strength (applied > listed-only > weak > negated) + listed-only ratio feature.
- Missing experience/education: explicit unknown flags; never imputed as a mismatch.
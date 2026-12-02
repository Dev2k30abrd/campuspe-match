# Critical thinking answers (with experimental evidence)

All numbers come from `reports/*.json` produced by the scripts. Test = 1,100 held-out pairs (JDs unseen). Unseen-category = 840 pairs from 3 job families never seen in training.

## 1. How to verify a model reporting 98% accuracy?
Treat it as a leak until proven otherwise. Checks I ran (`scripts/06_*`):
- **Trivial references**: always predicting the majority class already gives 41.6% accuracy on test; predicting the mean score gives macro-F1 0.13. Accuracy must be read against these.
- **Leakage demo**: adding a single label-derived feature (the noise-free score) to the same model lifts test accuracy from 83.9% to **95.2%** and MAE from 7.9 to 3.2. A near-perfect number is what a leak looks like; our honest model does not look like that.
- **Label-permutation test**: shuffling labels collapses CV macro-F1 to 0.17 (accuracy 0.25), so the pipeline does not extract signal from anywhere except the real label.
- **Split hygiene**: random 5-fold vs JD-grouped 5-fold give MAE 8.04 vs 8.15 and F1 0.812 vs 0.811, so in this data set JD-level grouping does not change results (grouping is kept anyway).
- Also: per-class precision/recall, confusion matrix, out-of-category test (macro-F1 0.834), calibration of confidence (error 6% in High vs 41% in Low), inspect duplicates, and check train/test gap (train F1 0.881 vs test 0.827).

## 2. Root cause of incorrect predictions?
`scripts/05_error_analysis.py` compares each failed prediction with the simulator's latent truth and tags the cause. Of 305 errors (15.7% of 1,940), by first matching cause: **false credit for unevidenced/listed-only skills 36%**, residual model error 17%, annotator-noise-flipped labels 17%, boundary cases (<5 pts from a threshold) 10%, out-of-lexicon JD skills 9%, experience not stated while truly below requirement 5%, skill-extraction miss 3%, beginner credited as full 1%. Only 12 errors (0.6%) are severe (Suitable<->Unsuitable). Full worked examples: `reports/error_analysis.md`. On real data the same procedure works with human re-labelling instead of latent truth: tag by (a) extraction wrong, (b) feature right but model wrong, (c) label wrong.

## 3. Improve without more data?
Measured on 5-fold CV (baseline tuned HGB MAE 8.15):
- Feature engineering is the main lever: removing the skills group raises MAE to 12.25, experience to 9.23; text similarity alone is 16.71. Lexical TF-IDF models score macro-F1 0.57; engineered features 0.83.
- Hyper-parameter tuning gave small gains (<0.2 MAE). Ensembling ridge+RF+HGB did **not** help (8.29). Monotonic constraints (more coverage can't lower the score) were neutral (8.17) but are kept as an option for safety.
- Adversarial/augmentation-type fixes were more valuable than tuning: adding a stuffing-aware feature and heavier keyword-inflation in training, plus conflict-aware negation, cut the share of stuffed Unsuitable resumes reaching "Suitable" from 33% to 25% and made explicit negation lower the score in 90% of cases (this stress test is not solved, see limitations).

## 4. Unseen skills, roles, candidates?
- **Unseen job roles**: 3 job families absent from training give macro-F1 **0.834** vs 0.827 on seen families, because features are role-agnostic (coverage, ratios, gaps) rather than role-specific tokens. Pure TF-IDF-product model drops to 0.23 on the same set.
- **Unseen skills**: not in lexicon -> extracted from requirement lines (capitalised/CamelCase/symbol tokens) and matched literally in the resume (`unseen_cov` feature). They are reported separately and flagged in `warnings`. Errors with out-of-lexicon skills are 28% of all errors, so this is partial coverage, not a solution (future: skill-phrase mining + embeddings).
- **Unseen candidate profiles**: missing experience/education yield explicit "not_stated" and lower confidence rather than a fabricated mismatch; very short or empty resumes return `assessment_status = insufficient_information`.
- Garbage input (empty, binary, non-English, 150k chars) handled in 7/7 tests, 18 ms per prediction.

## 5. Monitoring and degradation detection
`src/matcher/monitor.py` provides PSI and a label-free health report. Experiment: PSI of engineered features vs training: in-distribution test max PSI 0.11 (MAE 7.9); unseen job categories max PSI 1.45 driven by text-similarity and unseen-skill counts (MAE unchanged 7.9, so PSI on text features over-alerts: alert on PSI, decide with outcome metrics); format shift (newlines removed) max PSI 5.2 with 15 features > 0.25 and MAE 7.9 -> **18.4**: the monitor catches a real degradation. In production: log inputs/outputs; track weekly PSI per feature, share of Low confidence (test: 20.6% of predictions), share of `insufficient_information`, share of out-of-lexicon requirements, score distribution; sample 50-100 predictions/week for recruiter review (recall of Suitable, severe-error rate; alarm if severe errors > 2% or MAE vs reviewer > +3); retrain triggers on sustained alarms.

## 6. Three most significant limitations
1. **Synthetic, rubric-derived labels.** Reported accuracy measures recovery of our rubric, not recruiter agreement. Fix: label ~500 real pairs by 2 recruiters, report inter-rater kappa as the accuracy ceiling, fine-tune/validate on them; target QWK >= 0.7 vs humans.
2. **Keyword stuffing and false credit remain exploitable.** Pasting every JD skill into a resume lifts "Unsuitable" resumes to Suitable in 25% of cases (mean score 25 -> 50); false credit is 36% of errors. Fix: evidence-in-context features (skill with verb/project/duration), cross-check certifications, down-weight skills only in lists; target < 10% stuffing success.
3. **Brittle parsing and lexicon coverage on real documents.** Removing line breaks (as bad PDF extraction can) doubles MAE (7.9 -> 18.4); rule-based extraction was tuned on generator styles; 175-skill lexicon; experience estimated by date ranges (82% within 1 year on stated cases). Fix: layout-aware PDF extraction, section classifier trained on real resumes, lexicon mining; target exp within 1 year for 95% and MAE under format shift < 10.

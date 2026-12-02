live demo- https://campuspe-match-treetg3kmcqgennpgyup2q.streamlit.app/
# Candidate-Job Suitability Matcher (CampusPe AI/ML assignment)

Scores how well a resume fits a job description (0-100), classifies it **Suitable / Partially Suitable / Unsuitable**, lists matched skills and missing mandatory requirements, assesses experience and qualification, and explains the result.

**Approach in one paragraph.** Rule-based, label-free *extraction* (skill lexicon with aliases, negation/weak-evidence detection, section-aware JD parsing into mandatory/optional, experience from stated years and date ranges, education level) produces ~42 pair features (coverage, evidence strength, experience ratio/deficit, education gap, role affinity, keyword-stuffing signals, TF-IDF/LSA similarity). A **learned gradient-boosting regressor** (not rules, not an LLM) maps them to the score; the class follows fixed thresholds (>=70 / 40-69 / <40). Missing information is modelled explicitly and never treated as a mismatch.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py            # UI: PDF upload or text, JD text, all outputs
python predict.py examples/resume_strong.txt examples/jd_data_scientist.txt   # CLI
python -m pytest -q tests       # 12 tests
```
```python
from predict import predict      # run from repo root
out = predict(resume_text, jd_text)   # JSON-serialisable dict
```
The trained model is committed (`models/matcher.joblib`). To reproduce everything from scratch: `./run_all.sh` (~10 min, 1 CPU, fixed seeds).

## Output fields
`score`, `suitability`, `confidence {value, level}`, `assessment_status` (`ok` / `insufficient_information`), `matched_skills`, `partially_matched_skills`, `optional_skills_matched`, `missing_mandatory_requirements`, `experience_assessment`, `qualification_assessment`, `information_gaps`, `warnings`, `top_factors`, `explanation`, `score_meaning`.

**Score meaning**: estimated suitability on a rubric scale, not a probability. Rubric weights: mandatory skills 62%, optional 8%, experience 20%, education 10%. >=70 Suitable, 40-69 Partial, <40 Unsuitable.

**Missing vs mismatch**: skill not mentioned = `not_evidenced` (absence unconfirmed); resume says "no experience with X" = `confirmed_mismatch`; years/degree not stated = `not_stated` (information gap); stated but below requirement = `below_requirement` (confirmed gap). Confidence combines distance to the nearest class boundary and resume completeness; Low-confidence predictions had 41% error vs 6% for High.

## Results (details in `reports/`)
| Model (test, 1,100 pairs, unseen JDs) | MAE | macro-F1 | QWK | unseen-category macro-F1 |
|---|---|---|---|---|
| Mean-score baseline | 25.6 | 0.131 | 0.00 | 0.129 |
| TF-IDF cosine + isotonic (baseline) | 17.1 | 0.570 | 0.57 | 0.536 |
| Ridge on TF-IDF(resume)xTF-IDF(JD) (pure NLP) | 17.0 | 0.564 | 0.61 | 0.231 |
| Ridge, engineered features | 9.6 | 0.781 | 0.84 | 0.785 |
| Random forest | 8.1 | 0.832 | 0.88 | 0.826 |
| **HistGradientBoosting (final)** | **7.9** | **0.827** | **0.88** | **0.834** |

Final model: accuracy 83.9%, severe errors (Suitable<->Unsuitable) 0.5%, CV (5-fold, grouped by JD) MAE 8.14 / macro-F1 0.812, train macro-F1 0.881 (mild overfit; learning curve converges). Label-noise floor in the synthetic set is about MAE 3.2.

Robustness (`reports/stress_results.json`): case/whitespace invariance 0.0 score change; alias substitution 0.6 mean abs change; explicit negation lowers score in 90% of cases; **keyword stuffing is only partly mitigated** (25% of Unsuitable resumes become Suitable after pasting all JD skills, down from 33% before hardening); removing experience/education lines lowers scores by 13 points and flags information gaps.

## Repository map
| Path | Content |
|---|---|
| `src/matcher/` | `taxonomy`, `parsing` (extraction), `features`, `synth` (data generator), `modeling`, `inference` (`predict`), `monitor` |
| `scripts/01..06` | dataset, EDA, training/comparison/ablation, stress tests, error analysis, critical-thinking experiments |
| `DATASET.md` | dataset sources, labels, assumptions, limitations, biases |
| `reports/eda_findings.md` | 8 statistical findings + figures |
| `reports/experiment_log.md/.csv` | 23 logged experiments |
| `reports/error_analysis.md` | root-cause table, per-slice performance, 6 worked cases, measurable fixes |
| `reports/critical_thinking.md` | answers to the 6 questions with evidence |
| `tests/` | unit tests + 10 hand-written gold cases (9/10 acceptable; the miss is an out-of-lexicon-skills case predicted Partial) |

## Assumptions and limitations
1. Data and labels are **synthetic and rubric-derived**; no real recruiter validation (largest limitation).
2. Keyword stuffing/false credit remains the main error source (36% of errors).
3. Parsing is rule-based and tuned on generated styles; flattened text (no line breaks) doubles error; lexicon has ~175 skills; OCR/scanned PDFs are unsupported.
4. No demographic attributes are used, but bias cannot be audited with synthetic data.
Predictions are decision *support*, not an automated hiring decision.

## AI usage disclosure
Claude (Anthropic) was used to design and write the code, dataset generator and documentation under my direction. All numbers in the reports are produced by the included scripts; I validated behaviour with the test suite, the leakage/permutation checks and the hand-written gold cases. I should be able to explain and modify every component in the technical interview.

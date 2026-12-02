# Error analysis

Errors are class errors (true vs predicted suitability) on the held-out **test** split (1100 pairs) and the **unseen job-category** split (840 pairs).
Total misclassified: 305 / 1940 (15.7%); severe (Suitable<->Unsuitable): 12; over-estimates 176, under-estimates 129.

## Root-cause distribution (first matching tag, automated diagnosis against the generator's latent ground truth)

| root cause | errors | share |
|---|---|---|
| false credit | 110 | 36% |
| residual model error | 53 | 17% |
| annotator-noise flipped label | 51 | 17% |
| boundary case | 32 | 10% |
| JD has out-of-lexicon skills | 27 | 9% |
| experience not stated while truly below requirement | 15 | 5% |
| skill extraction miss | 9 | 3% |
| proficiency ambiguity | 4 | 1% |
| education not stated while truly below requirement | 4 | 1% |

Any-tag prevalence among errors (an error can carry several tags):

- false credit: 120 (39%)
- JD has out-of-lexicon skills: 85 (28%)
- boundary case: 60 (20%)
- residual model error: 53 (17%)
- annotator-noise flipped label: 51 (17%)
- experience not stated while truly below requirement: 40 (13%)
- skill extraction miss: 11 (4%)
- proficiency ambiguity: 8 (3%)
- education not stated while truly below requirement: 6 (2%)
- experience mis-parsed: 4 (1%)

## Performance across profiles and job categories

| slice | n | MAE | macro-F1 | severe-err |
|---|---|---|---|---|
| candidate type: cross | 255 | 7.2 | 0.55 | 0.0% |
| candidate type: gaps | 307 | 8.1 | 0.79 | 0.7% |
| candidate type: strong | 342 | 6.9 | 0.80 | 0.0% |
| candidate type: weak | 196 | 10.2 | 0.64 | 1.5% |
| seniority: junior | 430 | 9.0 | 0.80 | 0.2% |
| seniority: mid | 400 | 7.2 | 0.87 | 0.5% |
| seniority: senior | 270 | 7.2 | 0.81 | 0.7% |
| resume format: A | 589 | 7.4 | 0.85 | 0.5% |
| resume format: B | 294 | 8.2 | 0.79 | 0.7% |
| resume format: C | 217 | 8.9 | 0.81 | 0.0% |
| JD format: A | 300 | 8.0 | 0.83 | 0.3% |
| JD format: B | 350 | 7.5 | 0.85 | 0.6% |
| JD format: C | 450 | 8.1 | 0.81 | 0.4% |
| job category: Accountant / Finance Analyst | 280 | 8.1 | 0.84 | 1.1% |
| job category: Backend Developer | 120 | 8.0 | 0.86 | 0.8% |
| job category: Business Analyst | 130 | 7.7 | 0.79 | 0.8% |
| job category: Cybersecurity Analyst | 280 | 7.4 | 0.84 | 1.1% |
| job category: Data Analyst | 60 | 8.7 | 0.84 | 0.0% |
| job category: Data Scientist | 140 | 7.9 | 0.82 | 0.7% |
| job category: DevOps Engineer | 90 | 6.6 | 0.86 | 0.0% |
| job category: Digital Marketing Specialist | 110 | 7.1 | 0.82 | 0.0% |
| job category: Frontend Developer | 80 | 7.8 | 0.86 | 0.0% |
| job category: Full-Stack Developer | 90 | 7.7 | 0.82 | 0.0% |
| job category: HR Executive | 80 | 7.4 | 0.77 | 1.2% |
| job category: ML Engineer | 120 | 9.4 | 0.84 | 0.8% |
| job category: Mobile Developer | 280 | 8.2 | 0.82 | 0.4% |
| job category: QA Engineer | 80 | 8.5 | 0.81 | 0.0% |

## Worked examples (largest errors, one per distinct root cause where possible)

### Case 1: Data Scientist (test) -- true **Unsuitable** (19) vs predicted **Suitable** (86)

- Candidate type (generator): `weak`; JD seniority `junior`; required years 0, true years 4
- Mandatory skills required: scikit-learn, numpy, pandas, sql, feature engineering, Flink, Weaviate
- Truly owned (1=full, .5=beginner): {"Flink": 1.0}
- Diagnosis: false credit (inflated/listed-only skill): scikit-learn,numpy,pandas; JD has out-of-lexicon skills

```
Priya Joshi | priya@mail.com | +91 9410812797 | I am a Data Scienitst professional, 4+ years of experience. Implemented fraud scoring model using Statistical Analysis. Designed customer segmentation study using A/b Testing and Python. Designed churn prediction models using Time Series. My toolkit includes Dashboarding, Numpy, Flink, Pandas, Pytorch, Time Series, Feature Engineering, Python3, Deep Learning, Scikit-learn, Weaviate, Ab Testing, Pl/sql. Have not worked with Weaviate. I hold a B.E. in Electroincs Engineering, Anna University, 2017 - 2021.
```

### Case 2: ML Engineer (test) -- true **Unsuitable** (25) vs predicted **Suitable** (86)

- Candidate type (generator): `weak`; JD seniority `mid`; required years 3, true years 4
- Mandatory skills required: machine learning, model deployment, deep learning
- Truly owned (1=full, .5=beginner): {}
- Diagnosis: false credit (inflated/listed-only skill): machine learning,model deployment,deep learning

```
Kabir Verma | kabir@mail.com | +91 9967260827 | Summary: ML Engineer professional, 4+ years of experience | Skills: Computer Vision, Model Serving, NLP, Python, Neural Networks, Containers, Continuous Delivery, AWS, Fastapi, Kubernetes, ML, Git | Experience | - Delivered training pipeline using Fastapi and Python | - Improved training pipeline using Docker and Git | - Built model serving platform using Kubernetes | Education | Bachelor of Science in Mathematics, NIT Raipur, 2018 - 2022 | Interests: cricket, travelling, blogging
```

### Case 3: Accountant / Finance Analyst (unseen_category) -- true **Unsuitable** (22) vs predicted **Suitable** (79)

- Candidate type (generator): `weak`; JD seniority `mid`; required years 2, true years 2
- Mandatory skills required: financial reporting, reconciliation, gst
- Truly owned (1=full, .5=beginner): {}
- Diagnosis: false credit (inflated/listed-only skill): financial reporting,reconciliation,gst

```
Isha Sharma | isha@mail.com | +91 9991987749 | I am a Accountant / Finance Analyst professional, 2+ years of experience. Maintained audit schedules using Tally Erp. Designed GST reutrns using Financial Modeling. My toolkit includes Tally, GST, Reconciliation, Financial Reporting. I hold a B.E. in Finance, Pune University, 2019 - 2023.
```

### Case 4: Backend Developer (test) -- true **Suitable** (76) vs predicted **Unsuitable** (26)

- Candidate type (generator): `gaps`; JD seniority `senior`; required years 5, true years 2
- Mandatory skills required: oop, rest api, git, node.js
- Truly owned (1=full, .5=beginner): {"oop": 0.5, "rest api": 1.0, "git": 1.0, "node.js": 1.0}
- Diagnosis: residual model error

```
Ananya Kulkarni | ananya@mail.com | +91 9188616706 | Summary: Backend Developer professional, 2+ years of experience | Key Skills: Django, Git, Node.js, Rest Api | Basic knowledge of Object-oriented Programming | Experience | Backend Developer at Infraline Systems, Apr 2024 - Apr 2026 | - Automated payment APIs using Containers and K8s | Education | Bachelor of Science in Computer Applications, VIT Vellore, 2020 - 2024 | Certifications | - Certified professional course, 2024
```

### Case 5: QA Engineer (test) -- true **Partially Suitable** (43) vs predicted **Suitable** (88)

- Candidate type (generator): `weak`; JD seniority `junior`; required years 0, true years 1
- Mandatory skills required: sdlc, api testing, selenium, jira, test cases, unit testing, sql
- Truly owned (1=full, .5=beginner): {"sdlc": 1.0, "unit testing": 1.0}
- Diagnosis: annotator-noise flipped label; false credit (inflated/listed-only skill): api testing,selenium,jira

```
Rahul Kulkarni | rahul@mail.com | +91 9286276097 | I am a QA Engineer professional, 1+ years of experience. Implemented regression suite using Unit Testing, Test Automation and Cypress. Built test plans using Manual Testing and Apache Pulsar. My toolkit includes Jira, Postman, Apache Pulsar, Selenium, Junit, Agile, SDLC, Manual Testing, Test Cases, SQL, Test Automation. I hold a Bachelor of Science in Computer Applications, VIT Vellore, 2020 - 2024. Worked as QA Engineer at Vistara Tech (Aug 2025 - Feb 2026).
```

### Case 6: Data Scientist (test) -- true **Partially Suitable** (59) vs predicted **Unsuitable** (23)

- Candidate type (generator): `gaps`; JD seniority `junior`; required years 0, true years 2
- Mandatory skills required: machine learning, python, statistics, pytorch
- Truly owned (1=full, .5=beginner): {"python": 1.0, "pytorch": 0.5}
- Diagnosis: skill extraction miss (owned skill not detected): python

```
Ananya Verma | ananya@mail.com | +91 9827501338 | Skills: AWS | Data Visualization | Pandas | Pyhton | Natural Language Processing | SQL | Numpy | Scikit Learn | Experience: Data Scientist, Jun 2024 - Present | Basic knowledge of Pytorch | Work: Delivered fraud scoring model using Scikit Learn and Data Visualization; Delivered churn prediction models using Numpy and NLP; Designed demand forecasting pipeline using Pandas and AWS | Education: B.E. in Information Technology, Pune University, 2020 - 2024
```

## Recommended measurable improvements

- **annotator-noise flipped label** -> Irreducible with this label source; quantify with inter-annotator agreement (collect 2 labels on 200 pairs) and report an accuracy ceiling.
- **boundary case** -> Report scores/confidence rather than hard classes near thresholds; target: <=20% of Low-confidence predictions auto-decided.
- **skill extraction miss** -> Add fuzzy matching (edit distance<=1 on tokens >=6 chars) + alias mining from unmatched JD tokens; target: recall of owned required skills 0.90 -> 0.95.
- **false credit** -> Penalise listed-only skills in dense lists and add an evidence-in-context feature (skill co-occurs with a verb/project); target: stuffing success rate < 10%.
- **proficiency ambiguity** -> Add proficiency cues (years-per-skill, 'led', 'architected' vs 'assisted'); target: reduce beginner-as-full credit by half.
- **experience not stated** -> Ask for / infer tenure from dated roles; surface as information gap (already done) and route to manual review.
- **education not stated** -> Same: information gap; route to manual review.
- **experience mis-parsed** -> Handle overlapping part-time roles & career breaks; add unit tests per date format; target: tenure within 1y for 95% of dated resumes.
- **JD has out-of-lexicon skills** -> Grow lexicon from corpus (skill-phrase mining) and use sentence embeddings offline for semantic matching of unseen skills.
- **residual model error** -> Inspect with SHAP-like occlusion; consider more training pairs per hard slice.
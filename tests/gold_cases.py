"""Hand-written cases (NOT produced by the synthetic generator) with human-judged acceptable labels.
They act as an independent sanity set; n is tiny, so treat as smoke-level evidence only."""
S, P, U = "Suitable", "Partially Suitable", "Unsuitable"
DS_JD = open(__file__.replace("tests/gold_cases.py", "examples/jd_data_scientist.txt")).read()
DS_RES = open(__file__.replace("tests/gold_cases.py", "examples/resume_strong.txt")).read()
BACKEND_JD = """Senior Backend Developer
Requirements:
- 6+ years of backend development experience
- Python, Django, PostgreSQL, REST APIs, Docker
- Bachelor's degree in Computer Science or related field
Nice to have: Kubernetes, Kafka"""
DEVOPS_JD = """DevOps Engineer
Required skills: Docker, Kubernetes, Terraform, AWS, Linux, CI/CD
Experience: 3+ years of relevant experience
Education: Bachelor's degree in Engineering or related field"""
GOLD = [
 dict(id="strong_ds", resume=DS_RES, jd=DS_JD, ok=[S]),
 dict(id="hr_vs_ds", resume="""Neha Verma
Skills: Recruitment, Onboarding, Payroll, Employee Engagement, HR Policies, Excel
Experience
HR Executive at Arka Consulting, Mar 2019 - Present
- Managed hiring drives and onboarding for 120 employees; ran monthly payroll cycle
Education
MBA in Human Resources, Pune University, 2015 - 2017""", jd=DS_JD, ok=[U]),
 dict(id="fresher_analyst_partial", resume="""Rohan Das
Skills: SQL, Excel
Basic knowledge of Power BI
Projects
- Sales analysis project using SQL and Excel
Education
B.Sc in Statistics, Delhi University, 2021 - 2024""", jd="""Junior Data Analyst
Freshers are welcome.
Requirements:
- SQL, Excel, Power BI
- Bachelor's degree in Statistics, Mathematics or related field""", ok=[P, S]),
 dict(id="keyword_stuffed", resume="""Isha Singh
Skills: Python, Django, PostgreSQL, REST API, Docker, Kubernetes, Kafka, AWS, Azure, GCP, Redis, MongoDB, GraphQL, Java, Spring Boot, Microservices, System Design, Terraform, Jenkins, Linux, React, Angular, Vue
Education
B.Tech in Computer Science, VIT Vellore, 2022 - 2026""", jd=BACKEND_JD, ok=[U, P]),
 dict(id="negated_devops", resume="""Vikram Reddy
Skills: Docker, Linux, AWS, Git
Experience
Systems Engineer at Zentech Solutions, Jan 2021 - Present
- Maintained Linux servers and containerised services using Docker on AWS
- No experience with Kubernetes or Terraform
Education
B.E. in Electronics Engineering, Anna University, 2016 - 2020""", jd=DEVOPS_JD, ok=[P, U]),
 dict(id="unseen_skills", resume="""Meera Nair
Skills: Python, SQL, Dagster, DuckDB
Experience
Data Engineer at Kaveri Digital, Jan 2023 - Present
- Built Dagster pipelines on DuckDB with Python and SQL
Education
B.Tech in Information Technology, IIIT Hyderabad, 2018 - 2022""", jd="""Data Engineer
Requirements:
- 2+ years of experience
- Python, SQL, Dagster, DuckDB
- Bachelor's degree in Computer Science or IT""", ok=[S]),
 dict(id="underexperienced_senior", resume="""Kabir Joshi
Skills: Python, Django, PostgreSQL, REST API, Docker
Experience
Backend Developer at PixelForge, Jan 2025 - Present
- Built payment APIs using Django, PostgreSQL and Docker
Education
B.Tech in Computer Science, CSVTU Bhilai, 2020 - 2024""", jd=BACKEND_JD, ok=[P]),
 dict(id="missing_exp_edu", resume="""Priya Iyer
Skills: Python, SQL, Pandas, Scikit-learn, Statistics, Machine Learning
- Built churn models using Python, Pandas and Scikit-learn; statistical analysis in SQL""", jd=DS_JD, ok=[S, P]),
 dict(id="marketing_match", resume="""Ananya Gupta
Skills: SEO, Google Analytics, Social Media Marketing, Content Marketing, Email Marketing, SEM
Experience
Digital Marketing Specialist at Lotus Software, Jun 2020 - Present
- Grew organic traffic 80% via SEO and content marketing; ran email marketing and Google Ads campaigns
Education
BBA in Marketing, Delhi University, 2016 - 2019""", jd="""Digital Marketing Specialist
Requirements:
- 3+ years of experience
- SEO, Google Analytics, Content Marketing, Email Marketing, Social Media Marketing
- Bachelor's degree""", ok=[S]),
 dict(id="empty_resume", resume="", jd=DS_JD, ok=[U], expect_insufficient=True),
]

"""Skill lexicon + role families.

The lexicon is a HAND-BUILT, label-free knowledge resource (not learned from the
target labels), so using it in feature extraction does not leak labels.
Format per line: canonical skill|alias1|alias2 ... (matched case-insensitively
with token boundaries).
"""

_RAW = """
python|python3
r programming|r language|rstudio|ggplot2
java|core java|j2ee
javascript|js|ecmascript
typescript
c++|cpp
c#|csharp|c sharp
golang|go lang|go programming
kotlin
swift|swiftui
php|laravel
sql|t-sql|pl/sql|structured query language
mysql
postgresql|postgres
mongodb|mongo
redis
nosql
pandas
numpy
scikit-learn|sklearn|scikit learn
tensorflow
pytorch
keras
machine learning|ml
deep learning|neural networks
nlp|natural language processing
computer vision|opencv
statistics|statistical analysis|hypothesis testing
data visualization|data visualisation|dashboards|dashboarding
feature engineering
model deployment|mlops|model serving
llm|large language models|llms|generative ai
rag|retrieval augmented generation
power bi|powerbi
tableau
excel|ms excel|advanced excel|microsoft excel
data cleaning|data wrangling|data preprocessing
etl|data pipelines|data pipeline
spark|pyspark|apache spark
hadoop
airflow|apache airflow
kafka|apache kafka
data warehousing|data warehouse|bigquery|snowflake|redshift
a/b testing|ab testing|experimentation
time series|forecasting
react|reactjs|react.js
react native
angular|angularjs
vue|vuejs|vue.js
html|html5
css|css3|sass|scss
tailwind|tailwindcss
redux
next.js|nextjs
node.js|nodejs
express|express.js|expressjs
django
flask
fastapi
spring boot|springboot
rest api|rest apis|restful|restful apis
graphql
microservices|micro-services
grpc
system design
oop|object oriented programming|object-oriented programming
data structures|algorithms|dsa
git|version control
github
docker|containers|containerization
kubernetes|k8s
aws|amazon web services|ec2
azure|microsoft azure
gcp|google cloud|google cloud platform
terraform|infrastructure as code
ansible
jenkins
ci/cd|cicd|continuous integration|continuous delivery
github actions
linux|unix|bash|shell scripting
nginx
prometheus
grafana
monitoring|observability
networking|tcp/ip|dns
android|android sdk
ios|ios development
flutter|dart
firebase
jetpack compose
xcode
selenium
cypress
unit testing|junit|pytest|unittest
test automation|automation testing|automated testing
manual testing|functional testing
api testing|postman
jira
test cases|test planning|test plans
performance testing|jmeter
penetration testing|pentesting|ethical hacking
network security
firewall|firewalls
siem|splunk
log analysis
vulnerability assessment|vulnerability management|nessus
owasp|web application security|appsec
incident response
cryptography|encryption
kali linux|metasploit|burp suite
iso 27001
risk assessment|compliance
requirements gathering|requirement analysis|business requirements
stakeholder management|stakeholder communication
process modeling|process modelling|bpmn|uml
user stories
agile|scrum
sdlc
documentation|technical writing
seo|search engine optimization
sem|google ads|ppc|paid media
social media marketing|social media|smm
content marketing|content strategy
copywriting
email marketing|mailchimp|hubspot
google analytics|ga4
brand management
market research
canva|adobe photoshop|photoshop
recruitment|talent acquisition|sourcing candidates
onboarding
payroll|payroll processing
employee engagement|employee relations
hr policies|hr policy
hris|hrms
performance management
interviewing|screening candidates
labor laws|labour laws
tally|tally erp
accounting|bookkeeping|accounts payable|accounts receivable
gst|taxation|tax filing|income tax
financial reporting|financial statements
financial modeling|financial modelling|valuation
auditing|internal audit
budgeting
sap|sap fico|erp
reconciliation|bank reconciliation
communication skills|communication
leadership|team leadership
problem solving|problem-solving
"""

SKILLS = {}
for _line in _RAW.strip().splitlines():
    _parts = [p.strip() for p in _line.split("|") if p.strip()]
    SKILLS[_parts[0]] = _parts

# Role families: core = typical mandatory pool, secondary = mandatory/optional pool,
# extra = nice-to-have pool.
ROLES = {
 "Data Scientist": dict(
   core=["python","machine learning","statistics","pandas","sql","scikit-learn","numpy"],
   secondary=["deep learning","feature engineering","data visualization","nlp","a/b testing","time series","tensorflow","pytorch"],
   extra=["spark","aws","docker","tableau","git","model deployment","power bi"]),
 "ML Engineer": dict(
   core=["python","machine learning","deep learning","pytorch","model deployment","docker","git"],
   secondary=["tensorflow","kubernetes","aws","fastapi","nlp","computer vision","llm","airflow","ci/cd"],
   extra=["spark","kafka","rag","gcp","azure","scikit-learn"]),
 "Data Analyst": dict(
   core=["sql","excel","data visualization","power bi","statistics","data cleaning"],
   secondary=["python","tableau","pandas","google analytics","etl","a/b testing"],
   extra=["r programming","communication skills","data warehousing","documentation"]),
 "Backend Developer": dict(
   core=["python","rest api","sql","git","oop","postgresql"],
   secondary=["django","flask","fastapi","docker","redis","microservices","java","spring boot","node.js","express","mongodb"],
   extra=["aws","kubernetes","kafka","graphql","ci/cd","system design","grpc"]),
 "Frontend Developer": dict(
   core=["javascript","html","css","react","git","rest api"],
   secondary=["typescript","redux","next.js","tailwind","vue","angular","cypress"],
   extra=["graphql","docker","github","unit testing","ci/cd"]),
 "Full-Stack Developer": dict(
   core=["javascript","react","node.js","sql","rest api","git","html","css"],
   secondary=["typescript","express","mongodb","postgresql","docker","next.js","redux","aws"],
   extra=["graphql","ci/cd","redis","microservices","kubernetes"]),
 "DevOps Engineer": dict(
   core=["linux","docker","kubernetes","ci/cd","aws","terraform","git"],
   secondary=["jenkins","ansible","github actions","prometheus","grafana","azure","gcp","monitoring","nginx"],
   extra=["python","networking","microservices","kafka"]),
 "Mobile Developer": dict(
   core=["android","kotlin","java","rest api","git","firebase"],
   secondary=["jetpack compose","flutter","react native","ios","swift","xcode"],
   extra=["unit testing","ci/cd","graphql","sql"]),
 "QA Engineer": dict(
   core=["manual testing","test cases","selenium","jira","api testing","sdlc"],
   secondary=["test automation","python","java","unit testing","cypress","performance testing","agile","sql"],
   extra=["ci/cd","git","docker","documentation"]),
 "Cybersecurity Analyst": dict(
   core=["network security","siem","vulnerability assessment","incident response","linux","networking","owasp"],
   secondary=["penetration testing","log analysis","cryptography","kali linux","firewall","iso 27001","python"],
   extra=["aws","risk assessment","documentation","azure"]),
 "Business Analyst": dict(
   core=["requirements gathering","stakeholder management","sql","excel","user stories","documentation","agile"],
   secondary=["process modeling","jira","power bi","tableau","sdlc","communication skills"],
   extra=["python","data visualization","problem solving","market research"]),
 "Digital Marketing Specialist": dict(
   core=["seo","google analytics","social media marketing","content marketing","email marketing","sem"],
   secondary=["canva","copywriting","brand management","market research"],
   extra=["excel","a/b testing","communication skills"]),
 "HR Executive": dict(
   core=["recruitment","onboarding","employee engagement","payroll","hr policies","interviewing"],
   secondary=["hris","performance management","labor laws","excel"],
   extra=["communication skills","documentation","leadership","problem solving"]),
 "Accountant / Finance Analyst": dict(
   core=["accounting","tally","gst","financial reporting","excel","reconciliation"],
   secondary=["auditing","sap","budgeting","financial modeling"],
   extra=["sql","power bi","communication skills","documentation"]),
}

for _name, _r in ROLES.items():
    for _k in ("core", "secondary", "extra"):
        for _s in _r[_k]:
            assert _s in SKILLS, (_name, _s)

# Held-out role families used ONLY for the "unseen job category" generalization test.
UNSEEN_ROLES = ["Cybersecurity Analyst", "Mobile Developer", "Accountant / Finance Analyst"]
SEEN_ROLES = [r for r in ROLES if r not in UNSEEN_ROLES]

# Skills that are NOT in the lexicon: simulate "unseen skills".
NOVEL_SKILLS = ["Dagster", "Apache Pulsar", "Temporal.io", "Polars", "DuckDB", "Rust", "Svelte",
                "Astro", "Bazel", "Pulumi", "ArgoCD", "Trino", "dbt", "Great Expectations",
                "LangGraph", "Qdrant", "Weaviate", "Zig", "Elixir", "OpenTelemetry",
                "Playwright", "Flink", "Looker Studio", "Zoho Books", "Workday", "Semrush"]

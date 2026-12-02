import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import pytest
from matcher.inference import predict
from gold_cases import GOLD

KEYS = {"score", "suitability", "confidence", "matched_skills", "missing_mandatory_requirements", "experience_assessment",
        "qualification_assessment", "explanation", "score_meaning", "assessment_status"}

def test_schema_and_json():
    o = predict(GOLD[0]["resume"], GOLD[0]["jd"]); json.dumps(o)
    assert KEYS <= set(o) and 0 <= o["score"] <= 100 and o["suitability"] in ("Suitable", "Partially Suitable", "Unsuitable")

def test_deterministic_and_case_invariant():
    a, b = predict(GOLD[0]["resume"], GOLD[0]["jd"]), predict(GOLD[0]["resume"].lower(), GOLD[0]["jd"])
    assert a["score"] == predict(GOLD[0]["resume"], GOLD[0]["jd"])["score"] and abs(a["score"] - b["score"]) < 1.0

@pytest.mark.parametrize("bad", [None, "", "   ", "\x00", "x" * 300000, "数据 Python"])
def test_garbage_does_not_crash(bad):
    json.dumps(predict(bad, "Data Scientist. Requirements: Python, SQL. 2+ years."))
    json.dumps(predict("Python SQL developer 3 years", bad))

def test_empty_resume_flagged_insufficient():
    assert predict("", GOLD[0]["jd"])["assessment_status"] == "insufficient_information"

def test_missing_info_not_confirmed_mismatch():
    o = predict(GOLD[7]["resume"], GOLD[7]["jd"])
    assert o["experience_assessment"]["status"] == "not_stated"
    assert all(m["status"] != "confirmed_mismatch" for m in o["missing_mandatory_requirements"])

def test_negation_is_confirmed_mismatch():
    o = predict(GOLD[4]["resume"], GOLD[4]["jd"])
    assert {"kubernetes", "terraform"} <= {m["requirement"] for m in o["missing_mandatory_requirements"] if m["status"] == "confirmed_mismatch"}

def test_gold_cases_accuracy():
    hits = [predict(g["resume"], g["jd"])["suitability"] in g["ok"] for g in GOLD]
    assert sum(hits) / len(hits) >= 0.7, [g["id"] for g, h in zip(GOLD, hits) if not h]

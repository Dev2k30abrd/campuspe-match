"""Generate the synthetic datasets. Deterministic (seeded). Usage: python scripts/01_make_dataset.py"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from matcher.synth import build_dataset
from matcher.taxonomy import SEEN_ROLES, UNSEEN_ROLES

seen = build_dataset(SEEN_ROLES, 40, 10, seed=42, jd_offset=0)
unseen = build_dataset(UNSEEN_ROLES, 35, 8, seed=777, jd_offset=100000)
rng = np.random.RandomState(0)
jd_ids = seen.jd_id.unique(); rng.shuffle(jd_ids)
test_ids = set(jd_ids[: int(0.25 * len(jd_ids))])
seen["split"] = np.where(seen.jd_id.isin(test_ids), "test", "dev")
unseen["split"] = "unseen_category"
df = __import__("pandas").concat([seen, unseen], ignore_index=True)
df.to_csv(ROOT / "data" / "pairs.csv", index=False)
print(df.groupby("split").size()); print(df.groupby(["split", "label"]).size().unstack())
print(df.groupby("job_category").label.value_counts(normalize=True).unstack().round(2))

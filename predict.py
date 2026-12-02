"""Root-level entry point:  from predict import predict
CLI:  python predict.py resume.txt jd.txt"""
import pathlib, sys, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
from matcher.inference import predict  # noqa: E402,F401

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python predict.py <resume.txt> <job_description.txt>")
    print(json.dumps(predict(open(sys.argv[1]).read(), open(sys.argv[2]).read()), indent=2))

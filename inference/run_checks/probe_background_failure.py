"""Isolated regression: present-positive DE but negative H^2 in the past."""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--camb", type=Path, required=True)
ap.add_argument("--packages", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
sys.path.insert(0, str(args.camb.resolve()))
from common import make_info, summarize_evaluation
from cobaya.model import get_model

point = {"H0": 95., "ombh2": .0222, "omch2": .02, "Mb": -19.37,
         "zdagger": 1.1, "n": .05}
try:
    with get_model(make_info("mgcg_pps_zd", args.camb, args.packages)) as model:
        evaluation = summarize_evaluation(model, point)
    result = {"status": "returned_nonfinite" if not evaluation["finite_posterior"] else "UNEXPECTED_ACCEPTANCE",
              "evaluation": evaluation}
except Exception as exc:
    result = {"status": "raised_exception", "exception_type": type(exc).__name__, "message": str(exc)}
args.output.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))

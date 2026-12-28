#!/usr/bin/env python3
"""Run MGCG background checks and local posterior refinements."""
import argparse, datetime, importlib.metadata, json, os, platform, subprocess, sys, traceback, zipfile
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camb", type=Path, required=True, help="Existing patched CAMB source directory")
    ap.add_argument("--packages", type=Path, required=True, help="Existing Cobaya packages directory")
    ap.add_argument("--chains", type=Path, required=True, help="Directory with lcdm_pps.1.txt and mgcg_pps_zd.1.txt")
    ap.add_argument("--out", type=Path, help="New output directory; existing paths are never overwritten")
    ap.add_argument("--checks-only", action="store_true", help="Skip the four local optimizer refinements")
    ap.add_argument("--max-evals", type=int, default=2000, help="BOBYQA evaluation cap per local start (default 2000)")
    args = ap.parse_args()
    if args.max_evals < 20:
        ap.error("--max-evals must be at least 20")
    for key in ("camb", "packages", "chains"):
        value = getattr(args, key).expanduser().resolve()
        if not value.is_dir():
            ap.error(f"--{key} directory does not exist: {value}")
        setattr(args, key, value)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = (args.out or ROOT / "results" / stamp).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.camb))
    sys.path.insert(0, str(ROOT))
    result = {"started": datetime.datetime.now().isoformat(), "status": "running", "steps": {}}
    try:
        import numpy as np
        import camb
        from camb.dark_energy import MGCGBackground  # require the supplied patch
        from cobaya.model import get_model
        from cobaya.yaml import yaml_dump_file
        from common import MODELS, GUARD, make_info, summarize_evaluation
        from audit_samples import audit_and_seed

        result["environment"] = {"python": sys.version, "platform": platform.platform(),
            "camb_version": camb.__version__, "camb_imported_from": camb.__file__,
            "cobaya_version": importlib.metadata.version("cobaya"),
            "numpy_version": np.__version__, "packages_path": str(args.packages)}
        # Ground the conservative retained-sample bounds in the fixed setup.
        base_info = lambda name: make_info(name, args.camb, args.packages, guard=False, accuracy=1)
        for name in MODELS:
            extra = base_info(name)["theory"]["camb"]["extra_args"]
            assert extra["mnu"] == .06 and extra["nnu"] == 3.044 and extra["num_massive_neutrinos"] == 1
        reports, records = audit_and_seed(args.chains, base_info)
        (out / "retained_sample_audit.json").write_text(json.dumps(reports, indent=2))
        (out / "optimization_starts.json").write_text(json.dumps(records, indent=2))
        if not all(r["all_retained_certified_positive_DE"] for r in reports.values()):
            raise RuntimeError("Some retained samples need exact DE evaluation; inspect retained_sample_audit.json before proceeding.")
        if not reports["mgcg_pps_zd"]["all_retained_pass_sufficient_H2_bound"]:
            raise RuntimeError("Some retained samples fail the sufficient H² certificate. This is not proof they are unphysical; inspect before proceeding.")
        result["steps"]["retained_samples"] = "All retained rows certified on intended branch; no stored rows removed."

        comparisons = {}
        negative = {"H0": 40., "ombh2": .0222, "omch2": .20, "Mb": -19.37, "zdagger": 2.8, "n": .08}
        for name in MODELS:
            start = records[name]["seeds"][0]["params"]
            with get_model(base_info(name)) as original:
                original_point = summarize_evaluation(original, start)
                if name.startswith("mgcg"):
                    old_negative = summarize_evaluation(original, negative)
            guarded_info = make_info(name, args.camb, args.packages, guard=True, accuracy=1)
            # Reusable templates for future production runs: copied configuration,
            # support factor added, output goes to this new directory.
            production = make_info(name, args.camb, args.packages, guard=True, accuracy=1)
            from cobaya.yaml import yaml_load_file
            production["sampler"] = yaml_load_file(str(ROOT / "baseline" / (name + ".yaml")))["sampler"]
            production["output"] = str(out / "future_runs" / name)
            yaml_dump_file(str(out / (name + "_physical_branch.yaml")), production, comment="Configuration only: no MCMC is launched by run_checks.py.")
            with get_model(guarded_info) as guarded:
                new_point = summarize_evaluation(guarded, start)
                if name.startswith("mgcg"):
                    new_negative = summarize_evaluation(guarded, negative)
            delta = new_point["data_chi2"] - original_point["data_chi2"]
            stored = records[name]["recorded_point"]["chi2"]
            comparisons[name] = {"original": original_point, "guarded": new_point,
                                  "guard_effect_data_chi2": delta, "original_minus_stored_chi2": original_point["data_chi2"] - stored}
            if not new_point["finite_posterior"] or abs(delta) > 1e-8 or new_point["support_logfactor"] != 0:
                raise RuntimeError(f"Support-factor regression failed at valid {name} point")
            if abs(original_point["data_chi2"] - stored) > .002:
                raise RuntimeError(f"Likelihood differs from stored {name} result; inspect data/version/path settings")
        comparisons["negative_present_DE_regression"] = {"unguarded": old_negative, "guarded": new_negative}
        (out / "support_factor_checks.json").write_text(json.dumps(comparisons, indent=2))
        if not old_negative["finite_posterior"] or new_negative["finite_posterior"]:
            raise RuntimeError("Negative-present-DE regression failed")
        result["steps"]["positive_DE_support"] = "Valid-point likelihoods unchanged; negative-present-DE regression rejected."

        cmd = [sys.executable, str(ROOT / "probe_background_failure.py"), "--camb", str(args.camb),
               "--packages", str(args.packages), "--output", str(out / "invalid_H2_probe.json")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            (out / "invalid_H2_probe.log").write_text(proc.stdout + "\n" + proc.stderr)
        except subprocess.TimeoutExpired as exc:
            (out / "invalid_H2_probe.log").write_text(str(exc))
            raise RuntimeError("Invalid-H² regression timed out; inspect manually") from exc
        if proc.returncode != 0 or not (out / "invalid_H2_probe.json").exists():
            raise RuntimeError("Invalid-H² subprocess failed without a usable result; inspect its log")
        failure = json.loads((out / "invalid_H2_probe.json").read_text())
        if failure["status"] != "returned_nonfinite":
            raise RuntimeError("Invalid-H² test did not return a normal rejected posterior; inspect its result")
        result["steps"]["H2_rejection"] = "Native CAMB/Cobaya returns a rejected posterior at the tested disconnected history."

        cmd = [sys.executable, str(ROOT / "test_mgcg_consistent.py"), "--chains", str(ROOT / "baseline"),
               "--cmb-code", str(ROOT / "baseline/likelihood_cmb3_zw.py"), "--json", str(out / "sanity_test.json")]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(args.camb) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, env=env)
        (out / "sanity_test.log").write_text(proc.stdout + "\n" + proc.stderr)
        if proc.returncode:
            raise RuntimeError("Consistent sanity test failed; inspect sanity_test.log")
        result["steps"]["consistent_sanity_test"] = "passed"

        if args.checks_only:
            result["steps"]["refinements"] = "skipped by --checks-only"
        else:
            from refine_optima import run_refinements
            refined = run_refinements(
                lambda name: make_info(name, args.camb, args.packages, guard=True, accuracy=3),
                records, out / "refinements", max_evals=args.max_evals)
            (out / "refinement_summary.json").write_text(json.dumps(refined, indent=2))
            runs = [r for m in refined["models"].values() for r in m["runs"]]
            result["steps"]["refinements"] = {
                "runs": len(runs),
                "converged_local_runs": sum(bool(r.get("termination", {}).get("converged")) for r in runs),
                "termination_statuses": [r.get("termination", {}).get("status", "missing") for r in runs],
                "note": "Task completion is not optimizer convergence; inspect the status of each start.",
            }
        result["status"] = "completed"
    except Exception as exc:
        result["status"] = "needs_attention"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        (out / "exception.log").write_text(traceback.format_exc())
        print(f"CHECK NEEDS ATTENTION: {exc}", file=sys.stderr)
    finally:
        result["finished"] = datetime.datetime.now().isoformat()
        (out / "SUMMARY.json").write_text(json.dumps(result, indent=2))
        archive = out.with_name(out.name + "_results.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob("*")):
                if file.is_file():
                    z.write(file, Path(out.name) / file.relative_to(out))
        print("Status:", result["status"])
        print("Results archive:", archive)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

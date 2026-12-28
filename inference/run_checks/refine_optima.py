"""Two-start local posterior refinements for the MGCG verification package.

The package runner supplies ``make_info`` and input ``records``. This module
does not edit source chains, run MCMC, estimate evidence, search the high-H0
region, or certify global optimality. A budget-limited BOBYQA result is retained
as a candidate and explicitly distinguished from a converged local refinement.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback


def _json_safe(value):
    """Produce strict JSON, representing nonfinite values by descriptive text."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False) + "\n")


@contextmanager
def _capture_output(path):
    """Capture Python, logging and native Fortran output without replacing sys.stdout."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        with open(path, "w", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
            sys.stdout.flush()
            sys.stderr.flush()
    finally:
        # Flush even when initialization/minimization raises.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)


def _evaluate(model, params, label):
    """Re-evaluate an actual physical point and expose every objective component."""
    import numpy as np

    names = list(model.parameterization.sampled_params())
    point = {name: float(params[name]) for name in names}
    post = model.logposterior(point, cached=False, make_finite=False)
    finite = bool(np.isfinite(post.logpost) and np.all(np.isfinite(post.loglikes)))
    likelihoods = dict(zip(model.likelihood, map(float, post.loglikes)))
    support = likelihoods.get("positive_de_prior.PositiveDE")
    components = {k: -2 * v for k, v in likelihoods.items() if k != "positive_de_prior.PositiveDE"}
    result = {
        "label": label,
        "params": point,
        "finite_posterior": finite,
        "minuslogpost": float(-post.logpost),
        "chi2_data": float(sum(components.values())) if len(post.loglikes) else None,
        "chi2_components": components,
        "support_logfactor": support,
        "minuslogpriors": {k: float(-v) for k, v in zip(model.prior, post.logpriors)},
        "derived": dict(zip(model.parameterization.derived_params(), map(float, post.derived))),
        "physically_accepted": False,
    }
    if finite:
        # The root runner includes a zero/-infinity PositiveDE likelihood. This
        # independent endpoint check also prevents a stale/absent guard from
        # making an unphysical candidate eligible for selection.
        data = model.provider.get_CAMBdata()
        omega_de = float(data.get_Omega("de"))
        result["Omega_DE0"] = omega_de
        result["physically_accepted"] = bool(np.isfinite(omega_de) and omega_de > 0)
    return result


def _termination(raw, exception=None):
    result = {"converged": False, "exception": exception}
    if raw is None:
        result["status"] = "no_optimizer_result"
        return result
    for key in ("flag", "msg", "nf", "nx", "nruns", "f", "x", "gradient", "hessian"):
        if hasattr(raw, key):
            result[key] = _json_safe(getattr(raw, key))
    result["converged"] = bool(raw.flag == raw.EXIT_SUCCESS and exception is None)
    if raw.flag == raw.EXIT_MAXFUN_WARNING:
        result["status"] = "evaluation_budget_reached_not_converged"
    elif result["converged"]:
        result["status"] = "local_refinement_converged"
    else:
        result["status"] = "optimizer_stopped_without_certified_convergence"
    return result


def run_refinements(make_info, records, destination, max_evals=2000):
    """Run two local posterior refinements per model and return a JSON-safe summary.

    Parameters
    ----------
    make_info : callable
        ``make_info(model_name)`` returns fresh Cobaya model info, including the
        intended PositiveDE zero/-infinity support guard and accuracy settings.
    records : dict
        Each of ``lcdm_pps`` and ``mgcg_pps_zd`` has ``covmat_path`` and exactly
        two ``seeds`` containing ``label`` and numeric sampled ``params``.
        The intended starts are the recorded optimum and best retained-chain
        posterior point. Extra record fields are ignored.
    destination : path
        Existing or new parent directory. Every call creates a fresh unique
        batch directory, preserving all earlier outputs and input chains.
    max_evals : int
        Objective-evaluation cap for each BOBYQA run, not a convergence promise.
        The local posterior objective includes BBN and the physical support guard.
    """
    import numpy as np
    from cobaya.model import get_model
    from cobaya.output import get_output
    from cobaya.sampler import get_sampler

    if isinstance(max_evals, bool) or int(max_evals) != max_evals or max_evals < 1:
        raise ValueError("max_evals must be a positive integer")
    max_evals = int(max_evals)
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="posterior_refinements_", dir=destination))
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(batch),
        "objective": "negative log posterior, including BBN and physical support guard",
        "scope": "Two local starts per model; no global-optimality or model-evidence claim",
        "max_evals_per_start": max_evals,
        "settings": {"rhoend": 1e-4, "seek_global_minimum": False, "ignore_prior": False},
        "models": {},
    }
    for model_index, name in enumerate(("lcdm_pps", "mgcg_pps_zd")):
        record = records[name]
        seeds = record["seeds"]
        if len(seeds) != 2:
            raise ValueError(f"{name}: exactly two seeds are required")
        covariance = Path(record["covmat_path"]).expanduser().resolve()
        if not covariance.is_file():
            raise FileNotFoundError(covariance)
        model_result = {"covmat_path": str(covariance), "runs": [], "best_finite_candidate": None}
        result["models"][name] = model_result
        eligible = []
        for seed_index, seed in enumerate(seeds):
            label = str(seed["label"])
            safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_") or "seed"
            folder = batch / f"{name}_{seed_index + 1}_{safe_label}"
            folder.mkdir(exist_ok=False)
            prefix = folder / "local_posterior"
            run = {"seed_label": label, "directory": str(folder), "log": str(folder / "runtime.log"), "candidates": []}
            model_result["runs"].append(run)
            print(f"Local posterior check: {name}, start {seed_index + 1}/2; log {run['log']}", flush=True)
            start_time = time.monotonic()
            with _capture_output(run["log"]):
                model = None
                sampler = None
                failure = None
                try:
                    info = deepcopy(make_info(name))
                    info.pop("sampler", None)
                    info.pop("output", None)
                    for param, value in seed["params"].items():
                        entry = info["params"].get(param)
                        if isinstance(entry, dict) and "prior" in entry:
                            entry["ref"] = float(value)
                    model = get_model(info)
                    actual_names = list(model.parameterization.sampled_params())
                    missing = set(actual_names) - set(seed["params"])
                    if missing:
                        raise ValueError(f"Seed missing sampled coordinates: {sorted(missing)}")
                    run["seed_evaluation"] = _evaluate(model, seed["params"], "starting_point")
                    run["candidates"].append(run["seed_evaluation"])
                    if not run["seed_evaluation"]["physically_accepted"]:
                        raise ValueError("Starting point is not finite and positive-present-DE")
                    sampler_info = {"minimize": {
                        "method": "bobyqa", "ignore_prior": False,
                        "best_of": 1, "seed": 1729 + 2 * model_index + seed_index,
                        "max_evals": max_evals, "covmat": str(covariance),
                        "override_bobyqa": {"rhoend": 1e-4, "seek_global_minimum": False, "do_logging": True},
                    }}
                    run["sampler_settings"] = sampler_info
                    _write_json(folder / "requested_settings.json", {"sampler": sampler_info, "seed": seed, "model": name})
                    # New prefix and force=False protect source chains/earlier runs.
                    with get_output(prefix=str(prefix), infix="minimize", resume=False, force=False) as output:
                        sampler = get_sampler(sampler_info, model, output, packages_path=info.get("packages_path"))
                        try:
                            sampler.run()
                        except Exception as exc:
                            failure = f"{type(exc).__name__}: {exc}"
                            traceback.print_exc()
                        products = sampler.products()
                        raw = products.get("result_object")
                        run["termination"] = _termination(raw, failure)
                        (folder / "optimizer_result.txt").write_text(str(raw) + "\n")
                        minimum = products.get("minimum")
                        if minimum is not None:
                            row = minimum.data.iloc[0].to_dict()
                            run["cobaya_minimum_row"] = _json_safe(row)
                            point = {k: float(row[k]) for k in actual_names}
                            run["candidates"].append(_evaluate(model, point, "cobaya_minimum"))
                        elif raw is not None and getattr(raw, "x", None) is not None:
                            # Budget termination often raises before OnePoint exists.
                            # Cobaya products expose the affine map used by BOBYQA.
                            mapped = np.asarray(products["M"]) @ np.asarray(raw.x) + np.asarray(products["X0"])
                            bounds = model.prior.bounds(confidence_for_unbounded=sampler.confidence_for_unbounded)
                            mapped = np.clip(mapped, bounds[:, 0], bounds[:, 1])
                            point = dict(zip(actual_names, map(float, mapped)))
                            run["candidates"].append(_evaluate(model, point, "optimizer_best_encountered_not_converged"))
                except Exception as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    run.setdefault("termination", _termination(getattr(sampler, "result", None), failure))
                    run["exception"] = failure
                finally:
                    if model is not None:
                        model.close()
                    for handler in logging.root.handlers:
                        handler.flush()
            run["elapsed_seconds"] = time.monotonic() - start_time
            candidates = [c for c in run["candidates"] if c["finite_posterior"] and c["physically_accepted"]]
            if candidates:
                best = min(candidates, key=lambda c: c["minuslogpost"])
                run["best_finite_candidate"] = best
                run["delta_minuslogpost_vs_start"] = best["minuslogpost"] - run["seed_evaluation"]["minuslogpost"]
                run["delta_chi2_data_vs_start"] = best["chi2_data"] - run["seed_evaluation"]["chi2_data"]
                eligible.append({"seed_label": label, "directory": str(folder), "termination": run.get("termination"), "point": best})
            _write_json(folder / "result.json", run)
            if eligible:
                model_result["best_finite_candidate"] = min(eligible, key=lambda c: c["point"]["minuslogpost"])
            _write_json(batch / "refinements_summary.json", result)
    return _json_safe(result)

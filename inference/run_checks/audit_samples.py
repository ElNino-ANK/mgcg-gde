"""Audit retained rows and choose explicit optimization starts; no reweighting."""
from pathlib import Path
import numpy as np
from common import ROOT, MODELS, load_table, point_from_record


def weighted_quantiles(x, w):
    order = np.argsort(x)
    x, w = x[order], w[order]
    cdf = (np.cumsum(w) - w / 2) / w.sum()
    return np.interp([0.15865525, 0.5, 0.84134475], cdf, x).tolist()


def audit_and_seed(chains, info_for):
    reports, records = {}, {}
    for name in MODELS:
        columns, full = load_table(Path(chains) / (name + ".1.txt"))
        cut = int(0.3 * len(full))
        rows = full[cut:]
        c = {key: rows[:, j] for j, key in enumerate(columns)}
        required = ("H0", "ombh2", "omch2", "omegam", "weight", "minuslogpost")
        if not all(np.all(np.isfinite(c[key])) for key in required) or np.any(c["weight"] <= 0):
            raise ValueError(f"Invalid retained values or weights in {name}")
        h2 = (c["H0"] / 100) ** 2
        # The supplied fixed-neutrino setup is nnu=3.044, mnu=.06 eV,
        # TCMB=2.7255 K. 4.2e-5 overestimates present photon+relativistic
        # neutrino density. This is a conservative positive-DE certificate,
        # not an approximate support cut implemented in the sampler.
        de_lower = 1 - c["omegam"] - 4.2e-5 / h2
        report = {
            "total_rows": len(full), "discarded_rows": cut, "retained_rows": len(rows),
            "retained_weight": float(c["weight"].sum()),
            "Omega_DE0_lower_bound_min": float(de_lower.min()),
            "all_retained_certified_positive_DE": bool(np.all(de_lower > 0)),
            "rows_requiring_exact_DE_check": int(np.sum(de_lower <= 0)),
            "quantiles_158655_50_841345": {key: weighted_quantiles(c[key], c["weight"])
                for key in ["H0", "omegam"] + (["zdagger", "n"] if name.startswith("mgcg") else [])},
        }
        if name.startswith("mgcg"):
            omega_bc = (c["ombh2"] + c["omch2"]) / h2
            zeta = c["n"]
            at = zeta / (3 * np.log1p(c["zdagger"]))
            power = np.ones_like(zeta)
            positive = zeta > 0
            power[positive] = np.exp(zeta[positive] * (np.log(at[positive]) - 1))
            bound = (1 - omega_bc) / (omega_bc * (1 + c["zdagger"]) ** 3) * power
            report["sufficient_H2_bound_max"] = float(bound.max())
            report["all_retained_pass_sufficient_H2_bound"] = bool(np.all(bound < 1))
            report["note"] = "This sufficient bound is diagnostic only; it is NOT added as a hard prior."
        j = int(np.argmin(c["minuslogpost"]))
        best_record = dict(zip(columns, rows[j]))
        keys, saved = load_table(ROOT / "baseline" / (name + "_min.minimum.txt"))
        original_record = dict(zip(keys, saved[0]))
        info = info_for(name)
        records[name] = {
            "seeds": [
                {"label": "recorded_optimum", "params": point_from_record(original_record, info)},
                {"label": "best_chain_posterior", "params": point_from_record(best_record, info)},
            ],
            "covmat_path": str(ROOT / "baseline" / (name + ".covmat")),
            "recorded_point": {k: float(v) for k, v in original_record.items()},
            "best_chain_row_zero_based": cut + j,
            "best_chain_minuslogpost": float(best_record["minuslogpost"]),
        }
        reports[name] = report
    return reports, records

"""Configuration helpers: remap paths without changing the data or CMB convention."""
from pathlib import Path
import numpy as np
from cobaya.yaml import yaml_load_file

ROOT = Path(__file__).resolve().parent
MODELS = ("lcdm_pps", "mgcg_pps_zd")
GUARD = "positive_de_prior.PositiveDE"


def make_info(name, camb_path, packages_path, guard=True, accuracy=1):
    if name not in MODELS:
        raise ValueError(name)
    info = yaml_load_file(str(ROOT / "baseline" / (name + ".yaml")))
    info.pop("sampler", None)
    info.pop("output", None)
    info["packages_path"] = str(Path(packages_path).resolve())
    info["theory"]["camb"]["path"] = str(Path(camb_path).resolve())
    info["theory"]["camb"]["stop_at_error"] = False
    info["theory"]["camb"]["extra_args"]["AccuracyBoost"] = float(accuracy)
    info["likelihood"]["likelihood_cmb3_zw.CMB3ZW"]["python_path"] = str(ROOT / "baseline")
    if guard:
        info["likelihood"][GUARD] = {"python_path": str(ROOT), "stop_at_error": True}
    return info


def load_table(path):
    path = Path(path)
    with path.open() as stream:
        names = stream.readline().lstrip("#").split()
    values = np.atleast_2d(np.loadtxt(path))
    if values.shape[1] != len(names):
        raise ValueError(f"Column mismatch in {path}")
    return names, values


def sampled_names(info):
    return [name for name, spec in info["params"].items()
            if isinstance(spec, dict) and "prior" in spec]


def point_from_record(record, info):
    return {name: float(record[name]) for name in sampled_names(info)}


def summarize_evaluation(model, params):
    post = model.logposterior(params)
    finite = bool(np.isfinite(post.logpost))
    likes = dict(zip(model.likelihood, map(float, post.loglikes)))
    # The support factor is deliberately excluded from the DATA statistic.
    components = {name: -2 * value for name, value in likes.items() if name != GUARD}
    result = {
        "params": params, "finite_posterior": finite,
        "minuslogpost": float(-post.logpost) if finite else None,
        "data_chi2": float(sum(components.values())) if finite else None,
        "chi2_components": {k: v if np.isfinite(v) else None for k, v in components.items()},
        "support_logfactor": (likes.get(GUARD) if np.isfinite(likes.get(GUARD, 0)) else None),
    }
    if finite:
        result["Omega_DE0"] = float(model.provider.get_CAMBdata().get_Omega("de"))
        result["minuslogprior"] = list(map(float, -np.asarray(post.logpriors)))
    return result

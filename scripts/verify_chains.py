#!/usr/bin/env python3
"""Independent post-processing of the supplied Cobaya chains (MGCG-gDE and LCDM, PLK18+DESI DR2+PPS).
Usage: python3 -I verify_chains.py <chain_dir>"""
import sys
import numpy as np

d = sys.argv[1]

def load(name):
    with open(f"{d}/{name}.1.txt") as fh:
        cols = fh.readline().lstrip("#").split()
    arr = np.loadtxt(f"{d}/{name}.1.txt")
    return {c: arr[:, i] for i, c in enumerate(cols)}, arr.shape[0]

def wq(x, w, qs):
    o = np.argsort(x); x, w = x[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cw, x)

def summ(x, w, fmt="{:.4f}"):
    lo, med, hi = wq(x, w, [0.15865525, 0.5, 0.84134475])
    return f"{fmt.format(med)} +{fmt.format(hi-med)} -{fmt.format(med-lo)}"

for name, keys in [("lcdm_pps", ["H0", "ombh2", "omch2", "omegam", "Ob", "Mb"]),
                   ("mgcg_pps_zd", ["H0", "ombh2", "omch2", "omegam", "Ob", "Mb", "zdagger", "n", "alpha", "Atilde", "Psi", "w0"])]:
    c, nrows = load(name)
    c["Ob"] = c["ombh2"] / (c["H0"] / 100) ** 2
    print(f"\n=== {name}: {nrows} rows, total weight {c['weight'].sum():.0f}")
    for burn_mode in ("rows30", "weight30"):
        if burn_mode == "rows30":
            keep = np.arange(nrows) >= int(0.3 * nrows)
        else:
            cw = np.cumsum(c["weight"]) / c["weight"].sum()
            keep = cw > 0.3
        w = c["weight"][keep]
        out = []
        for k in keys:
            x = c[k][keep]
            if k == "alpha":
                x = np.where(np.isfinite(x), x, 1e9)
            fmt = {"H0": "{:.2f}", "Mb": "{:.3f}", "zdagger": "{:.2f}", "n": "{:.3f}", "alpha": "{:.1f}",
                   "Atilde": "{:.4f}", "Psi": "{:.3f}", "w0": "{:.4f}", "omegam": "{:.4f}", "Ob": "{:.5f}", "ombh2": "{:.5f}", "omch2": "{:.5f}"}[k]
            out.append(f"{k}: {summ(x, w, fmt)}")
        print(f"  [{burn_mode}] " + " | ".join(out))
    keep = np.arange(nrows) >= int(0.3 * nrows)
    w = c["weight"][keep]
    neff = w.sum() ** 2 / (w ** 2).sum()
    print(f"  kept rows {keep.sum()}, Kish n_eff(weights only) {neff:.0f}")
    chi = c["chi2"][keep]
    print(f"  min chi2_data in chain (post-burn): {chi.min():.3f}   [BAO {c['chi2__BAO'][keep][chi.argmin()]:.3f}, "
          f"SN {c['chi2__SN'][keep][chi.argmin()]:.3f}, CMB {c['chi2__likelihood_cmb3_zw.CMB3ZW'][keep][chi.argmin()]:.3f}]")
    om_r = 4.18e-5 / (c["H0"][keep] / 100) ** 2
    print(f"  Omega_m range [{c['omegam'][keep].min():.4f}, {c['omegam'][keep].max():.4f}];"
          f" min Omega_DE0 ~ {np.min(1 - c['omegam'][keep] - om_r):.4f}")
    print(f"  H0 range [{c['H0'][keep].min():.2f}, {c['H0'][keep].max():.2f}],  P(H0>71) = {w[c['H0'][keep] > 71].sum()/w.sum():.4f}")
    if name.startswith("mgcg"):
        zd, ze = c["zdagger"][keep], c["n"][keep]
        L = np.log1p(zd); At = ze / (3 * L)
        ODE = 1 - c["omegam"][keep] - om_r
        lhs = ODE / (c["omegam"][keep] * (1 + zd) ** 3) * np.where(ze > 0, (At / np.e) ** ze, 1.0)
        print(f"  H^2>0 sufficient-condition LHS max over samples: {lhs.max():.3f} (needs < 1)")
        print(f"  95% one-sided: zeta < {wq(ze, w, [0.95])[0]:.3f};  z_dag > {wq(zd, w, [0.05])[0]:.2f};"
              f"  P(z_dag < 2.33) = {w[zd < 2.33].sum()/w.sum():.3f};  P(zeta < 0.02) = {w[ze < 0.02].sum()/w.sum():.3f}")
        # boundary densities from weighted histograms (simple, no smoothing)
        for nm, x, lo, hi, nb in (("z_dag", zd, 1.0, 4.0, 30), ("zeta", ze, 0.0, 0.4, 40)):
            h, e = np.histogram(x, bins=nb, range=(lo, hi), weights=w, density=True)
            print(f"  {nm} hist: peak bin {0.5*(e[h.argmax()]+e[h.argmax()+1]):.3f}; "
                  f"first-bin/peak {h[0]/h.max():.2f}; last-bin/peak {h[-1]/h.max():.2f}")
        # profile chi2 vs zeta and z_dag (min over samples in bins; noisy upper bound on the profile)
        print("  profile min chi2_data by zeta bin:")
        for a, b in [(0, .005), (.005, .01), (.01, .02), (.02, .04), (.04, .06), (.06, .1), (.1, .15), (.15, .2), (.2, .3), (.3, .5), (.5, 1.01)]:
            m = (ze >= a) & (ze < b)
            print(f"     zeta in [{a:.3f},{b:.3f}): n={m.sum():6d}  min chi2 = {chi[m].min() if m.any() else float('nan'):.2f}")
        print("  profile min chi2_data by z_dag bin:")
        for a, b in [(1, 1.5), (1.5, 2), (2, 2.33), (2.33, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.01)]:
            m = (zd >= a) & (zd < b)
            print(f"     z_dag in [{a:.2f},{b:.2f}): n={m.sum():6d}  min chi2 = {chi[m].min() if m.any() else float('nan'):.2f}"
                  f"   max H0 there = {c['H0'][keep][m].max() if m.any() else float('nan'):.2f}")
        # correlation H0-zeta and H0-zdag
        def wcorr(a, b):
            ma, mb = np.average(a, weights=w), np.average(b, weights=w)
            return np.average((a - ma) * (b - mb), weights=w) / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w))
        print(f"  corr(H0, zeta) = {wcorr(c['H0'][keep], ze):+.2f};  corr(H0, z_dag) = {wcorr(c['H0'][keep], zd):+.2f}")

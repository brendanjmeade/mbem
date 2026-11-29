"""How the aftershocks sit in the stress change: sign counts, ROC areas, and
the same against distance alone, for the four-layer model and the
homogeneous half-space.

  python analysis.py <run_dir> [--homog ROOT/out/homog] [--tag aftershocks] [--splits]

Volume V: the evaluation grid (|x|, |y| <= 10 km, depth 0.25-24 km, 0.25 km).
- sign: the share of aftershocks where dCFS > 0, against the share of V
  (binomial, two-sided).
- point AUC: P(metric at an aftershock > metric at a random point of V), the
  Mann-Whitney statistic; 0.5 is no association, above it positive, below it
  negative. Its spread: a bootstrap over aftershocks, and every location
  jittered by its own catalogue errors (the metric then read from the grid).
- cell AUC: V cut into 1 km cells (each the mean of its 64 samples), a cell
  positive if it holds an aftershock: the ROC of Meade et al. (2017) and
  DeVries et al. (2018).
- distance: the same with minus the distance to the rupture as the metric,
  the predictor a stress metric has to beat; and the stress AUC WITHIN shells
  of distance, which asks what a metric says beyond distance.
Writes <run_dir>/analysis_<tag>.json and prints the table.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import metrics as mt, model as md

from paths import ROOT, mesh_path
RNG = np.random.default_rng(20261128)
SHELLS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)       # km from the rupture


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), exact (ranks)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    r = stats.rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def roc(score, label):
    o = np.argsort(-score)
    s, l = score[o], label[o].astype(float)
    tp, fp = np.cumsum(l), np.cumsum(1 - l)
    keep = np.r_[np.diff(s) != 0, True]
    tpr = np.r_[0, tp[keep] / l.sum()]; fpr = np.r_[0, fp[keep] / (1 - l).sum()]
    return fpr, tpr


def fault_tree(mesh=None, n=6):
    mesh = mesh or mesh_path()
    M, _, _ = md.load(mesh)
    pts = []
    for k in ("fault_up", "fault_lo"):
        v, t = M[k]
        p = v[t]
        w = RNG.dirichlet(np.ones(3), size=(len(p), n))
        pts.append(np.einsum("tnk,tkd->tnd", w, p).reshape(-1, 3))
        pts.append(v)
    return cKDTree(np.concatenate(pts))


def load(run, tag):
    A = np.load(Path(run) / f"stress_{tag}.npz", allow_pickle=True)
    G = np.load(Path(run) / "stress_grid.npz")
    return A, G


def measures(sig):
    sig = sig * 1e3                                   # GPa -> MPa
    tau, sn = mt.shear_normal(sig)
    return dict(dcfs=tau + mt.MU_EFF * sn, von_mises=mt.von_mises(sig), shear=tau, normal=sn)


def grid_fields(G):
    x, y, z = G["x"], G["y"], G["z"]
    m = measures(G["sigma"])
    shp = (len(x), len(y), len(z))
    return x, y, z, {k: v.reshape(shp) for k, v in m.items()}, G["points"]


def analyse(run, homog=None, tag="aftershocks", tmin=None, tmax=None, mmin=None, log=print):
    A, G = load(run, tag)
    x, y, z, F, gp = grid_fields(G)
    tree = fault_tree()
    dist_g = tree.query(gp)[0].reshape(F["dcfs"].shape)
    keep = np.ones(len(A["x"]), bool)
    if tmin is not None: keep &= A["t_h"] >= tmin
    if tmax is not None: keep &= A["t_h"] < tmax
    if mmin is not None: keep &= A["mag"] >= mmin
    pts = A["points"][keep]
    inV = (np.abs(pts[:, 0]) <= x.max()) & (np.abs(pts[:, 1]) <= y.max()) & (pts[:, 2] >= z.min()) & (pts[:, 2] <= z.max())
    pts = pts[inV]
    am = {k: v[keep][inV] for k, v in measures(A["sigma"]).items()}
    herr, derr = A["herr"][keep][inV], A["derr"][keep][inV]
    dist_a = tree.query(pts)[0]
    res = dict(run=str(run), n=int(len(pts)), catalog=str(A["source"]), tmin=tmin, tmax=tmax, mmin=mmin)
    vol = {k: v.ravel() for k, v in F.items()}
    vol["distance"] = -dist_g.ravel()
    am["distance"] = -dist_a
    interp = {k: RegularGridInterpolator((x, y, z[::-1]), F[k][:, :, ::-1], bounds_error=False, fill_value=np.nan)
              for k in F}
    for k in ("dcfs", "von_mises", "shear", "normal", "distance"):
        a_pt = auc(am[k], vol[k])
        boot = [auc(am[k][RNG.integers(0, len(pts), len(pts))], vol[k]) for _ in range(300)]
        if k == "distance":
            jit = []
            for _ in range(100):
                p = pts + np.c_[RNG.normal(0, 1, (len(pts), 2)) * herr[:, None] / np.sqrt(2), RNG.normal(0, 1, len(pts)) * derr]
                jit.append(auc(-tree.query(p)[0], vol[k]))
        else:
            jit = []
            for _ in range(100):
                p = pts + np.c_[RNG.normal(0, 1, (len(pts), 2)) * herr[:, None] / np.sqrt(2), RNG.normal(0, 1, len(pts)) * derr]
                jit.append(auc(interp[k](p), vol[k]))
        # within shells of distance: weighted mean of per-shell AUCs
        sh = []
        for lo, hi in zip(SHELLS[:-1], SHELLS[1:]):
            ia = (dist_a >= lo) & (dist_a < hi); iv = (-vol["distance"] >= lo) & (-vol["distance"] < hi)
            if ia.sum() >= 3 and k != "distance":
                sh.append((lo, hi, int(ia.sum()), auc(am[k][ia], vol[k][iv])))
        w = np.array([s[2] for s in sh]); v = np.array([s[3] for s in sh])
        wd_boot = []
        if k != "distance":
            for _ in range(300):
                idx = RNG.integers(0, len(pts), len(pts))
                acc, ww = 0.0, 0
                for lo, hi in zip(SHELLS[:-1], SHELLS[1:]):
                    ia = idx[(dist_a[idx] >= lo) & (dist_a[idx] < hi)]
                    iv = (-vol["distance"] >= lo) & (-vol["distance"] < hi)
                    if len(ia) >= 3:
                        acc += len(ia) * auc(am[k][ia], vol[k][iv]); ww += len(ia)
                wd_boot.append(acc / ww if ww else np.nan)
        res[k] = dict(auc_point=a_pt, within_boot=np.nanpercentile(wd_boot, [5, 50, 95]).tolist() if wd_boot else None, boot=np.nanpercentile(boot, [5, 50, 95]).tolist(),
                      jitter=np.nanpercentile(jit, [5, 50, 95]).tolist(),
                      shells=sh, auc_within_distance=float(np.sum(w * v) / w.sum()) if len(sh) else None,
                      median_at_aftershocks=float(np.median(am[k])), median_in_V=float(np.median(vol[k])))
    # sign of dCFS
    k_pos = int(np.sum(am["dcfs"] > 0)); f_v = float(np.mean(vol["dcfs"] > 0))
    res["dcfs_sign"] = dict(positive=k_pos, n=len(pts), share=k_pos / len(pts), share_of_V=f_v,
                            p_binomial=float(stats.binomtest(k_pos, len(pts), f_v).pvalue))
    near = -vol["distance"] <= 5.0
    f_near = float(np.mean(vol["dcfs"][near] > 0))
    res["dcfs_sign"]["share_of_V_within_5km"] = f_near
    res["dcfs_sign"]["p_binomial_within_5km"] = float(stats.binomtest(k_pos, len(pts), f_near).pvalue)
    # cell ROC, 1 km cells
    c = 4                                               # samples a cell side (0.25 km grid)
    nx, ny, nz = (np.array(F["dcfs"].shape) // c)
    def cells(a):
        return a[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c).mean(axis=(1, 3, 5)).ravel()
    lab = np.zeros((nx, ny, nz), bool)
    i = np.floor((pts[:, 0] - x[0]) / (c * (x[1] - x[0]))).astype(int)
    j = np.floor((pts[:, 1] - y[0]) / (c * (y[1] - y[0]))).astype(int)
    kk = np.floor((z[0] - pts[:, 2]) / (c * (z[0] - z[1]))).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (kk >= 0) & (kk < nz)
    lab[i[ok], j[ok], kk[ok]] = True
    lab = lab.ravel()
    res["cells"] = dict(n=int(lab.size), positive=int(lab.sum()))
    curves = {}
    for k in ("dcfs", "von_mises", "distance"):
        sc = cells(-dist_g if k == "distance" else F[k])
        res["cells"][k] = auc(sc[lab], sc[~lab])
        curves[k] = roc(sc, lab)
    if homog is not None:
        res["homog"] = analyse(homog, None, tag, tmin, tmax, mmin, log=lambda *a: None)[0]
    return res, curves, dict(am=am, pts=pts, dist_a=dist_a)


def table(res, log=print):
    log(f"{res['n']} aftershocks ({res['catalog']})")
    s = res["dcfs_sign"]
    log(f"  dCFS > 0 at {s['positive']} of {s['n']} ({100 * s['share']:.0f} %); of V {100 * s['share_of_V']:.0f} % "
        f"(p {s['p_binomial']:.2g}); of V within 5 km {100 * s['share_of_V_within_5km']:.0f} % (p {s['p_binomial_within_5km']:.2g})")
    log("  metric       point AUC [boot 5-95]   [jitter 5-95]   within-distance AUC   cell AUC   median at AS / in V")
    for k in ("dcfs", "von_mises", "shear", "normal", "distance"):
        r = res[k]
        cell = res["cells"].get(k, np.nan)
        wd = r["auc_within_distance"]
        log(f"  {k:10s}   {r['auc_point']:.3f} [{r['boot'][0]:.3f}-{r['boot'][2]:.3f}]   "
            f"[{r['jitter'][0]:.3f}-{r['jitter'][2]:.3f}]     {'' if wd is None else f'{wd:.3f}':>8s}          "
            f"{'' if not np.isfinite(cell) else f'{cell:.3f}':>6s}   {r['median_at_aftershocks']:.3g} / {r['median_in_V']:.3g}")


BIG_H = 2.18                     # hours: the M 4.5, 19:41 UTC
SPLITS = (("before the M4.5", dict(tmax=BIG_H)), ("after the M4.5", dict(tmin=BIG_H)), ("M >= 2", dict(mmin=2.0)))


def splits(run, tag="aftershocks", log=print):
    """The same statistics on parts of the sequence, in time and in magnitude
    (after the full analysis, so its random draws are not moved)."""
    out = {}
    for name, kw in SPLITS:
        r = analyse(run, None, tag, **kw)[0]
        s = r["dcfs_sign"]
        log(f"  {name:16s} n={r['n']:3d}  dCFS>0 {s['positive']}/{r['n']} (p {s['p_binomial_within_5km']:.2f})  "
            f"AUC dCFS {r['dcfs']['auc_point']:.3f} von Mises {r['von_mises']['auc_point']:.3f} "
            f"closeness {r['distance']['auc_point']:.3f}  within distance {r['dcfs']['auc_within_distance']:.3f} / "
            f"{r['von_mises']['auc_within_distance']:.3f}")
        out[name] = r
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--homog", default=None); ap.add_argument("--tag", default="aftershocks")
    ap.add_argument("--splits", action="store_true", help="also the sequence before and after the M4.5, and M >= 2")
    a = ap.parse_args()
    res, curves, _ = analyse(a.run, a.homog, a.tag)
    table(res)
    if "homog" in res:
        print("homogeneous half-space:"); table(res["homog"])
    if a.splits:
        print("parts of the sequence:")
        res["splits"] = splits(a.run, a.tag)
    json.dump(res, open(Path(a.run) / f"analysis_{a.tag}.json", "w"), indent=1, default=float)

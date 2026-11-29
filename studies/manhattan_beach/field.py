"""Stress change of a solved run at points: the aftershocks, a grid, or both.

  python field.py <run_dir> aftershocks|grid|probe [--half 10 --dx 0.25 --zmin -24]

Rebuilds the model from the run's mesh and materials, reads the solution, and
evaluates the ELASTIC stress (eigenstress removed) with the near-face readout
(``recover.NearField``; points within a tenth of an element of a face are read
from that far inside, ``volume.stand_off``). Stress in GPa, tension positive.
Writes ``<run_dir>/stress_<what>.npz``.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from mbem.evaluate import evaluate_stress, evaluate_displacement
from mbem.recover import NearField
from mbem.volume import classify, stand_off
import model as md
import catalog

from paths import ROOT


class Pts:
    def __init__(self, p):
        self.points = np.ascontiguousarray(p, float)


def load_run(run):
    rep = json.load(open(Path(run) / "report.json"))
    mats = [tuple(m) for m in rep["materials"]]
    model, P, F, meta = md.region_model(rep["mesh"], mats)
    s = np.load(Path(run) / "solution.npz")
    sol = {k: s[k] for k in s.files}
    return model, P, F, meta, sol, rep


def stress_at(model, P, F, sol, pts, chunk=4000, log=print, disp=False):
    eps = md.eps_spec(P, F)
    near = NearField(model)
    code = classify(model, Pts(pts))
    sig = np.full((len(pts), 3, 3), np.nan)
    u = np.full((len(pts), 3), np.nan) if disp else None
    t0 = time.time()
    for i, r in enumerate(model.regions, start=1):
        where = np.flatnonzero(code == i)
        for s in range(0, where.size, chunk):
            sel = where[s:s + chunk]
            p = stand_off(model, r, pts[sel], eps, near)
            sig[sel] = evaluate_stress(model, r, sol, p, eps, subtract_anelastic=True, warn_near=False, near=near)
            if disp:
                u[sel] = evaluate_displacement(model, r, sol, p, eps, warn_near=False, near=near)
        log(f"  {r.name}: {where.size} points ({time.time() - t0:.0f} s)")
    return sig, code, u


def aftershock_points(path=None):
    return catalog.events_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("what")
    ap.add_argument("--half", type=float, default=10.0); ap.add_argument("--dx", type=float, default=0.25)
    ap.add_argument("--zmin", type=float, default=-24.0)
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    model, P, F, meta, sol, rep = load_run(a.run)
    out = {}
    if a.what == "aftershocks":
        A = aftershock_points(a.catalog)
        z = np.minimum(A["z"], -0.05)                    # a catalogue depth of 0 is read just below the top
        pts = np.c_[A["x"], A["y"], z]
        out.update({k: A[k] for k in A})
    elif a.what == "grid":
        xs = np.arange(-a.half, a.half + 1e-9, a.dx)
        zs = np.arange(-a.dx, a.zmin - 1e-9, -a.dx)
        X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
        pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
        out.update(x=xs, y=xs, z=zs)
    elif a.what == "probe":                               # a line through the hypocentre, down
        zs = np.arange(-0.25, -30.0, -0.25)
        pts = np.c_[np.full_like(zs, 4.0), np.full_like(zs, 0.0), zs]
        out.update(z=zs)
    sig, code, u = stress_at(model, P, F, sol, pts, disp=(a.what != "grid"))
    out.update(points=pts, sigma=sig, region=code)
    if u is not None:
        out["u"] = u
    name = f"stress_{a.tag or a.what}.npz"
    np.savez(Path(a.run) / name, **out)
    print("->", Path(a.run) / name)


if __name__ == "__main__":
    main()

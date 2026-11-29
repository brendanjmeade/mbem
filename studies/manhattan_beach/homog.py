"""The same rupture in a HOMOGENEOUS half-space (cutde, Nikkhoo & Walter 2015):
the reference the four materials are measured against. Same triangles and slip
shape, slip scaled to the same moment; for a fixed moment the stress of a
uniform medium does not depend on mu, only on nu (taken 0.25).

  python homog.py aftershocks|grid [--half 10 --dx 0.25 --zmin -24]
Writes ROOT/out/homog/stress_<what>.npz (plane b: out/homog_plane2) in field.py's format (GPa).
"""
import argparse, json
from pathlib import Path
import numpy as np
import cutde.halfspace as hs
import cutde.geometry as cg
import model as md, catalog

from paths import ROOT, mesh_path, homog_dir
NU = 0.25
MU_REF = 30.0            # GPa; any value: the field at fixed moment is mu-free


def source(mesh=None):
    mesh = mesh or mesh_path()
    M, B, meta = md.load(mesh)
    tris, slip, mu_area = [], [], 0.0
    for k, mu in (("fault_up", meta["mu"][1]), ("fault_lo", meta["mu"][2])):
        v, t = M[k]
        p = v[t]
        a = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        tris.append(p); slip.append(B[k]); mu_area += mu * np.sum(np.linalg.norm(B[k], axis=1) * a)
    tris, slip = np.concatenate(tris), np.concatenate(slip)
    a = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    slip = slip * mu_area / (MU_REF * np.sum(np.linalg.norm(slip, axis=1) * a))   # same moment at MU_REF
    return np.ascontiguousarray(tris), np.ascontiguousarray(slip)


def stress(pts, tris, slip, chunk=20000):
    R = cg.compute_efcs_to_tdcs_rotations(tris)
    s_t = np.ascontiguousarray(np.einsum("sij,sj->si", R, slip))
    out = np.empty((len(pts), 3, 3))
    for i in range(0, len(pts), chunk):
        e = hs.strain_free(np.ascontiguousarray(pts[i:i + chunk]), tris, s_t, NU)
        sv = cg.strain_to_stress(e, MU_REF, NU)
        o = out[i:i + chunk]
        o[:, 0, 0], o[:, 1, 1], o[:, 2, 2] = sv[:, 0], sv[:, 1], sv[:, 2]
        o[:, 0, 1] = o[:, 1, 0] = sv[:, 3]; o[:, 0, 2] = o[:, 2, 0] = sv[:, 4]; o[:, 1, 2] = o[:, 2, 1] = sv[:, 5]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--half", type=float, default=10.0); ap.add_argument("--dx", type=float, default=0.25)
    ap.add_argument("--zmin", type=float, default=-24.0); ap.add_argument("--catalog", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tris, slip = source()
    out = {}
    if a.what == "aftershocks":
        A = catalog.events_csv(a.catalog)
        pts = np.c_[A["x"], A["y"], np.minimum(A["z"], -0.05)]
        out.update(A)
    else:
        xs = np.arange(-a.half, a.half + 1e-9, a.dx); zs = np.arange(-a.dx, a.zmin - 1e-9, -a.dx)
        X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
        pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
        out.update(x=xs, y=xs, z=zs)
    out.update(points=pts, sigma=stress(pts, tris, slip) * 1.0)    # GPa (MU_REF in GPa, slip in km)
    d = homog_dir(); d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"stress_{a.tag or a.what}.npz", **out)
    print("->", d / f"stress_{a.tag or a.what}.npz", len(pts))

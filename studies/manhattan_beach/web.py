"""The data of the mbem site's Manhattan Beach page.

  python web.py <run_dir> <homog_dir> <site_data_dir>

Writes into <site_data_dir> (website/public/data/mb/a/ for plane a, .../b/ for
plane b, LA_PLANE=2):
  manifest.json        what everything is, every file's bytes and sha256
  fault.bin            both rupture parts: float32 xyz, uint32 triangles, float32 slip (m)
  layers.bin           the three interfaces inside the view box: float32 xyz, uint32 triangles, uint8 which
  shell_<model>_<scalar>_<level>.bin   isosurfaces: float32 xyz, uint32 triangles
  aftershocks.json     every aftershock: x y z (km), magnitude, hours, and the metrics there
  coast.json           the coastline in the view box (km)
All in km, z up, the frame of geo.py (x east, y north about the
CI epicentre).
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import iso, metrics as mt, model as md, analysis as an

from paths import ROOT
VIEW = 10.0                               # km, half-width shown
LEVELS = dict(dcfs=[0.03, 0.1, 0.3, 1.0], von_mises=[0.1, 0.3, 1.0, 3.0])   # MPa


def write(path, *arrays):
    b = b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)
    path.write_bytes(b)
    return dict(file=path.name, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def main(run, homog, out):
    run, homog, out = Path(run), Path(homog), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = json.load(open(run / "report.json"))
    M, B, meta = md.load(rep["mesh"])
    files = {}
    # rupture
    V, T, S, part = [], [], [], []
    off = 0
    for k in ("fault_up", "fault_lo"):
        v, t = M[k]
        V.append(v); T.append(t + off); off += len(v)
        S.append(np.linalg.norm(B[k], axis=1) * 1e3); part.append(np.full(len(t), 0 if k == "fault_up" else 1))
    V, T, S = np.concatenate(V), np.concatenate(T), np.concatenate(S)
    files["fault"] = dict(write(out / "fault.bin", V.astype("<f4"), T.astype("<u4"), S.astype("<f4")),
                          vertices=len(V), triangles=len(T), slip_max_m=float(S.max()))
    # interfaces inside the view box (whole triangles whose centroid is inside)
    V, T, W = [], [], []
    off = 0
    for k in (1, 2, 3):
        v, t = M[f"S{k}"]
        c = v[t].mean(1)
        keep = (np.abs(c[:, 0]) <= VIEW) & (np.abs(c[:, 1]) <= VIEW)
        used = np.unique(t[keep]); remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
        V.append(v[used]); T.append(remap[t[keep]] + off); W.append(np.full(keep.sum(), k)); off += len(used)
    V, T, W = np.concatenate(V), np.concatenate(T), np.concatenate(W)
    files["layers"] = dict(write(out / "layers.bin", V.astype("<f4"), T.astype("<u4"), W.astype("u1")),
                           vertices=len(V), triangles=len(T))
    # shells
    shells = []
    for name, d in (("layers", run), ("homog", homog)):
        G = np.load(d / "stress_grid.npz")
        x, y, z, F, _ = an.grid_fields(G)
        zr = z[::-1]
        org = (x[0], y[0], zr[0]); sp = (x[1] - x[0], y[1] - y[0], zr[1] - zr[0])
        for scalar, levels in LEVELS.items():
            f = F[scalar][:, :, ::-1]
            for lv in levels:
                for sign in ((1, -1) if scalar == "dcfs" else (1,)):
                    Vs, Ts = iso.isosurface(sign * f, lv, org, sp)
                    tag = f"{name}_{scalar}_{'p' if sign > 0 else 'm'}{lv:g}"
                    e = write(out / f"shell_{tag}.bin", Vs.astype("<f4"), Ts.astype("<u4"))
                    shells.append(dict(e, model=name, scalar=scalar, level_MPa=lv * sign,
                                       vertices=len(Vs), triangles=len(Ts)))
    # aftershocks and their metrics
    A = np.load(run / "stress_aftershocks.npz", allow_pickle=True)
    H = np.load(homog / "stress_aftershocks.npz", allow_pickle=True)
    mL, mH = an.measures(A["sigma"]), an.measures(H["sigma"])
    evs = [dict(id=str(A["id"][i]), x=round(float(A["x"][i]), 3), y=round(float(A["y"][i]), 3),
                z=round(float(A["points"][i, 2]), 3), mag=float(A["mag"][i]), t_h=round(float(A["t_h"][i]), 4),
                dcfs=round(float(mL["dcfs"][i]), 5), vm=round(float(mL["von_mises"][i]), 5),
                dcfs_h=round(float(mH["dcfs"][i]), 5), vm_h=round(float(mH["von_mises"][i]), 5))
           for i in range(len(A["x"]))]
    (out / "aftershocks.json").write_text(json.dumps(dict(catalog=str(A["source"]), events=evs)))
    files["aftershocks"] = dict(file="aftershocks.json", count=len(evs))
    import coast
    C = [np.round(l, 3).tolist() for l in coast.lines(VIEW + 2)]
    (out / "coast.json").write_text(json.dumps(C))
    files["coast"] = dict(file="coast.json", lines=len(C))
    n, r = mt.receiver()
    from paths import PLANE
    man = dict(schema=1, units="km, MPa, m", axis_up="z", view_half_km=VIEW, plane=PLANE,
               event=dict(id="ci41581136", time="2026-11-28T17:30:29.73Z", Mw=round(meta["Mw"], 2),
                          M0=meta["M0"], hypo=meta["hypo"], strike=meta["strike"], dip=meta["dip"], rake=meta["rake"],
                          L_km=meta["L_km"], W_km=meta["W_km"], mean_slip_m=meta["s0_m"]),
               layers=dict(mu_GPa=meta["mu"], lam_GPa=meta["lam"], rho=meta["rho"], levels_at_walls=meta["levels"],
                           interface_2_3_flat_km=meta["zc"]),
               receiver=dict(normal=n.tolist(), slip=r.tolist(), friction=mt.MU_EFF),
               levels=LEVELS, files=files, shells=shells)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    tot = sum(f["bytes"] for f in shells) + sum(f.get("bytes", 0) for f in files.values())
    print(f"{len(shells)} shells, {tot / 1e6:.1f} MB binary ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])

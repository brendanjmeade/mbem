"""CVM-H 15.1.1 (GTL off) sampled on a grid about the epicentre, by depth below
the local surface (the model's own top: ground or sea floor).

  python cvm_grid.py <half_km> <dx_km> <out.npz>

Depths: every 0.25 km to 10 km, every 0.5 km to 40 km. vx_lite is the CVM-H
package's own query program, built from the SCEC archive under ../build.
"""
import subprocess, sys, time
from pathlib import Path
import numpy as np
import geo

from paths import ROOT
VX = ROOT / "build/cvmh/src/vx_lite"
DATA = ROOT / "raw/cvmh/data"
DEPTHS = np.r_[np.arange(0.0, 10.0, 0.25), np.arange(10.0, 40.01, 0.5)]


def query(lon, lat, depth_km):
    inp = "\n".join(f"{a:.6f} {b:.6f} {1000 * c:.1f}" for a, b, c in zip(lon, lat, depth_km)) + "\n"
    out = subprocess.run([str(VX), "-g", "-m", str(DATA), "-z", "dep"], input=inp, capture_output=True,
                         text=True, check=True, env={"LD_LIBRARY_PATH": str(VX.parent)}).stdout
    cols = [ln.split() for ln in out.splitlines() if ln.strip()]
    vp = np.array([float(c[-3]) for c in cols]); vs = np.array([float(c[-2]) for c in cols])
    rho = np.array([float(c[-1]) for c in cols]); topo = np.array([float(c[7]) for c in cols])
    src = np.array([c[11] for c in cols]); base = np.array([float(c[9]) for c in cols])
    moho = np.array([float(c[10]) for c in cols])
    return vp, vs, rho, topo, base, moho, src


if __name__ == "__main__":
    half, dx, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    xs = np.arange(-half, half + 1e-9, dx)
    X, Y, D = np.meshgrid(xs, xs, DEPTHS, indexing="ij")
    lon, lat = geo.to_lonlat(X.ravel(), Y.ravel())
    t = time.time()
    vp, vs, rho, topo, base, moho, src = query(lon, lat, D.ravel())
    sh = X.shape
    np.savez_compressed(out, x=xs, y=xs, depth=DEPTHS, vp=vp.reshape(sh), vs=vs.reshape(sh),
                        rho=rho.reshape(sh), topo=topo.reshape(sh)[:, :, 0], base=base.reshape(sh)[:, :, 0],
                        moho=moho.reshape(sh)[:, :, 0], src=src.reshape(sh))
    print(f"{X.size} points in {time.time() - t:.1f} s -> {out}")

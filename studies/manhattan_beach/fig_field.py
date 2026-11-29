"""The stress change: dCFS (mainshock-parallel receivers, friction 0.4) and von
Mises, in a section across strike through the hypocentre and in map view at
11 km depth (in the upper crust, 1.4 km above the interface the rupture
crosses: a map AT the interface would cross it wherever it wanders), with the
aftershocks within 1.5 km of each.

  python fig_field.py <run_dir> <out.png> [--homog <dir>]   (a third column: the homogeneous half-space)
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, LogNorm
from scipy.interpolate import RegularGridInterpolator
import analysis as an, build_mesh as bm, model as md

from paths import ROOT, mesh_path
SLAB = 1.5


def fields(run):
    G = np.load(Path(run) / "stress_grid.npz")
    x, y, z, F, _ = an.grid_fields(G)
    return {k: RegularGridInterpolator((x, y, z[::-1]), F[k][:, :, ::-1], bounds_error=False) for k in ("dcfs", "von_mises")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--homog")
    a = ap.parse_args()
    runs = [("four layers", a.run)] + ([("homogeneous", a.homog)] if a.homog else [])
    s, d, n = bm.frame()
    h = np.array([d[0], d[1], 0.0]); h /= np.linalg.norm(h)              # dip direction, horizontal
    az = np.degrees(np.arctan2(h[0], h[1])) % 360                        # its azimuth
    A = np.load(Path(a.run) / "stress_aftershocks.npz", allow_pickle=True)
    P = A["points"]
    u_a = (P[:, :2] @ h[:2]); v_a = (P[:, :2] @ s[:2])
    zc = -float(md.load(mesh_path())[2]["zc"])
    z_map = -11.0
    M, _, _ = md.load(mesh_path())
    u = np.linspace(-9.5, 9.5, 381); zz = np.linspace(-0.3, -23.5, 465)
    U, Z = np.meshgrid(u, zz, indexing="ij")
    sec = np.c_[(U * h[0]).ravel(), (U * h[1]).ravel(), Z.ravel()]
    xm = np.linspace(-9.5, 9.5, 381)
    XM, YM = np.meshgrid(xm, xm, indexing="ij")
    mp = np.c_[XM.ravel(), YM.ravel(), np.full(XM.size, z_map)]
    plt.rcParams.update({"font.size": 8})
    ncol = len(runs)
    fig, axes = plt.subplots(4, ncol, figsize=(3.3 * ncol + 0.6, 12.5), squeeze=False)
    norms = dict(dcfs=SymLogNorm(linthresh=0.01, vmin=-3, vmax=3, base=10), von_mises=LogNorm(vmin=0.01, vmax=10))
    cmaps = dict(dcfs="RdBu_r", von_mises="magma_r")
    labels = dict(dcfs=r"$\Delta$CFS (MPa)", von_mises="von Mises (MPa)")
    letters = iter("abcdefghijkl")
    ims = {}
    for c, (title, run) in enumerate(runs):
        F = fields(run)
        for r, (key, where) in enumerate((("dcfs", "sec"), ("dcfs", "map"), ("von_mises", "sec"), ("von_mises", "map"))):
            ax = axes[r, c]
            if where == "sec":
                val = F[key](sec).reshape(U.shape)
                ims[key] = ax.pcolormesh(U, Z, val, norm=norms[key], cmap=cmaps[key], shading="nearest", rasterized=True)
                for k in ("fault_up", "fault_lo"):
                    v3 = M[k][0]
                    pu = v3[:, :2] @ h[:2]
                    ax.plot([pu.min(), pu.max()], [v3[:, 2].max(), v3[:, 2].min()], color="k", lw=1.2)
                sel = np.abs(v_a) <= SLAB
                ax.scatter(u_a[sel], P[sel, 2], s=6, facecolor="none", edgecolor="k", lw=0.5)
                ax.axhline(zc, color="0.4", lw=0.5, ls=":")
                ax.set_aspect("equal"); ax.set_xlim(-9.5, 9.5); ax.set_ylim(-23.5, 0)
                ax.set_xticks([-9, 0, 9]); ax.set_yticks([-20, -10, 0])
                ax.set_xlabel(f"across strike, toward {az:.0f}° (km)") if r == 2 else None
                if c == 0: ax.set_ylabel("z (km)")
            else:
                val = F[key](mp).reshape(XM.shape)
                ax.pcolormesh(XM, YM, val, norm=norms[key], cmap=cmaps[key], shading="nearest", rasterized=True)
                # the rupture's outline in map view
                for k in ("fault_up", "fault_lo"):
                    v3 = M[k][0]
                    ax.plot(v3[:, 0], v3[:, 1], ",", color="k", alpha=0.15)
                sel = np.abs(P[:, 2] - z_map) <= SLAB
                ax.scatter(P[sel, 0], P[sel, 1], s=6, facecolor="none", edgecolor="k", lw=0.5)
                ax.set_aspect("equal"); ax.set_xlim(-9.5, 9.5); ax.set_ylim(-9.5, 9.5)
                ax.set_xticks([-9, 0, 9]); ax.set_yticks([-9, 0, 9])
                ax.set_xlabel("x, east (km)") if r == 3 else None
                if c == 0: ax.set_ylabel("y, north (km)")
            if r == 0: ax.set_title(title)
            ax.text(0.96, 0.04, next(letters), transform=ax.transAxes, ha="right", va="bottom")
            ax.tick_params(direction="out", length=3, width=0.8)
    for r, key in ((0, "dcfs"), (2, "von_mises")):
        pos0, pos1 = axes[r, -1].get_position(), axes[r + 1, -1].get_position()
        cax = fig.add_axes([pos0.x1 + 0.02, pos1.y0, 0.012, pos0.y1 - pos1.y0])
        cb = fig.colorbar(ims[key], cax=cax)
        cb.set_label(labels[key])
    fig.savefig(a.out, dpi=250, bbox_inches="tight")
    print("->", a.out)


if __name__ == "__main__":
    main()

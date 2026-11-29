"""The earth model: CVM-H's shear modulus and the four layers it is cut into.

a: a section across strike (south to north through the epicentre) of CVM-H mu,
   the quantized interfaces drawn on it; b: the same section quantized;
   c: mu with depth under the epicentre, CVM-H and the four values.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_mesh as bm

from paths import ROOT


def main(out=ROOT / "figs/la_earth.png"):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data/cvm_60km_1km.npz")
    x, y, dep = d["x"], d["y"], d["depth"]
    mu = d["rho"] * d["vs"] ** 2 * 1e-9
    i0 = int(np.argmin(np.abs(x)))
    f, thick, zc, mats = bm.interface_maps(ROOT / "data/layers.npz")
    ys = np.linspace(-30, 30, 241)
    pts = np.c_[np.zeros_like(ys), ys]
    zi = [-g(pts) for g in f]
    sel = (np.abs(y) <= 30)
    sec = mu[i0][sel][:, dep <= 40]
    Y, Z = np.meshgrid(y[sel], dep[dep <= 40], indexing="ij")
    q = np.zeros_like(Z)
    for k in range(3):
        q += (Z > np.interp(Y, ys, zi[k])).astype(int)
    vals = np.array(mats["mu"])
    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], hspace=0.18, wspace=0.12)
    vmin, vmax = 0, 65
    for row, (data, lab) in enumerate(((sec, "a"), (vals[q.astype(int)], "b"))):
        ax = fig.add_subplot(gs[row, 0])
        im = ax.pcolormesh(Y, -Z, data, cmap="viridis", vmin=vmin, vmax=vmax, shading="nearest", rasterized=True)
        for k in range(3):
            ax.plot(ys, -zi[k], color="w", lw=0.8)
        ax.plot([0], [bm.HYPO[2]], marker="*", ms=10, mfc="#ff7f0e", mec="k", mew=0.6)
        ax.set_aspect("equal"); ax.set_xlim(-30, 30); ax.set_ylim(-40, 0)
        ax.set_xticks([-30, 0, 30]); ax.set_yticks([-40, -20, 0])
        ax.set_ylabel("z (km)")
        if row == 1:
            ax.set_xlabel("y, south to north (km)")
        else:
            ax.set_xticklabels([])
        ax.text(0.98, 0.06, lab, transform=ax.transAxes, ha="right", va="bottom", color="w")
        ax.tick_params(direction="out", length=3, width=0.8)
    pos = fig.axes[1].get_position()
    cax = fig.add_axes([pos.x1 + 0.06, pos.y0 + 0.02, 0.018, pos.height - 0.04])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 20, 40, 60])
    cb.set_label(r"$\mu$ (GPa)")
    ax = fig.add_subplot(gs[0, 1])
    j0 = int(np.argmin(np.abs(y)))
    ax.plot(mu[i0, j0], -dep, color="0.3", lw=1.2, label="CVM-H")
    zz = np.r_[0, [-g(np.array([[0.0, 0.0]]))[0] for g in f], 40]
    for k in range(4):
        ax.plot([vals[k], vals[k]], [-zz[k], -zz[k + 1]], color="#1f77b4", lw=2)
        if k < 3:
            ax.plot([vals[k], vals[k + 1]], [-zz[k + 1], -zz[k + 1]], color="#1f77b4", lw=2)
    ax.axhline(bm.HYPO[2], color="#ff7f0e", lw=0.8, ls="--")
    ax.set_xlim(0, 70); ax.set_ylim(-40, 0); ax.set_xticks([0, 35, 70]); ax.set_yticks([-40, -20, 0])
    ax.set_yticklabels([])
    ax.set_aspect(70 / 60 * 1.0 * (60 / 40) / (70 / 40) if False else "auto")
    ax.set_xlabel(r"$\mu$ (GPa)")
    ax.text(0.95, 0.97, "c", transform=ax.transAxes, ha="right", va="top")
    ax.tick_params(direction="out", length=3, width=0.8)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main()

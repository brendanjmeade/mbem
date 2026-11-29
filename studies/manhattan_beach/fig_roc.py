"""Aftershocks against the stress change.

a: ROC of the 1 km cells (positive: an aftershock in it) for dCFS, von Mises
   and closeness to the rupture; four layers solid, homogeneous dashed.
b: dCFS at the aftershocks against dCFS over the volume within 5 km of the rupture.
c: the point AUC within shells of distance from the rupture (dCFS, von Mises),
   which asks what each metric says beyond distance.

  python fig_roc.py <run_dir> <homog_dir> <out.png>
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analysis as an

COL = dict(dcfs="#d95f02", von_mises="#7570b3", distance="0.45")
LAB = dict(dcfs=r"$\Delta$CFS", von_mises="von Mises", distance="closeness")


def main(run, homog, out):
    R, C, X = an.analyse(run)
    H, CH, XH = an.analyse(homog)
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw=dict(wspace=0.35))
    ax = axes[0]
    for k in ("dcfs", "von_mises", "distance"):
        f, t = C[k]
        ax.plot(f, t, color=COL[k], lw=1.4, label=f"{LAB[k]} {R['cells'][k]:.2f}")
        if k != "distance":
            f, t = CH[k]
            ax.plot(f, t, color=COL[k], lw=1.0, ls="--")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_box_aspect(1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.legend(frameon=False, loc="lower right", title="cell AUC")
    ax.text(0.96, 0.96, "a", transform=ax.transAxes, ha="right", va="top")
    # b: distributions
    ax = axes[1]
    G = np.load(Path(run) / "stress_grid.npz")
    x, y, z, F, gp = an.grid_fields(G)
    dist = an.fault_tree().query(gp)[0]
    vol = F["dcfs"].ravel()[dist <= 5.0]
    bins = np.r_[-np.logspace(1, -3, 25), np.logspace(-3, 1, 25)]
    av = np.clip(X["am"]["dcfs"], -9.9, 9.9)
    ax.hist(np.clip(vol, -9.9, 9.9), bins=bins, weights=np.full(len(vol), 1 / len(vol)), color="0.8",
            label="volume within 5 km")
    ax.hist(av, bins=bins, weights=np.full(len(av), 1 / len(av)), histtype="step", color=COL["dcfs"], lw=1.4,
            label="aftershocks")
    ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlim(-10, 10); ax.set_xticks([-10, -0.01, 0.01, 10])
    ax.set_xticklabels(["-10", "-0.01", "0.01", "10"])
    ax.set_yticks([]); ax.set_xlabel(r"$\Delta$CFS (MPa)"); ax.set_ylabel("share per bin")
    ax.set_box_aspect(1)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    s = R["dcfs_sign"]
    ax.text(0.50, 0.62, f"$\\Delta$CFS > 0 at {s['positive']} of {s['n']}\nand in {100 * s['share_of_V_within_5km']:.0f} % of the volume",
            transform=ax.transAxes, ha="center", va="top", fontsize=7)
    ax.text(0.96, 0.96, "b", transform=ax.transAxes, ha="right", va="top")
    # c: AUC within distance shells
    ax = axes[2]
    for k in ("dcfs", "von_mises"):
        for res, ls in ((R, "-"), (H, "--")):
            sh = res[k]["shells"]
            mid = [0.5 * (a + b) for a, b, n, v in sh]
            ax.plot(mid, [v for *_, v in sh], ls, color=COL[k], marker="o", ms=3, lw=1.2 if ls == "-" else 0.9,
                    label=LAB[k] if ls == "-" else None)
    ax.axhline(0.5, color="0.6", lw=0.6)
    ax.set_xlim(0, 3); ax.set_ylim(0, 1); ax.set_xticks([0, 1.5, 3]); ax.set_yticks([0, 0.5, 1])
    ax.set_box_aspect(1)
    ax.set_xlabel("distance from the rupture (km)"); ax.set_ylabel("AUC within the shell")
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.96, 0.96, "c", transform=ax.transAxes, ha="right", va="top")
    fig.savefig(out, dpi=250, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])

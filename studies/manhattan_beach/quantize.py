"""Four materials from CVM-H, as layers with 3-D interfaces.

1. The shear modulus mu = rho Vs^2 of every grid cell in the box (|x|, |y| <=
   HALF, depth <= DEPTH), volume-weighted, clustered into four values by 1-D
   k-means (Lloyd from many starts; 1-D, so the best start is the optimum).
2. Every map column is cut into four layers in order of depth (a layer may be
   absent) by the monotone segmentation that best fits its mu with the four
   values (least squares, dynamic programming): velocity inversions are
   absorbed, not followed.
3. The four values are re-taken as the means of what the layers hold, and
   (2)-(3) repeated until the layers stop moving.
4. Each interface map is smoothed (Gaussian, SMOOTH km), its order kept, and a
   layer thinner than PINCH km is closed (its two interfaces made one).
   Toward the walls the maps blend to their box means (from TAPER0 to HALF),
   so every layer meets the walls with a constant thickness.

Each layer's lambda (and density, for the record) is the volume mean of its
cells. Writes ROOT/data/layers.npz (``paths``) and prints the table.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

from paths import ROOT
HALF, DEPTH = 40.0, 40.0
SMOOTH, PINCH = 1.5, 0.15
TAPER0 = 30.0
K = 4


def kmeans1d(v, w, k, starts=200, seed=0):
    rng = np.random.default_rng(seed)
    order = np.argsort(v); v, w = v[order], w[order]
    best = None
    qs = np.cumsum(w) / w.sum()
    for s in range(starts):
        c = np.sort(np.interp(np.sort(rng.random(k)) if s else (np.arange(k) + 0.5) / k, qs, v))
        for _ in range(200):
            cut = 0.5 * (c[1:] + c[:-1])
            lab = np.searchsorted(cut, v)
            new = np.array([np.average(v[lab == j], weights=w[lab == j]) if np.any(lab == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        cost = np.sum(w * (v - c[lab]) ** 2)
        if best is None or cost < best[0]:
            best = (cost, c.copy())
    return best[1], best[0]


def segment(mu, w, c):
    """Monotone class labels (n,) minimizing sum w (mu - c[label])^2."""
    n, k = len(mu), len(c)
    cost = w[:, None] * (mu[:, None] - c[None, :]) ** 2
    D = np.full((n, k), np.inf); B = np.zeros((n, k), int)
    D[0] = cost[0]
    for j in range(1, n):
        run = np.minimum.accumulate(D[j - 1])                 # best over classes <= current
        arg = np.array([int(np.argmin(D[j - 1][:m + 1])) for m in range(k)])
        D[j] = run + cost[j]; B[j] = arg
    lab = np.zeros(n, int); lab[-1] = int(np.argmin(D[-1]))
    for j in range(n - 1, 0, -1):
        lab[j - 1] = B[j, lab[j]]
    return lab


def interfaces_from_labels(lab, depth):
    """Depths (k-1,) of the tops of classes 1..k-1 (0-based 1..), midpoint between samples."""
    k = K
    out = np.empty(k - 1)
    for m in range(1, k):
        below = np.flatnonzero(lab >= m)
        if below.size == 0:
            out[m - 1] = DEPTH
        elif below[0] == 0:
            out[m - 1] = 0.0
        else:
            j = below[0]
            out[m - 1] = 0.5 * (depth[j - 1] + depth[j])
    return out


def main(grid=ROOT / "data/cvm_60km_1km.npz", out=ROOT / "data/layers.npz"):
    d = np.load(grid)
    x, y, dep = d["x"], d["y"], d["depth"]
    ix = np.flatnonzero(np.abs(x) <= HALF + 1e-9); iy = np.flatnonzero(np.abs(y) <= HALF + 1e-9)
    iz = np.flatnonzero(dep <= DEPTH + 1e-9)
    sl = np.ix_(ix, iy, iz)
    vs, vp, rho = d["vs"][sl], d["vp"][sl], d["rho"][sl]
    mu = rho * vs ** 2 * 1e-9; lam = rho * (vp ** 2 - 2 * vs ** 2) * 1e-9
    z = dep[iz]
    dz = np.gradient(z); dz[0] *= 0.5; dz[-1] *= 0.5                 # trapezoid weights
    W = np.broadcast_to(dz, mu.shape)
    c, cost = kmeans1d(mu.ravel(), W.ravel(), K)
    print("k-means on mu (GPa):", np.round(c, 2))
    nx, ny = mu.shape[:2]
    for it in range(8):
        labs = np.empty(mu.shape, int)
        for a in range(nx):
            for b in range(ny):
                labs[a, b] = segment(mu[a, b], dz, c)
        new = np.array([np.average(mu[labs == j], weights=W[labs == j]) for j in range(K)])
        moved = np.abs(new - c).max()
        c = new
        print(f"  iteration {it}: values {np.round(c, 2)}  (moved {moved:.3f})")
        if moved < 1e-3:
            break
    raw = np.stack([[interfaces_from_labels(labs[a, b], z) for b in range(ny)] for a in range(nx)])  # (nx, ny, 3)
    # smooth, keep the order, close thin layers, blend to box means near the walls
    zi = np.stack([gaussian_filter(raw[..., m], SMOOTH / (x[1] - x[0]), mode="nearest") for m in range(K - 1)], -1)
    X, Y = np.meshgrid(x[ix], y[iy], indexing="ij")
    s = np.maximum(np.abs(X), np.abs(Y))
    wgt = np.clip((s - TAPER0) / (HALF - TAPER0), 0, 1)
    wgt = 0.5 - 0.5 * np.cos(np.pi * wgt)
    mean = zi.reshape(-1, K - 1).mean(0)
    zi = (1 - wgt[..., None]) * zi + wgt[..., None] * mean
    zi = np.maximum.accumulate(np.clip(zi, 0, DEPTH), axis=-1)          # depths nondecreasing
    top = np.concatenate([np.zeros(zi.shape[:2] + (1,)), zi], -1)
    for m in range(K - 1):
        thin = (zi[..., m] - top[..., m]) < PINCH
        zi[..., m][thin] = top[..., m][thin]
        top[..., m + 1] = zi[..., m]
    # layer values from the final geometry
    bounds = np.concatenate([np.zeros(zi.shape[:2] + (1,)), zi, np.full(zi.shape[:2] + (1,), DEPTH)], -1)
    lab = np.zeros(mu.shape, int)
    for m in range(1, K):
        lab += (z[None, None, :] > bounds[..., m][..., None]).astype(int)
    rows = []
    for j in range(K):
        sel = lab == j
        rows.append((np.average(mu[sel], weights=W[sel]), np.average(lam[sel], weights=W[sel]),
                     np.average(rho[sel], weights=W[sel]), W[sel].sum() / W.sum()))
    vals = np.array(rows)
    q = vals[lab, 0]
    rel = np.sqrt(np.average((mu - q) ** 2, weights=W)) / np.sqrt(np.average(mu ** 2, weights=W))
    print("\nlayer   mu (GPa)  lambda (GPa)   nu     rho    Vs eq (km/s)  volume share")
    for j, (m_, l_, r_, f_) in enumerate(vals):
        print(f"  {j + 1}     {m_:6.2f}     {l_:6.2f}     {l_ / (2 * (l_ + m_)):.3f}  {r_:6.0f}   {np.sqrt(m_ * 1e9 / r_) / 1e3:5.2f}        {f_:.3f}")
    print(f"rms misfit of the quantized mu: {100 * rel:.1f} % of the rms mu")
    i0 = int(np.argmin(np.abs(x[ix]))); j0 = int(np.argmin(np.abs(y[iy])))
    print("interface depths at the epicentre (km):", np.round(zi[i0, j0], 2), " raw:", np.round(raw[i0, j0], 2))
    for m in range(K - 1):
        print(f"  interface {m + 1}|{m + 2}: depth min {zi[..., m].min():.2f}  mean {zi[..., m].mean():.2f}  max {zi[..., m].max():.2f};"
              f" layer {m + 1} absent in {100 * np.mean(zi[..., m] - (top[..., m]) <= 0):.0f} % of columns")
    np.savez(out, x=x[ix], y=y[iy], z_interfaces=zi, raw=raw, mu=vals[:, 0], lam=vals[:, 1], rho=vals[:, 2],
             share=vals[:, 3], misfit=rel, half=HALF, depth=DEPTH, smooth=SMOOTH, pinch=PINCH, taper0=TAPER0)
    print("->", out)


if __name__ == "__main__":
    main()

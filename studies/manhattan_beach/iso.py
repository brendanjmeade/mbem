"""Isosurfaces of a scalar on a regular grid by marching tetrahedra (numpy).

Each cube is cut into six tetrahedra about its main diagonal (so neighbouring
cubes agree on every face and the surface has no cracks); a level crossing a
tetrahedron gives one triangle (one corner apart) or two (two and two).
Vertices on the same grid edge are welded. Triangles are wound so the normal
points toward increasing value.
"""
import numpy as np

# cube corners (i, j, k) offsets, and the six tetrahedra about the 0-6 diagonal
C = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
TETS = np.array([[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]])


def isosurface(F, level, origin, spacing):
    """F (nx, ny, nz); returns (V (m, 3), T (k, 3))."""
    F = np.asarray(F, float)
    nx, ny, nz = F.shape
    I, J, K = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), np.arange(nz - 1), indexing="ij")
    base = np.c_[I.ravel(), J.ravel(), K.ravel()]
    # skip cubes the level does not cross
    corners = base[:, None, :] + C[None]                                     # (nc, 8, 3)
    val = F[corners[..., 0], corners[..., 1], corners[..., 2]] - level
    ok = np.isfinite(val).all(1) & (val.min(1) < 0) & (val.max(1) >= 0)
    corners, val = corners[ok], val[ok]
    if not len(val):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    tv = val[:, TETS]                                                        # (nc, 6, 4)
    tc = corners[:, TETS]                                                    # (nc, 6, 4, 3)
    tv, tc = tv.reshape(-1, 4), tc.reshape(-1, 4, 3)
    inside = tv >= 0
    n_in = inside.sum(1)
    sel = (n_in > 0) & (n_in < 4)
    tv, tc, inside, n_in = tv[sel], tc[sel], inside[sel], n_in[sel]
    lin = lambda c: (c[..., 0] * ny + c[..., 1]) * nz + c[..., 2]
    tris_e = []                                                              # each triangle: 3 edges (pairs of corner indices)

    def edges(rows, a_idx, b_idx):
        # vertex on edge (a, b) for the given rows
        return np.stack([lin(tc[rows, a_idx]), lin(tc[rows, b_idx])], -1), tv[rows, a_idx], tv[rows, b_idx], \
            tc[rows, a_idx], tc[rows, b_idx]

    out_tris = []
    # one corner on one side (n_in == 1 or 3): one triangle
    for n_odd, odd_is_in in ((1, True), (3, False)):
        rows = np.flatnonzero(n_in == n_odd)
        if not rows.size:
            continue
        mask = inside[rows] if odd_is_in else ~inside[rows]
        odd = np.argmax(mask, axis=1)
        others = np.array([[j for j in range(4) if j != o] for o in range(4)])[odd]
        tri = [(odd, others[:, m]) for m in range(3)]
        out_tris.append((rows, tri, odd_is_in, odd))
    rows2 = np.flatnonzero(n_in == 2)
    V_keys, V_pos = [], []

    def vert(rows, a, b):
        ka, kb = lin(tc[rows, a]), lin(tc[rows, b])
        key = np.where(ka < kb, ka * (nx * ny * nz) + kb, kb * (nx * ny * nz) + ka)
        va, vb = tv[rows, a], tv[rows, b]
        t = va / (va - vb)
        p = tc[rows, a] + t[:, None] * (tc[rows, b] - tc[rows, a])
        V_keys.append(key); V_pos.append(p)
        return key

    T_keys = []
    for rows, tri, odd_is_in, odd in out_tris:
        k = [vert(rows, tri[m][0], tri[m][1]) for m in range(3)]
        T_keys.append(np.stack(k, 1))
    if rows2.size:
        ins = np.argsort(~inside[rows2], axis=1, kind="stable")              # first two inside, last two outside
        a0, a1, b0, b1 = ins[:, 0], ins[:, 1], ins[:, 2], ins[:, 3]
        k00, k01 = vert(rows2, a0, b0), vert(rows2, a0, b1)
        k11, k10 = vert(rows2, a1, b1), vert(rows2, a1, b0)
        T_keys += [np.stack([k00, k01, k11], 1), np.stack([k00, k11, k10], 1)]
    keys = np.concatenate(V_keys); pos = np.concatenate(V_pos)
    uk, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    V = pos[first] * np.asarray(spacing, float) + np.asarray(origin, float)
    T = np.searchsorted(uk, np.concatenate(T_keys))
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    # wind toward increasing value: compare the normal with the gradient at the centroid
    gx, gy, gz = np.gradient(F, *spacing)
    c = (V[T].mean(1) - origin) / spacing
    ijk = np.clip(np.round(c).astype(int), 0, np.array(F.shape) - 1)
    g = np.stack([gx[tuple(ijk.T)], gy[tuple(ijk.T)], gz[tuple(ijk.T)]], -1)
    nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, g) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return V, T


if __name__ == "__main__":
    # a sphere of radius 0.7 on a coarse grid: area against 4 pi r^2
    s = np.linspace(-1, 1, 41)
    X, Y, Z = np.meshgrid(s, s, s, indexing="ij")
    F = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    V, T = isosurface(F, 0.7, (-1, -1, -1), (s[1] - s[0],) * 3)
    a = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum()
    r = np.linalg.norm(V, axis=1)
    e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
    e = np.sort(e, 1); _, cnt = np.unique(e, axis=0, return_counts=True)
    nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    outward = np.mean(np.einsum("ij,ij->i", nrm, V[T].mean(1)) > 0)
    print(f"sphere r 0.7: {len(T)} triangles, area {a:.4f} vs {4*np.pi*0.49:.4f}, radius {r.min():.4f}-{r.max():.4f}, "
          f"edges used other than twice: {(cnt != 2).sum()}, outward {outward:.3f}")

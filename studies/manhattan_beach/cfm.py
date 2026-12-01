"""The faults of SCEC's Community Fault Model nearest the hypocentre, for the
viewer: CFM 7.0 (Plesch et al. 2007; doi:10.5281/zenodo.13685611).

  python cfm.py <site_data_dir>          (website/public/data/mb/cfm/)

Reads the preferred model's native triangulated surfaces (obj/preferred/native/
*.ts, GOCAD TSurf) straight out of ROOT/raw/cfm/CFM7.0_release_2024.zip
(``fetch.py cfm``), unpacking nothing. They are in UTM zone 11 on NAD27
(EPSG:26711), metres, z the elevation; here they go to the frame of ``geo``
(WGS84) by the transverse-Mercator inverse on Clarke 1866 and the
three-parameter NAD27 -> WGS84 shift for the conterminous US. That shift is
good to about 10 m where NADCON's grid would do better, and is checked against
the archive's own traces, which it gives on both datums.

The NEAREST faults are those whose surface comes closest to the CI hypocentre,
in three dimensions, by the exact distance from a point to each triangle. A
fault is shown whole: the viewer clips it at the view box's walls.

Writes faults.bin (per fault, in order: float32 xyz, then uint32 triangles)
and faults.json (each fault's name, distance and counts, the file's sha256).
"""
import hashlib, json, re, sys, zipfile
from pathlib import Path
import numpy as np
import geo
from paths import ROOT

ZIP = ROOT / "raw/cfm/CFM7.0_release_2024.zip"
SUBSET = "obj/preferred/native/"
HYPO = np.array([0.0, 0.0, -12.82])        # km, the CI hypocentre (the frame's origin is its epicentre)
COUNT = 6
NEAR_KM = 80.0                             # only faults with a vertex this close are measured

# Clarke 1866, UTM zone 11, and the NAD27 -> WGS84 shift (m) for CONUS (NIMA TR8350.2)
CLARKE = (6378206.4, 1 / 294.978698214)
WGS84 = (6378137.0, 1 / 298.257223563)
LON0_UTM, K0, E0 = -117.0, 0.9996, 500000.0
SHIFT = np.array([-8.0, 160.0, 176.0])


def _series(f):
    n = f / (2 - f)
    alpha = (n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240)
    beta = (n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96, n**2 / 48 + n**3 / 15, 17 * n**3 / 480)
    delta = (2 * n - 2 * n**2 / 3 - 2 * n**3, 7 * n**2 / 3 - 8 * n**3 / 5, 56 * n**3 / 15)
    return n, alpha, beta, delta


def utm_inverse(E, N, ell=CLARKE):
    """Easting, northing (m) -> lon, lat (deg) on ``ell``: Krueger's series to n^3."""
    a, f = ell
    n, _, beta, delta = _series(f)
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    xi, eta = np.asarray(N) / (K0 * A), (np.asarray(E) - E0) / (K0 * A)
    xp, ep = xi.copy(), eta.copy()
    for j, b in enumerate(beta, 1):
        xp -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        ep -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xp) / np.cosh(ep))
    lat = chi + sum(d * np.sin(2 * j * chi) for j, d in enumerate(delta, 1))
    lon = np.radians(LON0_UTM) + np.arctan2(np.sinh(ep), np.cos(xp))
    return np.degrees(lon), np.degrees(lat)


def _ecef(lon, lat, h, ell):
    a, f = ell
    e2 = f * (2 - f)
    lo, la = np.radians(lon), np.radians(lat)
    N = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return np.stack([(N + h) * np.cos(la) * np.cos(lo), (N + h) * np.cos(la) * np.sin(lo),
                     (N * (1 - e2) + h) * np.sin(la)], -1)


def _geodetic(X, ell):
    a, f = ell
    e2 = f * (2 - f)
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(6):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e2 * N / (N + h)))
    return np.degrees(np.arctan2(y, x)), np.degrees(lat), h


def nad27_utm_to_wgs84(E, N, h=0.0):
    lon, lat = utm_inverse(E, N, CLARKE)
    return _geodetic(_ecef(lon, lat, h, CLARKE) + SHIFT, WGS84)


def read_ts(text):
    """GOCAD TSurf -> (V (n, 3), T (m, 3)), every face of the file together."""
    ids, V, T = {}, [], []
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ("VRTX", "PVRTX"):
            ids[int(w[1])] = len(V)
            V.append([float(w[2]), float(w[3]), float(w[4])])
        elif w[0] == "ATOM":                        # a vertex that is another one
            ids[int(w[1])] = ids[int(w[2])]
        elif w[0] == "TRGL":
            T.append([ids[int(w[1])], ids[int(w[2])], ids[int(w[3])]])
    if "ZPOSITIVE Elevation" not in text:
        raise ValueError("expected elevations")
    return np.array(V), np.array(T, dtype=np.int64)


def point_triangle_distance(p, V, T):
    """The least distance from the point ``p`` to the triangles (exact)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = np.einsum("ij,ij->i", n, n)
    ok = nn > 1e-24
    # barycentric coordinates of the projection
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
    den = np.where(ok, d00 * d11 - d01 * d01, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = ok & (v >= 0) & (w >= 0) & (v + w <= 1)
    face = np.where(inside, np.abs((ap * n).sum(1)) / np.sqrt(np.where(ok, nn, 1.0)), np.inf)

    def seg(q, r):
        d = r - q
        t = np.clip(((p - q) * d).sum(1) / np.maximum((d * d).sum(1), 1e-24), 0, 1)
        return np.linalg.norm(p - (q + t[:, None] * d), axis=1)
    return float(np.minimum(face, np.minimum(seg(a, b), np.minimum(seg(b, c), seg(c, a)))).min())


def to_frame(V):
    lon, lat, _ = nad27_utm_to_wgs84(V[:, 0], V[:, 1])
    x, y = geo.to_xy(lon, lat)
    return np.stack([x, y, V[:, 2] / 1e3], 1)


def labels(objs):
    """'OCBA-PVFZ-MULT-Palos_Verdes_fault-CFM6' -> 'Palos Verdes fault': CFM's
    own name (part 4 of 5), with its section code (part 3) where two share it."""
    names = [o.split("-")[3].replace("_", " ") for o in objs]
    return [f"{n} ({o.split('-')[2]})" if names.count(n) > 1 else n for n, o in zip(names, objs)]


def check_traces(z):
    """The archive's traces on both datums, against this file's conversion."""
    def segs(name):
        out, cur = [], []
        for line in z.read(name).decode().splitlines():
            if line.startswith(">"):
                cur = []; out.append(cur)
            elif line.strip() and not line.startswith("#"):
                cur.append([float(s) for s in line.split()[:2]])
        return [np.array(s) for s in out if s]
    U, L = segs(SUBSET.replace("native/", "traces/gmt/") + "CFM7.0_traces.utm"), \
        segs(SUBSET.replace("native/", "traces/gmt/") + "CFM7.0_traces.lonLat")
    U, L = np.concatenate(U), np.concatenate(L)
    lon, lat, _ = nad27_utm_to_wgs84(U[:, 0], U[:, 1])
    x, y = geo.to_xy(lon, lat)
    xl, yl = geo.to_xy(L[:, 0], L[:, 1])
    near = np.hypot(xl, yl) < 100
    d = np.hypot(x - xl, y - yl)[near] * 1e3
    return len(U), int(near.sum()), float(np.median(d)), float(d.max())


def main(out):
    out = Path(out)
    z = zipfile.ZipFile(ZIP)
    n, m, med, mx = check_traces(z)
    print(f"traces: {n} points ({m} within 100 km), converted from NAD27 UTM against the archive's WGS84: "
          f"{med:.1f} m median, {mx:.1f} m most")
    found = []
    for name in sorted(z.namelist()):
        if not (name.startswith(SUBSET) and name.endswith(".ts")):
            continue
        V, T = read_ts(z.read(name).decode("utf-8", "replace"))
        X = to_frame(V)
        if np.hypot(X[:, 0], X[:, 1]).min() > NEAR_KM:
            continue
        obj = re.search(r"name:\s*(\S+)", z.read(name).decode("utf-8", "replace")).group(1)
        found.append((point_triangle_distance(HYPO, X, T), obj, X, T))
    found.sort(key=lambda f: f[0])
    print(f"{len(found)} faults with a vertex within {NEAR_KM:g} km; the nearest:")
    for d, obj, X, T in found[:COUNT + 6]:
        print(f"  {d:6.2f} km  {obj}  ({len(X)} vertices, depth {-X[:, 2].max():.1f}-{-X[:, 2].min():.1f} km)")
    out.mkdir(parents=True, exist_ok=True)
    blob, faults = [], []
    near = found[:COUNT]
    for (d, obj, X, T), name in zip(near, labels([f[1] for f in near])):
        blob += [X.astype("<f4").tobytes(), T.astype("<u4").tobytes()]
        faults.append(dict(object=obj, name=name, distance_km=round(d, 2),
                           depth_km=[round(-X[:, 2].max(), 1), round(-X[:, 2].min(), 1)],
                           vertices=len(X), triangles=len(T)))
    b = b"".join(blob)
    (out / "faults.bin").write_bytes(b)
    man = dict(schema=1, units="km", source="SCEC Community Fault Model 7.0, preferred, native mesh",
               doi="10.5281/zenodo.13685611", reference="Plesch et al. (2007)", measured_from=HYPO.tolist(),
               file=dict(file="faults.bin", bytes=len(b), sha256=hashlib.sha256(b).hexdigest()), faults=faults)
    (out / "faults.json").write_text(json.dumps(man, indent=1))
    print(f"{COUNT} faults, {len(b) / 1e3:.0f} kB ->", out)


if __name__ == "__main__":
    main(sys.argv[1])

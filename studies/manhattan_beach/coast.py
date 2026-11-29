"""The coastline about the epicentre, in the local frame (km), from the
Natural Earth 10 m coastline shapefile (cartopy's cache by default,
``NE_COASTLINE`` to point elsewhere), read directly: nothing else is needed."""
import os, struct
from pathlib import Path
import numpy as np
import geo

SHP = os.environ.get("NE_COASTLINE", str(Path.home() / ".local/share/cartopy/shapefiles/natural_earth/physical/ne_10m_coastline.shp"))
from paths import ROOT


def read_shp(path):
    data = open(path, "rb").read()
    pos, out = 100, []
    while pos < len(data):
        _num, length = struct.unpack(">ii", data[pos:pos + 8])
        rec = data[pos + 8:pos + 8 + 2 * length]
        pos += 8 + 2 * length
        if struct.unpack("<i", rec[:4])[0] not in (3, 5, 13, 15):
            continue
        n_parts, n_points = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_points]
        pts = np.frombuffer(rec, "<f8", 2 * n_points, 44 + 4 * n_parts).reshape(-1, 2)
        out += [pts[a:b] for a, b in zip(parts[:-1], parts[1:])]
    return out


def lines(half=45.0):
    out = []
    for p in read_shp(SHP):
        x, y = geo.to_xy(p[:, 0], p[:, 1])
        m = (np.abs(x) < half) & (np.abs(y) < half)
        if m.sum() < 2:
            continue
        # keep runs of consecutive inside points
        idx = np.flatnonzero(m)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) >= 2:
                out.append(np.c_[x[run], y[run]])
    return out


if __name__ == "__main__":
    L = lines()
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "data/coast.npz", *L)
    print(len(L), "polylines,", sum(len(l) for l in L), "points")

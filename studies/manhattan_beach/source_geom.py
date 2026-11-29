"""The mainshock's nodal planes from the moment tensors, and which one the aftershocks pick.

Moment tensor in USGS (r, theta, phi) = (up, south, east). Planes from the T and P
axes; strike/dip/rake in Aki & Richards convention.
"""
import json
from pathlib import Path
import numpy as np
import geo, catalog
from paths import ROOT



def mt_enu(pr):
    """(3, 3) moment tensor in (east, north, up) from USGS rtp components."""
    g = lambda k: float(pr["tensor-" + k])
    rr, tt, pp, rt, rp, tp = (g(k) for k in ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp"))
    # r = up, t = south = -north, p = east
    # M_ee = pp, M_nn = tt, M_uu = rr, M_en = -tp, M_eu = rp, M_nu = -rt
    return np.array([[pp, -tp, rp], [-tp, tt, -rt], [rp, -rt, rr]])


def sdr(normal, slip):
    """Strike, dip, rake (deg) of a plane with unit normal and unit slip (hanging wall motion), ENU."""
    n, s = np.asarray(normal, float), np.asarray(slip, float)
    if n[2] < 0:                       # upward normal: the hanging wall's side
        n, s = -n, -s
    dip = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
    # strike direction: horizontal, hanging wall to the right -> strike = azimuth of (n x up) ... use A&R
    strike_vec = np.cross([0, 0, 1.0], n)       # horizontal
    strike_vec /= np.linalg.norm(strike_vec)
    strike = np.degrees(np.arctan2(strike_vec[0], strike_vec[1])) % 360
    dip_vec = np.cross(n, strike_vec)           # down dip... sign below
    if dip_vec[2] > 0:
        dip_vec = -dip_vec
    rake = np.degrees(np.arctan2(-np.dot(s, dip_vec), np.dot(s, strike_vec)))
    return strike, dip, rake


def planes(M):
    w, V = np.linalg.eigh(M)
    P, B, T = V[:, 0], V[:, 1], V[:, 2]
    n1, s1 = (T + P) / np.sqrt(2), (T - P) / np.sqrt(2)
    return [(n1, s1), (s1, n1)], dict(T=T, P=P, B=B, eig=w)


def plane_normal(strike, dip):
    st, dp = np.radians(strike), np.radians(dip)
    # A&R: normal (hanging-wall side, up-ish) in ENU
    return np.array([np.cos(st) * np.sin(dp), -np.sin(st) * np.sin(dp), np.cos(dp)])


if __name__ == "__main__":
    ev = json.load(open(ROOT / "raw/usgs_event/event.geojson"))
    for x in ev["properties"]["products"]["moment-tensor"]:
        pr = x["properties"]
        M = mt_enu(pr)
        pl, ax = planes(M)
        m0 = np.sqrt(0.5 * np.sum(ax["eig"] ** 2))                # N m
        print(f"{x['source']:3s} w={x['preferredWeight']:3d} M0(eig)={m0:.3e} N m  Mw={2/3*np.log10(m0)-6.03:.2f}"
              f"  T plunge={np.degrees(np.arcsin(abs(ax['T'][2]))):.0f} P plunge={np.degrees(np.arcsin(abs(ax['P'][2]))):.0f}")
        for n, s in pl:
            print("     plane strike %6.1f dip %5.1f rake %7.1f" % sdr(n, s))
    a = catalog.events_csv()
    sel = np.hypot(a["x"], a["y"]) < 8
    X = np.c_[a["x"][sel], a["y"][sel], a["z"][sel]]
    c = X.mean(0)
    w, V = np.linalg.eigh(np.cov((X - c).T))
    nrm = V[:, 0] * np.sign(V[2, 0] or 1)
    print(f"aftershocks used {sel.sum()}  centroid {c.round(2)}  sd along axes {np.sqrt(w).round(2)} km")
    print("  best-fit plane: strike %.1f dip %.1f" % sdr(nrm, np.cross(nrm, [0, 0, 1]) / np.linalg.norm(np.cross(nrm, [0, 0, 1])))[:2])
    for x in ev["properties"]["products"]["moment-tensor"][:1]:
        pl, _ = planes(mt_enu(x["properties"]))
        for n, s in pl:
            st, dp, rk = sdr(n, s)
            ang = np.degrees(np.arccos(abs(np.dot(n, nrm))))
            # distance spread from each plane through the centroid
            d = (X - c) @ (n / np.linalg.norm(n))
            print(f"  CI plane {st:6.1f}/{dp:4.1f}: angle to aftershock plane {ang:5.1f} deg, rms distance {np.sqrt(np.mean(d**2)):.2f} km")

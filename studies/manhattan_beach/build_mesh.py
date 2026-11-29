"""The boundary-element mesh of the four-layer model and the mainshock's fault.

  python build_mesh.py <scale> <out.npz>      (scale 1 production; > 1 coarser)

Box: |x|, |y| <= HALF km, free surface z = 0 (flat: depths are below the local
ground or sea floor, as CVM-H is sampled), clamped walls and base at z = -DEPTH.
Surfaces S0 (top), S1..S3 (interfaces, ``quantize.py``), S4 (base); each is its
own graded triangulation of the square with the SAME boundary nodes, so the
wall strips between them close the regions exactly. Layers are kept at least
T_MIN thick; S2 (upper | lower crust), which the rupture crosses, is made flat
at its local mean within R_FLAT of the epicentre (blending back by R_BLEND),
so it meets the dipping fault plane on a straight line, which both the fault
and S2 are meshed along (shared vertices).

Fault: CI moment tensor (TMTS, reviewed) nodal plane 95.0 / 45.8 / 61.6 (the
one the aftershocks line up on), a Wells & Coppersmith (1994) reverse-fault
rectangle L x W centred on the CI hypocentre, slip tapered along strike and
dip (``mbem.cases.layered_box.slip_profile`` in both directions, sigma 0.3),
scaled so that sum(mu slip area) is the CI scalar moment. The part above S2 is
a fault of layer 2, the part below of layer 3.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tri2d
from taper import slip_profile, burgers

from paths import ROOT
HALF, DEPTH = 40.0, 40.0
T_MIN = 1.0                       # km, least layer thickness
R_FLAT, R_BLEND = 4.0, 8.0        # km, S2 flat inside, blended back by
H_WALL = 4.0                      # km, boundary node spacing and wall element size
# element size on a surface: A + G * (3-D distance beyond the rupture), capped
A, G, H_FAR = 0.2, 0.12, 3.5
THIN = 2.5                        # and at most THIN x the thinner adjacent layer
H_FAULT = 0.15

STRIKE, DIP, RAKE = 95.0, 45.8, 61.6
HYPO = np.array([0.0, 0.0, -12.82])
import os
if os.environ.get("LA_PLANE") == "2":           # the other nodal plane, for the sensitivity run
    STRIKE, DIP, RAKE = 312.9, 50.9, 116.1
M0 = 3.724e16                     # N m, CI TMTS scalar moment (Mw 5.01)
MW = 2.0 / 3.0 * np.log10(M0) - 6.033
L_KM = 10 ** (-2.42 + 0.58 * MW)  # W&C 1994 reverse, subsurface rupture length
W_KM = 10 ** (-1.61 + 0.41 * MW)  # and down-dip width
SIGMA = 0.3                       # slip-weighted stress drop 6.1 MPa (uniform slip: 5.0; sigma 1/6: 14)


def frame():
    st, dp = np.radians(STRIKE), np.radians(DIP)
    s = np.array([np.sin(st), np.cos(st), 0.0])               # strike
    h = np.array([np.cos(st), -np.sin(st), 0.0])              # dip direction, horizontal
    d = np.cos(dp) * h + np.array([0, 0, -np.sin(dp)])        # down dip
    n = np.sin(dp) * h + np.array([0, 0, np.cos(dp)])         # into the hanging wall (up)
    return s, d, n


def interface_maps(layers):
    L = np.load(layers)
    x, y, zi = L["x"], L["y"], L["z_interfaces"].copy()       # depths, positive down
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.hypot(X, Y)
    w = np.clip((R_BLEND - r) / (R_BLEND - R_FLAT), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    zc = float(zi[..., 1][r <= R_FLAT].mean())
    zi[..., 1] = w * zc + (1 - w) * zi[..., 1]
    zi[..., 0] = np.maximum(zi[..., 0], T_MIN)
    for k in (1, 2):
        zi[..., k] = np.maximum(zi[..., k], zi[..., k - 1] + T_MIN)
    zi[..., 2] = np.minimum(zi[..., 2], DEPTH - T_MIN)
    f = [RegularGridInterpolator((x, y), -zi[..., k], method="linear") for k in range(3)]
    th = np.diff(np.concatenate([np.zeros(zi.shape[:2] + (1,)), zi, np.full(zi.shape[:2] + (1,), DEPTH)], -1), axis=-1)
    thin = RegularGridInterpolator((x, y), th.min(-1) * 0 + th[..., 0], method="linear")
    thick = [RegularGridInterpolator((x, y), th[..., k], method="linear") for k in range(4)]
    return f, thick, zc, dict(mu=L["mu"], lam=L["lam"], rho=L["rho"], misfit=float(L["misfit"]))


def fault_panels(zc, scale):
    s, d, n = frame()
    eta_c = (HYPO[2] + zc) / np.sin(np.radians(DIP))         # where the plane is at depth zc
    hL, hW = 0.5 * L_KM, 0.5 * W_KM
    if not (-hW < eta_c < hW):
        raise RuntimeError("the interface does not cut the rupture")
    hf = H_FAULT * scale
    nl = max(2, int(np.ceil(2 * hL / hf)))
    xi = np.linspace(-hL, hL, nl + 1)

    def side(a, b):
        m = max(1, int(np.ceil(abs(b - a) / hf)))
        return np.linspace(a, b, m + 1)

    panels = {}
    for name, (e0, e1) in {"fault_up": (-hW, eta_c), "fault_lo": (eta_c, hW)}.items():
        # loop counter-clockwise in (xi, eta): bottom edge at e0? keep the cut line's nodes = xi
        de = side(e0, e1)
        loop = np.vstack([np.c_[xi, np.full_like(xi, e0)],
                          np.c_[np.full(len(de) - 2, hL), de[1:-1]],
                          np.c_[xi[::-1], np.full_like(xi, e1)],
                          np.c_[np.full(len(de) - 2, -hL), de[::-1][1:-1]]])
        v2, t, _ = tri2d.graded(loop, lambda p: np.full(len(p), hf))
        v3 = HYPO + v2[:, :1] * s + v2[:, 1:2] * d
        nrm = np.cross(v3[t[:, 1]] - v3[t[:, 0]], v3[t[:, 2]] - v3[t[:, 0]])
        flip = nrm @ n < 0
        t[flip] = t[flip][:, [0, 2, 1]]
        panels[name] = (v3, t, v2)
    line_xy = (HYPO + xi[:, None] * s + eta_c * d)[:, :2]
    return panels, line_xy, eta_c


def slip_field(panels, mus):
    """Burgers vectors (km) per triangle; the moment of both panels is M0."""
    s, d, n = frame()
    b_unit = burgers(1.0, RAKE, n, s)
    hL, hW = 0.5 * L_KM, 0.5 * W_KM
    prof, area, mu_e = {}, {}, {}
    for name, (v3, t, v2) in panels.items():
        c = v2[t].mean(axis=1)
        prof[name] = slip_profile((c[:, 0] + hL) / L_KM, SIGMA) * slip_profile((c[:, 1] + hW) / W_KM, SIGMA)
        p = v3[t]
        area[name] = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        mu_e[name] = mus[name]
    # M0 = sum mu[Pa] * slip[m] * area[m^2]; slip = s0 * prof
    denom = sum(mu_e[k] * 1e9 * np.sum(prof[k] * area[k] * 1e6) for k in panels)
    s0 = M0 / denom                                           # metres
    return {k: (s0 * prof[k] * 1e-3)[:, None] * b_unit[None, :] for k in panels}, s0, area


def surface(z_of, size, line_xy=None):
    """A graded triangulation of the box's square at z = z_of(x, y), boundary
    nodes every H_WALL; returns (v3, t, boundary node count)."""
    m = int(round(2 * HALF / H_WALL))
    e = np.linspace(-HALF, HALF, m + 1)[:-1]
    loop = np.vstack([np.c_[e, np.full(m, -HALF)], np.c_[np.full(m, HALF), e],
                      np.c_[-e, np.full(m, HALF)], np.c_[np.full(m, -HALF), -e]])
    v2, t, where = tri2d.graded(loop, size, inner=() if line_xy is None else (line_xy,))
    z = z_of(v2)
    v3 = np.c_[v2, z]
    nrm = np.cross(v3[t[:, 1]] - v3[t[:, 0]], v3[t[:, 2]] - v3[t[:, 0]])
    t[nrm[:, 2] < 0] = t[nrm[:, 2] < 0][:, [0, 2, 1]]          # normals up
    return v3, t, loop


def walls(loop, z_levels, scale):
    """Per layer, the strip of each side between its top and bottom levels
    (constant along the walls), wound outward. ``loop`` is the boundary ring."""
    out = []
    hw = H_WALL * scale
    nb = len(loop)
    for k in range(len(z_levels) - 1):
        zt, zb = z_levels[k], z_levels[k + 1]
        nz = max(1, int(np.ceil((zt - zb) / hw)))
        zs = np.linspace(zt, zb, nz + 1)
        V, T = [], []
        for i in range(nb):
            a, b = loop[i], loop[(i + 1) % nb]
            base = len(V)
            for z in zs:
                V += [[a[0], a[1], z], [b[0], b[1], z]]
            for j in range(nz):
                p, q = base + 2 * j, base + 2 * (j + 1)
                T += [[p, p + 1, q + 1], [p, q + 1, q]]
        V, T = np.array(V), np.array(T)
        c = V[T].mean(axis=1)
        nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        out_dir = c.copy(); out_dir[:, 2] = 0
        flip = np.einsum("ij,ij->i", nrm, out_dir) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
        out.append((V, T))
    return out


def build(scale=1.0, layers=ROOT / "data/layers.npz"):
    f, thick, zc, mats = interface_maps(layers)
    panels, line_xy, eta_c = fault_panels(zc, scale)
    pts = np.vstack([v[t].mean(axis=1) for v, t, _ in panels.values()])

    def dist_to_fault(p3):
        from scipy.spatial import cKDTree
        return cKDTree(pts).query(p3)[0]

    z_of = [lambda p: np.zeros(len(p))] + [lambda p, g=g: g(np.clip(p, -HALF, HALF)) for g in f] + \
           [lambda p: np.full(len(p), -DEPTH)]
    S = {}
    for k in range(5):
        def size(p, k=k):
            p3 = np.c_[p, z_of[k](p)]
            h = np.minimum(H_FAR, A + G * dist_to_fault(p3))
            adj = [thick[j](np.clip(p, -HALF, HALF)) for j in (k - 1, k) if 0 <= j <= 3]
            h = np.minimum(h, THIN * np.min(adj, axis=0))
            return scale * np.maximum(h, A)
        S[k] = surface(z_of[k], size, line_xy if k == 2 else None)
    loop = S[0][2]
    # the walls' levels: every surface is constant along the boundary
    lv = [float(S[k][0][0, 2]) for k in range(5)]
    for k in range(5):
        on = (np.abs(np.abs(S[k][0][:, 0]) - HALF) < 1e-9) | (np.abs(np.abs(S[k][0][:, 1]) - HALF) < 1e-9)
        if np.ptp(S[k][0][on, 2]) > 1e-6:
            raise RuntimeError(f"surface {k} is not level along the walls")
    W = walls(loop, lv, scale)
    mus = {"fault_up": float(mats["mu"][1]), "fault_lo": float(mats["mu"][2])}
    b, s0, area = slip_field(panels, mus)
    return dict(S=S, W=W, panels=panels, burgers=b, s0=s0, area=area, zc=zc, eta_c=eta_c, levels=lv,
                mats=mats, line_xy=line_xy)


if __name__ == "__main__":
    scale = float(sys.argv[1]); out = sys.argv[2]
    B = build(scale)
    arr = {}
    for k, (v, t, _) in B["S"].items():
        arr[f"S{k}_v"], arr[f"S{k}_t"] = v, t
    for k, (v, t) in enumerate(B["W"]):
        arr[f"W{k + 1}_v"], arr[f"W{k + 1}_t"] = v, t
    for k, (v, t, _) in B["panels"].items():
        arr[f"{k}_v"], arr[f"{k}_t"], arr[f"{k}_b"] = v, t, B["burgers"][k]
    meta = dict(scale=scale, zc=B["zc"], eta_c=B["eta_c"], levels=B["levels"], s0_m=B["s0"],
                L_km=L_KM, W_km=W_KM, Mw=MW, M0=M0, strike=STRIKE, dip=DIP, rake=RAKE, hypo=HYPO.tolist(),
                mu=B["mats"]["mu"].tolist(), lam=B["mats"]["lam"].tolist(), rho=B["mats"]["rho"].tolist(),
                misfit=B["mats"]["misfit"])
    arr["meta"] = json.dumps(meta)
    np.savez(out, **arr)
    ntri = {k: len(arr[k]) for k in arr if k.endswith("_t")}
    print(json.dumps(meta, indent=None))
    print("triangles:", ntri, " total", sum(ntri.values()))
    dof = 3 * len(arr["S0_t"]) + 6 * sum(len(arr[f"S{k}_t"]) for k in (1, 2, 3)) + 3 * len(arr["S4_t"]) \
        + 3 * sum(len(arr[f"W{k}_t"]) for k in (1, 2, 3, 4))
    print("unknowns:", dof)
    for k, (v, t, _) in B["S"].items():
        e, ang = tri2d.quality(v, t)
        print(f"  S{k}: {len(t)} triangles, edge {e.min():.2f}-{e.max():.2f} km, min angle {ang.min():.1f}")

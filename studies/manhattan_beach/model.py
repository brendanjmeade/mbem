"""The four-layer box as an mbem RegionModel (``build_mesh.py`` meshes).

Regions L1..L4 top down; patches: ``top`` (free), ``if1..if3`` (interfaces),
``base`` and ``wall1..wall4`` (clamped), faults ``fault_up`` (in L2) and
``fault_lo`` (in L3), prescribed slip. Every surface mesh is wound up and
every wall outward, so a region's orientation is +1 above it, -1 below.
"""
import json
import numpy as np
from mbem import ElasticMaterial, TriMesh
from mbem.model import BCType, Patch, Region, RegionModel

NAMES = ("L1", "L2", "L3", "L4")
FAULT_EPS_FACTOR = 0.07          # what "auto" gives one fault; here ONE width for both parts


def mesh(v, t):
    return TriMesh(vertices=np.ascontiguousarray(v, float), triangles=np.ascontiguousarray(t, np.int64))


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    M = {k[:-2]: (d[k], d[k[:-2] + "_t"]) for k in d.files if k.endswith("_v")}
    B = {k: d[k + "_b"] for k in ("fault_up", "fault_lo")}
    return M, B, meta


def region_model(path, materials=None, slip=True):
    """``materials``: four (mu, lam) in GPa, top down (default: the quantized ones)."""
    M, B, meta = load(path)
    mats = materials or list(zip(meta["mu"], meta["lam"]))
    P = {"top": Patch("top", mesh(*M["S0"]), BCType.FREE_TRACTION),
         "base": Patch("base", mesh(*M["S4"]), BCType.PRESCRIBED_DISPLACEMENT)}
    for k in (1, 2, 3):
        P[f"if{k}"] = Patch(f"if{k}", mesh(*M[f"S{k}"]), BCType.INTERFACE)
    for k in (1, 2, 3, 4):
        P[f"wall{k}"] = Patch(f"wall{k}", mesh(*M[f"W{k}"]), BCType.PRESCRIBED_DISPLACEMENT)
    F = {k: Patch(k, mesh(*M[k]), BCType.FAULT, value=(B[k] if slip else np.zeros_like(B[k])))
         for k in ("fault_up", "fault_lo")}
    lv = meta["levels"]
    probe = lambda k: np.array([39.0, 39.0, 0.5 * (lv[k] + lv[k + 1])])
    above = ["top", "if1", "if2", "if3"]
    below = ["if1", "if2", "if3", "base"]
    regions = []
    for k, name in enumerate(NAMES):
        pats = [P[above[k]], P[below[k]], P[f"wall{k + 1}"]]
        ori = {above[k]: 1, below[k]: -1, f"wall{k + 1}": 1}
        faults = [F["fault_up"]] if k == 1 else [F["fault_lo"]] if k == 2 else []
        regions.append(Region(name, ElasticMaterial(mu=float(mats[k][0]), lam=float(mats[k][1])), pats,
                              probe_point=probe(k), faults=faults, orientation_overrides=ori))
    model = RegionModel(regions)
    return model, P, F, meta


def eps_spec(P, F):
    """Boundary patches 'auto' (a tenth of each element); the two fault parts
    ONE width, FAULT_EPS_FACTOR of their smallest element, so one slip is
    smeared alike on both sides of the interface."""
    def edges(m):
        v = m.vertices[m.triangles]
        return np.stack([np.linalg.norm(v[:, (i + 1) % 3] - v[:, i], axis=1) for i in range(3)], 1)
    h = min(float(edges(f.mesh).mean(axis=1).min()) for f in F.values())
    eps = {k: "auto" for k in P}
    eps.update({k: FAULT_EPS_FACTOR * h for k in F})
    return eps

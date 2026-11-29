"""Scalar measures of a stress change (tension positive, any unit).

dcfs: Coulomb failure stress change on mainshock-parallel receivers, the
shear traction in the mainshock's slip direction plus MU_EFF times the normal
traction (unclamping positive). von_mises: sqrt(3 J2) of the change.
"""
import numpy as np
from taper import burgers
import build_mesh as bm

MU_EFF = 0.4


def receiver():
    s, d, n = bm.frame()
    r = burgers(1.0, bm.RAKE, n, s)
    return n, r / np.linalg.norm(r)


def dcfs(sig, mu_eff=MU_EFF):
    n, r = receiver()
    t = sig @ n
    return t @ r + mu_eff * (t @ n)


def shear_normal(sig):
    n, r = receiver()
    t = sig @ n
    return t @ r, t @ n


def von_mises(sig):
    tr = np.trace(sig, axis1=-2, axis2=-1)
    dev = sig - tr[..., None, None] / 3.0 * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", dev, dev))

"""The slip taper and the Burgers vector of a rake.

``slip_profile`` is mbem's ``cases.layered_box.slip_profile`` (branch
slab-region, not on main), copied so this study needs nothing beyond main:
a Gaussian of standard deviation ``sigma`` (in the fraction of the length)
about the middle, less its value at the two edges, over its mean, so the
slip is zero at both edges and the mean is the uniform slip's.
``burgers`` is ``cases.layered_box.burgers`` (on main too): the Burgers vector
b = u(+n) - u(-n) of slip at ``rake`` (Aki & Richards), +n the hanging wall.
"""
import math
import numpy as np


def slip_profile(fraction, sigma):
    f = np.asarray(fraction, float)
    if not sigma:
        return np.ones_like(f)
    edge = math.exp(-0.125 / sigma ** 2)
    mean = sigma * math.sqrt(2.0 * math.pi) * math.erf(0.5 / (math.sqrt(2.0) * sigma)) - edge
    bell = np.exp(-0.5 * ((f - 0.5) / sigma) ** 2)
    return np.maximum(bell - edge, 0.0) / mean


def burgers(slip_mag, rake, n_hat, s_hat):
    c, s = (round(float(f(np.deg2rad(rake))), 15) for f in (np.cos, np.sin))
    s_hat = np.asarray(s_hat, float)
    return slip_mag * (c * s_hat + s * np.cross(np.asarray(n_hat, float), s_hat))

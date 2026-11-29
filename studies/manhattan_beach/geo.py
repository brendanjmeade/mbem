"""Local Cartesian frame about the mainshock epicentre: x east, y north, z up, km.

A tangent-plane (equirectangular) map about (LON0, LAT0) with the WGS84 radii of
curvature there; within 50 km of the origin it differs from a conformal map by
less than 0.05 %, far below every other approximation in this model.
"""
import numpy as np

LON0, LAT0 = -118.45983, 33.85717          # CI origin of ci41581136
_A, _F = 6378.137, 1 / 298.257223563
_E2 = _F * (2 - _F)
_phi = np.radians(LAT0)
_N = _A / np.sqrt(1 - _E2 * np.sin(_phi) ** 2)          # prime vertical
_M = _A * (1 - _E2) / (1 - _E2 * np.sin(_phi) ** 2) ** 1.5   # meridian
KX = np.radians(1.0) * _N * np.cos(_phi)                 # km per degree east
KY = np.radians(1.0) * _M                                # km per degree north


def to_xy(lon, lat):
    return (np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY


def to_lonlat(x, y):
    return LON0 + np.asarray(x) / KX, LAT0 + np.asarray(y) / KY

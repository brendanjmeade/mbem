"""The uniform twin against cutde's exact half-space solution of the SAME
triangles and Burgers vectors (classical triangular dislocations, Nikkhoo &
Walter 2015): stress at the aftershocks, in MPa.

  python check_cutde.py <uniform run_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
from tde_reference import classical_tde_stress
import model as md, metrics as mt

run = Path(sys.argv[1])
rep = json.load(open(run / "report.json"))
mu, lam = rep["uniform"]
nu = lam / (2 * (lam + mu))
M, B, meta = md.load(rep["mesh"])
S = np.load(run / "stress_aftershocks.npz")
pts, sig = S["points"], S["sigma"] * 1e3                  # GPa -> MPa
ref = np.zeros_like(sig)
for k in ("fault_up", "fault_lo"):
    v, t = M[k]
    ref += classical_tde_stress(pts, v[t], B[k], mu, nu, halfspace=True) * 1e3
dist = np.min([np.min(np.linalg.norm(pts[:, None] - M[k][0][None], axis=2), axis=1) for k in ("fault_up", "fault_lo")], axis=0)
err = np.linalg.norm(sig - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
c_b, c_r = mt.dcfs(sig), mt.dcfs(ref)
v_b, v_r = mt.von_mises(sig), mt.von_mises(ref)
print(f"{len(pts)} aftershocks; |sigma_ref| median {np.median(np.linalg.norm(ref, axis=(1,2))):.3f} MPa")
print(f"relative tensor error: median {np.median(err):.4f}  p90 {np.percentile(err, 90):.4f}  max {err.max():.4f}")
print(f"dCFS sign agreement {np.mean(np.sign(c_b) == np.sign(c_r)):.3f};  rms dCFS diff {np.sqrt(np.mean((c_b-c_r)**2)):.4f} of rms {np.sqrt(np.mean(c_r**2)):.4f} MPa")
print(f"von Mises rms diff {np.sqrt(np.mean((v_b-v_r)**2)):.4f} of rms {np.sqrt(np.mean(v_r**2)):.4f} MPa")
w = np.argsort(err)[-5:]
for i in w:
    print(f"   worst: err {err[i]:.3f} at {pts[i].round(2)} dist to fault vertices {dist[i]:.2f} km  |ref| {np.linalg.norm(ref[i]):.3f}")

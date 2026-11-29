"""Assemble and solve the four-layer model (dense, direct LU, double precision).

  python solve.py <mesh.npz> <out_dir> [--uniform MU LAM]

``--uniform`` gives all four layers one material: the twin that cutde's exact
half-space solution checks. Writes ``solution.npz`` (every slot) and
``report.json``.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from mbem.backends.dense import AssembledDense
from mbem.model import generate_system
import model as md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--uniform", nargs=2, type=float)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mats = [tuple(a.uniform)] * 4 if a.uniform else None
    t0 = time.time()
    model, P, F, meta = md.region_model(a.mesh, mats)
    model.validate()
    eps = md.eps_spec(P, F)
    system = generate_system(model)
    asm = AssembledDense(system, eps, "direct", jump="calibrated")
    t1 = time.time()
    sol = asm.solve()
    t2 = time.time()
    np.savez(out / "solution.npz", **{k: np.asarray(v) for k, v in sol.items()})
    rep = dict(mesh=str(Path(a.mesh).resolve()), uniform=a.uniform, n=int(asm.A.shape[0]),
               assemble_s=t1 - t0, solve_s=t2 - t1, cond=float(asm.report.cond_estimate),
               eps_fault=float(eps["fault_up"]), materials=[(r.material.mu, r.material.lam) for r in model.regions],
               meta=meta)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("n", "assemble_s", "solve_s", "cond", "eps_fault", "materials")}))


if __name__ == "__main__":
    main()

"""Where this study keeps what it downloads and makes: ``runs/manhattan_beach/``
of the repository (gitignored; ``MB_ROOT`` overrides it). Inside: ``raw/``
(downloads as fetched, data only), ``build/`` (CVM-H built from its archive),
``data/``, ``mesh/``, ``out/`` (one folder per run) and ``figs/``."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MB_ROOT", Path(__file__).resolve().parents[2] / "runs" / "manhattan_beach"))

# Which nodal plane is the rupture (and the receivers): "a", 95/46/62, the one the
# aftershocks line up on, or "b", 313/51/116, with LA_PLANE=2 set from
# build_mesh.py on. Plane b's meshes and its homogeneous half-space are named apart.
PLANE = "b" if os.environ.get("LA_PLANE") == "2" else "a"


def mesh_path(scale="1"):
    return ROOT / "mesh" / (f"la_plane2_s{scale}.npz" if PLANE == "b" else f"la_s{scale}.npz")


def homog_dir():
    return ROOT / "out" / ("homog_plane2" if PLANE == "b" else "homog")

"""Where this study keeps what it downloads and makes: ``runs/manhattan_beach/``
of the repository (gitignored; ``MB_ROOT`` overrides it). Inside: ``raw/``
(downloads as fetched, data only), ``build/`` (CVM-H built from its archive),
``data/``, ``mesh/``, ``out/`` (one folder per run) and ``figs/``."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MB_ROOT", Path(__file__).resolve().parents[2] / "runs" / "manhattan_beach"))

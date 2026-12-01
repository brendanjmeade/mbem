"""Every download this study reads, into ROOT/raw (``paths``), each source in a
folder of its own; nothing downloaded is executed except CVM-H's own build.

  python fetch.py usgs     the event record, and every ComCat event within 50 km
                           of the epicentre since the mainshock, as CSV (with the
                           catalogue's location errors), file named by fetch time
  python fetch.py cvmh     CVM-H 15.1.1: the archive UCVM's setup list names
                           (md5-checked) and its 23 data files (1.5 GB) from SCEC's
                           server, then built standalone into ROOT/build (gcc and
                           autotools; its own unit tests may not compile and are
                           not needed: ``src/vx_lite`` is what is used)
  python fetch.py cfm      SCEC's Community Fault Model 7.0, the archive on Zenodo
                           (120 MB, md5-checked), kept zipped: cfm.py reads it

Then, from this folder:
  python cvm_grid.py 60 1 $ROOT/data/cvm_60km_1km.npz
  python quantize.py
  python build_mesh.py 1 $ROOT/mesh/la_s1.npz
  python solve.py $ROOT/mesh/la_s1.npz $ROOT/out/v1_s1
  python solve.py $ROOT/mesh/la_s1.npz $ROOT/out/uniform_s1 --uniform 30 30
  python field.py $ROOT/out/uniform_s1 aftershocks; python check_cutde.py $ROOT/out/uniform_s1
  python field.py $ROOT/out/v1_s1 aftershocks; python field.py $ROOT/out/v1_s1 grid
  python homog.py aftershocks; python homog.py grid
  python analysis.py $ROOT/out/v1_s1 --homog $ROOT/out/homog --splits
  python coast.py
  python fig_earth.py; python fig_field.py $ROOT/out/v1_s1 f.png --homog $ROOT/out/homog
  python fig_roc.py $ROOT/out/v1_s1 $ROOT/out/homog r.png
  python web.py $ROOT/out/v1_s1 $ROOT/out/homog ../../website/public/data/mb/a
  python cfm.py ../../website/public/data/mb/cfm
That is plane A (the faults are the same for both). ``LA_PLANE=2`` set before ``build_mesh.py`` and every later
step makes plane B the rupture and the receivers (meshes la_plane2_*, runs
out/plane2_s1 and out/homog_plane2, the viewer's data in data/mb/b).
"""
import datetime as dt
import hashlib
import subprocess
import sys
import urllib.request
from paths import ROOT

FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
EPI = dict(latitude=33.85717, longitude=-118.45983)
T0 = "2026-11-28T17:30:29"
SCEC = "https://g-3a9041.a78b8.36fe.data.globus.org/ucvm"
CVMH_TAR, CVMH_MD5 = SCEC + "/v26_10/model/cvmh.tar.gz", "48a22701a864b85c788dfdc7f72e69b5"
CVMH_DATA = ["base@@", "BASE.gts", "BATO.gts", "CVM_CM_TAG@@", "CVM_CM.vo", "CVM_CM_VP@@", "CVM_CM_VS@@",
             "CVM_HR_TAG@@", "CVM_HR.vo", "CVM_HR_VP@@", "CVM_HR_VS@@", "CVM_LR.vo", "CVMSM_flags@@",
             "CVMSM_tag66@@", "CVMSM_vp66@@", "CVMSM_vs66@@", "cvm_vs30_wills.hdr", "cvm_vs30_wills.mdl",
             "interfaces.vo", "model_top@@", "moho@@", "MOHO.gts", "topo_dem@@"]
CFM_ZIP = "https://zenodo.org/records/13685611/files/CFM7.0_release_2024.zip?download=1"
CFM_MD5 = "861ce170dec50e681b9b164d7cc0d1e5"                 # as Zenodo lists it


def get(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, open(path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print(f"{path.stat().st_size:>12,d}  {path}")


def usgs():
    get(f"{FDSN}?eventid=ci41581136&format=geojson", ROOT / "raw/usgs_event/event.geojson")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M")
    q = f"{FDSN}?format=csv&starttime={T0}&latitude={EPI['latitude']}&longitude={EPI['longitude']}&maxradiuskm=50&orderby=time-asc"
    get(q, ROOT / f"raw/usgs_aftershocks/aftershocks_r50km_{stamp}.csv")


def cvmh():
    tar = ROOT / "raw/cvmh/cvmh.tar.gz"
    if not tar.exists():
        get(CVMH_TAR, tar)
    if hashlib.md5(tar.read_bytes()).hexdigest() != CVMH_MD5:
        sys.exit("cvmh.tar.gz: checksum differs from UCVM's setup list")
    for f in CVMH_DATA:
        if not (ROOT / "raw/cvmh/data" / f).exists():
            get(f"{SCEC}/models/CVMH/cvmh/{f}", ROOT / "raw/cvmh/data" / f)
    build = ROOT / "build"
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "xzf", str(tar), "-C", str(build)], check=True)
    src = build / "cvmh"
    for cmd in (["libtoolize"], ["aclocal", "-I", "m4"], ["autoconf"], ["automake", "--add-missing", "-f"],
                ["./configure", f"--prefix={build / 'cvmh-install'}"], ["make", "-k", "-j8"]):
        subprocess.run(cmd, cwd=src, check=cmd[0] != "make", stdout=subprocess.DEVNULL)
    if not (src / "src/vx_lite").exists():
        sys.exit("CVM-H did not build src/vx_lite")
    print("built", src / "src/vx_lite")


def cfm():
    z = ROOT / "raw/cfm/CFM7.0_release_2024.zip"
    if not z.exists():
        get(CFM_ZIP, z)
    if hashlib.md5(z.read_bytes()).hexdigest() != CFM_MD5:
        sys.exit("CFM7.0_release_2024.zip: checksum differs from Zenodo's")


if __name__ == "__main__":
    {"usgs": usgs, "cvmh": cvmh, "cfm": cfm}[sys.argv[1]]()

"""Parse the USGS GeoJSON downloads (python -I; data only) into arrays."""
import json, datetime as dt
from pathlib import Path
import numpy as np
import geo

from paths import ROOT
T0 = dt.datetime(2026, 11, 28, 17, 30, 29, 730000, tzinfo=dt.UTC)


def events(path):
    d = json.load(open(path))
    rows = []
    for e in d["features"]:
        p = e["properties"]
        lon, lat, z = e["geometry"]["coordinates"]
        t = dt.datetime.fromtimestamp(p["time"] / 1000, dt.UTC)
        rows.append(dict(id=e["id"], t_h=(t - T0).total_seconds() / 3600, time=t.isoformat(),
                         mag=p["mag"], magtype=p["magType"], lon=lon, lat=lat, depth=z,
                         status=p["status"], fm="focal-mechanism" in (p.get("types") or "")))
    return rows


def as_arrays(rows):
    x, y = geo.to_xy([r["lon"] for r in rows], [r["lat"] for r in rows])
    z = -np.array([r["depth"] for r in rows])
    return dict(x=x, y=y, z=z, mag=np.array([r["mag"] for r in rows]),
                t_h=np.array([r["t_h"] for r in rows]), id=np.array([r["id"] for r in rows]))


def latest_csv():
    fs = sorted((ROOT / "raw/usgs_aftershocks").glob("aftershocks_r50km_*.csv"))
    return fs[-1]


def events_csv(path=None):
    """Arrays of every event after the mainshock in a ComCat CSV, with the
    catalogue's own location errors (km)."""
    import csv
    path = path or latest_csv()
    rows = list(csv.DictReader(open(path)))
    out = dict(id=[], t_h=[], mag=[], lon=[], lat=[], depth=[], herr=[], derr=[], status=[], time=[])
    for r in rows:
        t = dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
        th = (t - T0).total_seconds() / 3600
        if r["id"] == "ci41581136" or th <= 0:
            continue
        out["id"].append(r["id"]); out["t_h"].append(th); out["time"].append(r["time"])
        out["mag"].append(float(r["mag"])); out["lon"].append(float(r["longitude"])); out["lat"].append(float(r["latitude"]))
        out["depth"].append(float(r["depth"]))
        out["herr"].append(float(r["horizontalError"] or "nan")); out["derr"].append(float(r["depthError"] or "nan"))
        out["status"].append(r["status"])
    a = {k: np.array(v) for k, v in out.items()}
    a["x"], a["y"] = geo.to_xy(a["lon"], a["lat"])
    a["z"] = -a["depth"]
    a["source"] = str(Path(path).name)
    return a

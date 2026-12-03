"""Download the datasets from their original sources and write one prepared table each.

    python data.py motor        # ~1.3 GB, BeyondArena container on Hugging Face
    python data.py hot          # Hill of Towie 10-min SCADA, 11 yearly zips, 15.7 GB (Zenodo)
    python data.py ncmapss      # N-CMAPSS DS01 + DS02 (NASA), 5.3 GB streamed out of a 15.8 GB zip
    python data.py hot --years 2023      # one year, for a quick test

Everything lives under $DATA_DIR (default ./data): raw downloads in raw/, prepared tables in
prepared/. On the cluster DATA_DIR is the PVC.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HOT_RECORD = "https://zenodo.org/api/records/22662930"  # Hill of Towie open dataset v2.1.0, CC BY 4.0
HOT_YEARS = list(range(2016, 2027))
HOT_STATION_OFFSET = 2304509  # StationId = turbine number + 2304509 (data dictionary)

# 10-minute means read from the monthly SCADA tables (field definitions:
# Hill_of_Towie_turbine_fields_description.csv and the data dictionary).
HOT_COLUMNS = {
    "tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_AcWindSp_stddev", "wtc_AcWindSp_min", "wtc_AcWindSp_max",
                     "wtc_GenRpm_mean", "wtc_PitcPosA_mean", "wtc_NacelPos_mean",
                     "wtc_PowerRef_endvalue"],  # active-power setpoint: < 2300 kW means curtailed
    "tblSCTurGrid": ["wtc_ActPower_mean", "wtc_ReactPwr_mean"],
    "tblSCTurTemp": ["wtc_AmbieTmp_mean", "wtc_NacelTmp_mean", "wtc_GeOilTmp_mean", "wtc_HSGenTmp_mean",
                     "wtc_MainBTmp_mean"],
    "tblSCTurFlag": ["wtc_ScInOper_timeon", "wtc_ScReToOp_timeon", "wtc_ScTurSto_timeon"],
}
KEY = ["TimeStamp", "StationId"]


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data")).resolve()


def download(url: str, dest: Path, md5: str | None = None) -> Path:
    """Stream ``url`` to ``dest`` (skipped if present with the right checksum); crash on mismatch."""
    if dest.exists() and (md5 is None or _md5(dest) == md5):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0, done = time.time(), 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
                done += len(chunk)
                if done % (1 << 28) < (1 << 22):  # every ~256 MB
                    print(f"  {dest.name}: {done / 1e9:.2f}/{total / 1e9:.2f} GB ({time.time() - t0:.0f}s)", flush=True)
    if md5 is not None and _md5(tmp) != md5:
        raise ValueError(f"{dest.name}: md5 mismatch after download")
    tmp.rename(dest)
    return dest


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_motor() -> Path:
    """Electric motor temperature (Kirchgaessner et al.), as the BeyondArena container ships it: 1.3M rows,
    110 features (12 raw signals plus exponentially weighted means/stds), target permanent-magnet
    temperature, and the container's split grouped by measurement profile (969k train / 327k test)."""
    from data_foundry.collections import BEYOND_ARENA

    out = data_dir() / "prepared" / "motor.parquet"
    if out.exists():
        print(f"motor: {out} exists, skipped (delete it to rebuild)", flush=True)
        return out
    c = BEYOND_ARENA.get_dataset("electric_motor_temperature_prediction", cache_dir=data_dir() / "raw" / "datafoundry")
    df = c.dataset.copy()
    train_idx, test_idx = c.experiment_metadata.splits[0][0]  # repeat 0, fold 0 (the container has one)
    split = pd.Series("train", index=df.index)
    split.iloc[list(test_idx)] = "test"
    if len(train_idx) + len(test_idx) != len(df):
        raise ValueError("motor: container split does not cover every row")
    df["split"] = split.to_numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"motor: {df.shape} -> {out}", flush=True)
    return out


def prepare_hot(years: list[int]) -> Path:
    """Hill of Towie (RES on behalf of TRIG, CC BY 4.0): one row per turbine and 10-minute interval,
    the HOT_COLUMNS means joined on (TimeStamp, StationId); one parquet file per year. Years already
    prepared are skipped (delete prepared/hot to rebuild)."""
    out_dir = data_dir() / "prepared" / "hot"
    todo = [y for y in years if not (out_dir / f"{y}.parquet").exists()]
    print(f"hot: {len(years) - len(todo)} of {len(years)} years already prepared", flush=True)
    if not todo:
        return out_dir
    record = requests.get(HOT_RECORD, timeout=60).json()
    files = {f["key"]: f for f in record["files"]}
    raw = data_dir() / "raw" / "hill_of_towie"
    meta = ["Hill_of_Towie_AeroUp_install_dates.csv", "Hill_of_Towie_turbine_metadata.csv",
            "Hill_of_Towie_data_dictionary.md", "README.md"]
    for name in meta:
        download(files[name]["links"]["self"], raw / name, files[name]["checksum"].removeprefix("md5:"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, year in enumerate(todo, 1):
        f = files[f"{year}.zip"]
        zpath = download(f["links"]["self"], raw / f"{year}.zip", f["checksum"].removeprefix("md5:"))
        df = _hot_year(zpath, year)
        df.to_parquet(out_dir / f"{year}.parquet", index=False)
        print(f"[{i}/{len(todo)}] hot {year}: {len(df):,} rows ({time.time() - t0:.0f}s)", flush=True)
    return out_dir


def _hot_year(zpath: Path, year: int) -> pd.DataFrame:
    z = zipfile.ZipFile(zpath)
    months = sorted({n.rsplit("_", 2)[1] + "_" + n.rsplit("_", 2)[2][:2] for n in z.namelist()
                     if n.startswith("tblSCTurbine_")})
    df = None
    for table, cols in HOT_COLUMNS.items():
        parts = []
        for ym in months:
            name = f"{table}_{ym}.csv"
            have = pd.read_csv(z.open(name), nrows=0).columns
            t = pd.read_csv(z.open(name), usecols=[c for c in KEY + cols if c in have], low_memory=False)
            for c in cols:  # columns absent in a month (schema changes) stay as NaN
                if c not in t:
                    t[c] = float("nan")
            # some rows write midnight as a bare date ("2017-07-01")
            t["TimeStamp"] = pd.to_datetime(t["TimeStamp"], format="ISO8601")
            parts.append(t)
        # Each monthly file repeats the interval that ends at 00:00 on the 1st of the next month, with the
        # same values: drop exact copies per table before joining the tables (a table may lack the
        # boundary row in one of the two files, so joined rows would differ).
        t = pd.concat(parts, ignore_index=True).drop_duplicates()
        if t.duplicated(KEY).any():
            raise ValueError(f"{year} {table}: conflicting duplicate (TimeStamp, StationId) rows")
        df = t if df is None else df.merge(t, on=KEY, how="outer")
    # keep intervals that start in this year (TimeStamp is the end of the interval)
    df = df[(df["TimeStamp"] - pd.Timedelta(minutes=10)).dt.year == year]
    df["turbine"] = (df.pop("StationId") - HOT_STATION_OFFSET).astype(int)
    if not df["turbine"].between(1, 21).all():
        raise ValueError(f"{year}: StationId outside T01-T21")
    if df.duplicated(["TimeStamp", "turbine"]).any():
        raise ValueError(f"{year}: duplicate (TimeStamp, turbine) rows")
    return df.sort_values(["TimeStamp", "turbine"], ignore_index=True)


# N-CMAPSS (Arias Chao et al. 2021, Data 6(1):5, doi:10.3390/data6010005), CC0 1.0: NASA ships all
# eight subsets as data_set.zip inside one 15.8 GB zip. We use DS01 and DS02, the first two members of
# the stream, so the download stops after DS02 (about 3 GB transferred).
NCMAPSS_URL = "https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip"
NCMAPSS_FILES = {"ds01": "N-CMAPSS_DS01-005.h5", "ds02": "N-CMAPSS_DS02-006.h5"}


class _HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests (for zipfile)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=60).headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        b[: len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def _ncmapss_h5() -> Path:
    """Stream the outer zip's data_set.zip and save the members in NCMAPSS_FILES, walking the local
    file headers and stopping after the last one needed; each member is CRC-checked."""
    folder = data_dir() / "raw" / "ncmapss"
    if all((folder / n).exists() for n in NCMAPSS_FILES.values()):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(io.BufferedReader(_HttpFile(NCMAPSS_URL), 1 << 24))
    f = outer.open("17. Turbofan Engine Degradation Simulation Data Set 2/data_set.zip")
    todo, t0 = {f"data_set/{n}" for n in NCMAPSS_FILES.values()}, time.time()
    while todo:
        sig, _, flag, method, _, _, crc, csize, usize, nlen, xlen = struct.unpack("<IHHHHHIIIHH", f.read(30))
        if sig != 0x04034B50 or flag & 8:  # end of entries, or sizes only after the data
            raise ValueError(f"not found in the stream: {sorted(todo)}")
        name, extra = f.read(nlen).decode(), f.read(xlen)
        i = 0
        while i < len(extra):  # ZIP64 sizes
            hid, hlen = struct.unpack("<HH", extra[i : i + 4])
            if hid == 1:
                usize, csize = struct.unpack("<QQ", extra[i + 4 : i + 20])
            i += 4 + hlen
        print(f"  ncmapss: {name} ({csize / 1e9:.2f} GB, {time.time() - t0:.0f}s)", flush=True)
        dest = folder / Path(name).name
        keep = name in todo and not dest.exists()
        tmp, dec, left, got = dest.with_suffix(".part"), zlib.decompressobj(-15), csize, 0
        with open(tmp, "wb") if keep else contextlib.nullcontext() as out:
            while left:
                b = f.read(min(left, 1 << 24))
                left -= len(b)
                if keep:
                    u = dec.decompress(b) if method == 8 else b
                    got = zlib.crc32(u, got)
                    out.write(u)
        if keep:
            if got != crc or tmp.stat().st_size != usize:
                raise ValueError(f"{name}: CRC or size mismatch after download")
            tmp.rename(dest)
        todo.discard(name)
    return folder


def prepare_ncmapss() -> None:
    """One table per subset, one row per second of flight: 4 flight conditions, 14 sensors, unit,
    cycle, flight class, health state and RUL, with the shipped split (development and test units)."""
    outs = {k: data_dir() / "prepared" / f"ncmapss_{k}.parquet" for k in NCMAPSS_FILES}
    if all(o.exists() for o in outs.values()):
        print(f"ncmapss: {', '.join(o.name for o in outs.values())} exist, skipped (delete to rebuild)", flush=True)
        return
    import h5py

    folder = _ncmapss_h5()
    for k, out in outs.items():
        if out.exists():
            continue
        parts = []
        with h5py.File(folder / NCMAPSS_FILES[k]) as h:
            names = {g: [v.decode() for v in h[f"{g}_var"][:]] for g in ("W", "X_s", "A")}
            for split in ("dev", "test"):
                d = pd.DataFrame(np.hstack([h[f"{g}_{split}"][:] for g in names]),
                                 columns=[c for v in names.values() for c in v])
                d["RUL"], d["split"] = h[f"Y_{split}"][:, 0], split
                parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        for c in ("unit", "cycle", "Fc", "hs"):
            df[c] = df[c].astype(int)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        units = {s: sorted(g["unit"].unique().tolist()) for s, g in df.groupby("split")}
        print(f"ncmapss {k}: {df['split'].value_counts().to_dict()} rows, units {units} -> {out}", flush=True)


HIGGS_URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"
HIGGS_COLUMNS = (["signal", "lepton_pt", "lepton_eta", "lepton_phi", "met", "met_phi"]
                 + [f"jet{j}_{v}" for j in range(1, 5) for v in ("pt", "eta", "phi", "btag")]
                 + ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"])


def prepare_higgs() -> Path:
    """HIGGS (Baldi, Sadowski, Whiteson 2014, UCI 280, CC BY 4.0): 11M simulated collision events, signal
    (Higgs production) vs background, 21 low-level and 7 derived features. The last 500,000 rows are the
    authors' test set (UCI page); the 10.5M before them train."""
    out = data_dir() / "prepared" / "higgs.parquet"
    if out.exists():
        print(f"higgs: {out} exists, skipped (delete it to rebuild)", flush=True)
        return out

    z = zipfile.ZipFile(download(HIGGS_URL, data_dir() / "raw" / "higgs" / "higgs.zip"))
    name = next(n for n in z.namelist() if n.startswith("HIGGS"))
    src = gzip.open(z.open(name)) if name.endswith(".gz") else z.open(name)
    df = pd.read_csv(src, header=None, names=HIGGS_COLUMNS, dtype=np.float32, engine="c")
    if len(df) != 11_000_000:
        raise ValueError(f"higgs: {len(df):,} rows, expected 11,000,000")
    df["signal"] = df["signal"].astype(int)
    df["split"] = np.where(np.arange(len(df)) >= len(df) - 500_000, "test", "train")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"higgs: {df.shape}, signal share {df['signal'].mean():.3f} -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=["motor", "hot", "ncmapss", "higgs"])
    ap.add_argument("--years", type=int, nargs="*", default=HOT_YEARS)
    args = ap.parse_args()
    if args.dataset == "motor":
        prepare_motor()
    elif args.dataset == "hot":
        prepare_hot(args.years)
    elif args.dataset == "ncmapss":
        prepare_ncmapss()
    else:
        prepare_higgs()


if __name__ == "__main__":
    main()

"""Download and load FD001, and build the remaining-useful-life (RUL) target."""
import hashlib
import http.client
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
RAW = Path(__file__).parents[1] / "data" / "raw"
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + SENSORS


def _download(attempts=12):
    """NASA's server often drops connections, so give up on each quickly and retry."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(URL, timeout=10) as response:
                return response.read()
        except (OSError, http.client.IncompleteRead):
            if attempt == attempts:
                raise


def archive():
    """NASA's zip, saved on first use: FD002 and FD003 are read from it."""
    path = RAW / "CMAPSSData.zip"
    raw = path.read_bytes() if path.exists() else _download()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("CMAPSSData.zip does not match the expected checksum")
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")  # an interrupted write must not look finished
        partial.write_bytes(raw)
        partial.replace(path)
    return raw


def fetch():
    if all((RAW / name).exists() for name in FILES):
        return
    with zipfile.ZipFile(io.BytesIO(archive())) as zipped:
        for name in FILES:
            zipped.extract(name, RAW)


def _read(name, columns, rows):
    df = pd.read_csv(RAW / name, sep=r"\s+", header=None, names=columns)
    if len(df) != rows:
        raise ValueError(f"{name}: expected {rows} rows, found {len(df)}")
    return df


def add_rul(df):
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    return df.assign(RUL=last_cycle - df["cycle"])


def load_train():
    return add_rul(_read("train_FD001.txt", COLUMNS, 20631))


def load_test():
    """Test histories without a target, and the true RUL after each engine's last cycle."""
    truth = _read("RUL_FD001.txt", ["RUL"], 100)["RUL"]
    truth.index = pd.RangeIndex(1, 101, name="unit")
    return _read("test_FD001.txt", COLUMNS, 13096), truth

"""Save the few columns we need, one small Parquet file per day: `python -m drives.extract Q1_2025`.

Safe to interrupt: finished days are skipped on the next run.
"""
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from drives.source import Quarter

DATA = Path(__file__).parents[1] / "data" / "drives"
MODELS = ["TOSHIBA MG07ACA14TA", "HGST HUH721212ALN604", "ST12000NM0008"]
# Error counts, wear and temperature. Raw values, plus Seagate's packed ones in normalized form.
SMART = [f"smart_{n}_raw" for n in (2, 3, 5, 8, 9, 10, 12, 187, 188, 192, 193, 194, 196, 197, 198,
                                    199, 220, 222, 226, 240, 241, 242)]
SMART += ["smart_1_normalized", "smart_7_normalized"]
KEYS = {"date": pa.date32(), "serial_number": pa.string(), "model": pa.string(),
        "failure": pa.int8()}
WORKERS = 3
MIN_FREE_BYTES = 5 * 10**9


def read_day(file):
    """One day's rows for our models. A SMART column the day doesn't have is filled with nulls."""
    wanted = KEYS | dict.fromkeys(SMART, pa.float64())
    table = csv.read_csv(file, convert_options=csv.ConvertOptions(
        column_types=wanted, include_columns=list(wanted), include_missing_columns=True))
    absent = [name for name in KEYS if table[name].null_count]
    if absent:
        raise ValueError(f"missing values in {absent}")
    table = table.filter(pc.is_in(table["model"], pa.array(MODELS)))
    for name in SMART:
        table = table.set_column(table.schema.get_field_index(name), name,
                                 pc.cast(table[name], pa.int64()))
    return table.sort_by([("model", "ascending"), ("serial_number", "ascending")])


def save_day(quarter, day):
    if shutil.disk_usage(DATA).free < MIN_FREE_BYTES:
        raise OSError("less than 5 GB of disk is free")
    path = DATA / f"{day}.parquet"
    partial = path.with_suffix(".partial")
    pq.write_table(read_day(quarter.open(day)), partial, compression="zstd", compression_level=9)
    partial.rename(path)


def _work(name, days):
    quarter = Quarter(name)
    for day in days:
        save_day(quarter, day)


def extract(name, limit=None):
    DATA.mkdir(parents=True, exist_ok=True)
    days = [d for d in Quarter(name).days if not (DATA / f"{d}.parquet").exists()][:limit]
    with ProcessPoolExecutor(WORKERS) as pool:
        for job in [pool.submit(_work, name, days[i::WORKERS]) for i in range(WORKERS)]:
            job.result()


if __name__ == "__main__":
    extract(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)

"""Convert the manual TEFAS CSV export (data/raw/TEFAS/*.csv) into parquet (data/processed/tefas/).

The CSVs are user-supplied and gitignored. Only aggregates derived from them go to data/demo/.
Usage: python scripts/build_tefas.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb

from crisislab.config import load_settings

FILES = ["fund_snapshots", "fund_prices", "asset_allocations", "fund_details", "funds",
         "fund_returns", "category_returns", "benchmark_returns"]


def main() -> None:
    s = load_settings()
    src = s.path("raw_dir") / "TEFAS"
    dst = s.path("processed_dir") / "tefas"
    dst.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for name in FILES:
        f = src / f"{name}.csv"
        if not f.exists():
            print(f"missing {f}")
            continue
        out = dst / f"{name}.parquet"
        con.execute(f"COPY (SELECT * FROM read_csv_auto('{f.as_posix()}', sample_size=-1)) "
                    f"TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        n = con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]
        print(f"{name:20s} {n:>10,} rows -> {out.relative_to(ROOT)}  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

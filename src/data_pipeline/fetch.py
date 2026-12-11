"""Download raw price data, save it untouched, then clean it and save Parquet.

Usage (from the repo root, with PJM_API_KEY and/or EIA_API_KEY set):

    python -m src.data_pipeline.fetch --start 2025-09-18 --end 2026-09-18
    python -m src.data_pipeline.fetch --start 2025-09-18 --end 2026-09-18 --source pjm
"""

import argparse
from datetime import date
from pathlib import Path

from src.data_pipeline.cleaning import clean_henry_hub, clean_pjm_lmp_data
from src.data_pipeline.eia_api import fetch_henry_hub
from src.data_pipeline.pjm_api import fetch_da_lmps
from src.data_pipeline.storage import save_processed

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def run(
    start: date,
    end: date,
    sources=("pjm", "eia"),
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    pjm_fetch=fetch_da_lmps,
    eia_fetch=fetch_henry_hub,
) -> dict:
    """Fetch, save raw CSV, clean, and save Parquet for each source. Returns output paths."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    span = f"{start:%Y-%m-%d}_to_{end:%Y-%m-%d}"
    outputs = {}

    if "pjm" in sources:
        name = f"pjm_western_hub_da_{span}"
        raw = pjm_fetch(start, end)
        raw_path = raw_dir / f"{name}.csv"
        raw.to_csv(raw_path, index=False)
        processed_path = Path(processed_dir) / f"{name}.parquet"
        save_processed(clean_pjm_lmp_data(raw), str(processed_path))
        outputs["pjm"] = (raw_path, processed_path)

    if "eia" in sources:
        name = f"henry_hub_daily_{span}"
        raw = eia_fetch(start, end)
        raw_path = raw_dir / f"{name}.csv"
        raw.to_csv(raw_path, index=False)
        processed_path = Path(processed_dir) / f"{name}.parquet"
        save_processed(clean_henry_hub(raw), str(processed_path))
        outputs["eia"] = (raw_path, processed_path)

    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and process price data.")
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument(
        "--source", choices=["pjm", "eia", "all"], default="all",
        help="Which data to fetch (default: all)",
    )
    args = parser.parse_args(argv)

    sources = ("pjm", "eia") if args.source == "all" else (args.source,)
    outputs = run(args.start, args.end, sources=sources)

    for source, (raw_path, processed_path) in outputs.items():
        print(f"{source}: raw -> {raw_path}, processed -> {processed_path}")


if __name__ == "__main__":
    main()

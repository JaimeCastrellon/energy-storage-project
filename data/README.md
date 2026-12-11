# Data

This folder is intentionally empty in git (see `.gitignore` — only `.gitkeep`
placeholder files are tracked). Historical price data is:

- too large to sensibly store in a git repo
- freely re-downloadable from EIA/PJM, so there's no need to version it here

## Structure

- `raw/` — data exactly as pulled from source APIs, never modified by hand
- `processed/` — cleaned, aligned, analysis-ready data (Parquet format)

## To populate

1. Get free API keys:
   - **PJM Data Miner 2**: create an account at apiportal.pjm.com and copy your
     subscription key.
   - **EIA**: register at https://www.eia.gov/opendata/ — the key is emailed to you.
2. Export them in your shell (never commit them):
   ```bash
   export PJM_API_KEY="your-pjm-key"
   export EIA_API_KEY="your-eia-key"
   ```
3. From the repo root:
   ```bash
   python -m src.data_pipeline.fetch --start 2025-09-18 --end 2026-09-18
   ```
   Use `--source pjm` or `--source eia` to fetch only one.

## PJM terms of use

- **Rate limit:** non-members may make at most 6 Data Miner requests per minute.
  The PJM client waits 10.5 s between requests to stay under it, so a
  multi-year pull takes a minute or two.
- **No redistribution:** PJM Data Miner data is for internal use only.
  Redistributing it, or data derived from it, requires a PJM Redistribution
  License. That is why `raw/` and `processed/` are gitignored — never commit
  them or publish the files.

## Files produced

| Source | Raw (`raw/`) | Processed (`processed/`) |
|---|---|---|
| PJM Western Hub day-ahead hourly LMP | `pjm_western_hub_da_<start>_to_<end>.csv` | same name, `.parquet`, indexed by UTC hour |
| EIA Henry Hub daily spot price ($/MMBtu) | `henry_hub_daily_<start>_to_<end>.csv` | same name, `.parquet`, indexed by trade date |

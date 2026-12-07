# Solar Vintage Value Replay

Streamlit app for real estate and private equity teams to screen **rooftop solar as a vintage asset**. For a given building, it asks: *what would the same roof have looked like economically if the system had been installed in each of the last 10 years?*

It replays historical installed-cost benchmarks, average retail electricity prices, and solar yield so you can compare vintages side by side. It is **directional decision support**, not tariff-accurate billing, site-specific weather replay, or investment-grade underwriting.

## Features

- ZIP-based U.S. market lookup (state, yield, retail rate class)
- Size from **roof area** (vintage module W/sq ft) or a fixed **system kW**
- Building types with default accessible-roof fractions (warehouse, office, retail, residential, multifamily)
- Vintage table: system size, $/W, capex, generation, first-year and cumulative savings, real NPV at install, payback
- KPI cards for best NPV vintage, latest-year NPV, and average annual savings
- Plotly charts for real NPV, projected 10-year NPV, cumulative savings, and related series
- Offline seed CSVs so the app runs without a database; optional NREL/NLR PVWatts yield at the ZIP centroid

## Quick start

**Requirements:** Python 3.10+ (tested with 3.13)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL in the terminal (usually [http://localhost:8501](http://localhost:8501)). On Windows, use `python -m streamlit` if `streamlit` is not on `PATH`.

### Typical inputs

| Input | Example |
| --- | --- |
| ZIP | `94105` |
| Building type | Warehouse |
| Size basis | Roof area, 20,000 sq ft |
| Accessible roof | 75% |
| Rate sector | Commercial |
| Discount rate | 8% |

Vintage window is install years `current year − 10` through `current year − 1` (see `CURRENT_YEAR` and `LOOKBACK_YEARS` in `assumptions.py`).

## How the model works

Cash flows are evaluated **at the install date**:

1. **t = 0** — pay installed cost (`kW × 1,000 × $/W` for that vintage).
2. **Each year after install through the analysis year** — bill savings minus O&M.
3. **Real NPV** — discount those net cash flows back to the install date.
4. **Projected 10-year NPV** — same idea over a fixed 10 operating years; missing future $/kWh years use a log-linear price trend.
5. **Payback** — years until undiscounted cumulative net cash flow is ≥ 0.

**Roof-area sizing:**  
`roof_sqft × accessible% × packing_factor × module_W_per_sqft(year) / 1,000`  
Module density rises with commercial c-Si efficiency by vintage (`data/module_power_density.csv`).

**Generation:**  
`system_kW × yield (kWh/kW) × (1 − degradation)^year_index`  
Yield prefers NREL/NLR PVWatts v8 at the ZIP centroid; otherwise a state table in `assumptions.py`.

**Bill savings:** generation × average retail $/kWh for that state, year, and sector (EIA-style seed file).

## Assumptions and limits

| Area | Approach |
| --- | --- |
| ZIP → state | ZIP3 prefix map + sample full ZIP list in `data/` |
| Electricity prices | Seed CSV of average retail prices by state / sector / year; national fallback |
| Production | PVWatts at ZIP centroid when available; state kWh/kW table otherwise |
| Capex | Illustrative $/W curve in `assumptions.py` (NREL-benchmark-inspired) |
| O&M | Constant % of initial capex per year (default 0.5%) |
| Degradation | Default 0.5%/year |
| Out of scope | Financing, ITC, taxes, MACRS, TOU, demand charges, NEM successor rates, shading, interconnection |

Replace seed series with fuller EIA / NREL extracts before any underwriting use.

## Project layout

```
app.py                 Streamlit UI
model.py               Sizing, savings, NPV, payback, vintage table
data_loader.py         ZIP lookup, prices, PVWatts yield
assumptions.py         Defaults, cost curve, production fallbacks
requirements.txt
data/
  electricity_prices.csv
  zip3_to_state.csv
  zip_to_state_sample.csv
  module_power_density.csv
```

## Data and API notes

- **PVWatts:** Optional. Set `NREL_API_KEY` (free at [developer.nrel.gov/signup](https://developer.nrel.gov/signup/)) for higher rate limits. `DEMO_KEY` is enough for light local use. Results cache under `data/.cache/` (gitignored). If the API is unreachable, the app falls back to the state yield table.
- **Electricity prices:** Columns `state`, `year`, `sector`, `price_cents_per_kwh`. Keep that schema and `data_loader.get_electricity_price` will pick up a fuller extract.
- **ZIP coverage:** Extend `zip3_to_state.csv` or `zip_to_state_sample.csv`.
- **Cost curve / packing / defaults:** Edit `assumptions.py`.

## Deploy (Streamlit Community Cloud)

1. Fork or use this repository.
2. At [share.streamlit.io](https://share.streamlit.io), create an app with main file `app.py`.
3. Seed CSVs are in-repo; no database required. Optionally add `NREL_API_KEY` as a secret for PVWatts.

## Disclaimer

Use for **directional screening only**. Results are not investment advice and do not model a specific utility tariff, interconnection, incentive stack, or site irradiance.

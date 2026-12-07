"""
Data access for ZIP → state lookup and historical electricity prices.

Seed CSVs under /data keep the MVP runnable offline. Production yield is
preferably resolved via NREL/NLR PVWatts for the ZIP centroid (with state
table fallback when offline or the API is unavailable).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from assumptions import (
    DEFAULT_PRODUCTION_FACTOR,
    PRODUCTION_FACTOR_BY_STATE,
    PVWATTS_ARRAY_TYPE,
    PVWATTS_AZIMUTH,
    PVWATTS_LOSSES_PCT,
    PVWATTS_MODULE_TYPE,
    PVWATTS_TILT_DEG,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / ".cache"
PVWATTS_CACHE_PATH = CACHE_DIR / "pvwatts_yield_by_zip.json"

TERRITORY_OR_MILITARY = {"AE", "AA", "AP", "PR", "VI", "GU", "AS", "MP"}

# NLR rebrand host; fall back to legacy NREL hostname if needed.
_PVWATTS_URLS = (
    "https://developer.nlr.gov/api/pvwatts/v8.json",
    "https://developer.nrel.gov/api/pvwatts/v8.json",
)


class DataLookupError(ValueError):
    """Raised when required seed data is missing or unusable."""


@lru_cache(maxsize=1)
def _load_zip3_map() -> pd.DataFrame:
    path = DATA_DIR / "zip3_to_state.csv"
    if not path.exists():
        raise DataLookupError(
            f"ZIP lookup file not found: {path.name}. "
            "Restore the /data folder seed files."
        )
    try:
        df = pd.read_csv(path, dtype={"zip3": str, "state": str})
    except Exception as exc:  # noqa: BLE001
        raise DataLookupError(f"Unable to read ZIP lookup file: {exc}") from exc
    if df.empty or "zip3" not in df.columns or "state" not in df.columns:
        raise DataLookupError("ZIP lookup file is empty or missing required columns.")
    df["zip3"] = df["zip3"].str.zfill(3)
    return df.set_index("zip3")


@lru_cache(maxsize=1)
def _load_zip_sample() -> pd.DataFrame:
    path = DATA_DIR / "zip_to_state_sample.csv"
    if not path.exists():
        return pd.DataFrame(columns=["zip", "state"]).set_index("zip")
    df = pd.read_csv(path, dtype={"zip": str, "state": str})
    df["zip"] = df["zip"].str.zfill(5)
    return df.set_index("zip")


@lru_cache(maxsize=1)
def _load_electricity_prices() -> pd.DataFrame:
    path = DATA_DIR / "electricity_prices.csv"
    if not path.exists():
        raise DataLookupError(
            f"Electricity price file not found: {path.name}. "
            "Restore the /data folder seed files."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise DataLookupError(f"Unable to read electricity price file: {exc}") from exc
    required = {"state", "year", "sector", "price_cents_per_kwh"}
    missing = required - set(df.columns)
    if missing:
        raise DataLookupError(
            f"Electricity price file missing columns: {', '.join(sorted(missing))}."
        )
    if df.empty:
        raise DataLookupError("Electricity price file is empty.")
    df = df.copy()
    df["state"] = df["state"].str.upper()
    df["sector"] = df["sector"].str.lower()
    df["year"] = df["year"].astype(int)
    df["price_cents_per_kwh"] = pd.to_numeric(df["price_cents_per_kwh"], errors="coerce")
    df = df.dropna(subset=["price_cents_per_kwh"])
    if df.empty:
        raise DataLookupError("Electricity price file has no usable numeric prices.")
    return df


def normalize_zip(zip_code: str) -> str:
    """Return a 5-digit ZIP string; raises ValueError if invalid."""
    if zip_code is None or str(zip_code).strip() == "":
        raise ValueError("Enter a U.S. ZIP code to run the replay.")

    raw = str(zip_code).strip()
    digits = "".join(ch for ch in raw if ch.isdigit())

    if not digits:
        raise ValueError(
            f"'{raw}' is not a valid ZIP code. Enter a 5-digit U.S. ZIP (e.g. 94105)."
        )
    if len(digits) not in {3, 4, 5}:
        raise ValueError(
            f"'{raw}' is not a valid ZIP code. Enter a 5-digit U.S. ZIP (e.g. 94105)."
        )
    return digits.zfill(5)


def resolve_zip(zip_code: str) -> Dict[str, Any]:
    """
    Resolve ZIP → state with an explicit resolution path for UI transparency.

    Returns keys: zip, state, matched (bool), method, warning (optional str).
    """
    z = normalize_zip(zip_code)
    sample = _load_zip_sample()
    if z in sample.index:
        return {
            "zip": z,
            "state": str(sample.loc[z, "state"]).upper(),
            "matched": True,
            "method": "exact ZIP",
            "warning": None,
        }

    zip3 = z[:3]
    z3map = _load_zip3_map()
    if zip3 in z3map.index:
        state = str(z3map.loc[zip3, "state"]).upper()
        if state in TERRITORY_OR_MILITARY:
            return {
                "zip": z,
                "state": "US",
                "matched": False,
                "method": "national fallback",
                "warning": (
                    f"ZIP {z} maps to a U.S. territory or military code ({state}) "
                    "without state retail-price coverage. Using the national average series."
                ),
            }
        return {
            "zip": z,
            "state": state,
            "matched": True,
            "method": "ZIP3 prefix",
            "warning": None,
        }

    return {
        "zip": z,
        "state": "US",
        "matched": False,
        "method": "national fallback",
        "warning": (
            f"ZIP {z} was not found in the lookup table. "
            "Using the U.S. national average electricity-price series and "
            "national production factor."
        ),
    }


def zip_to_state(zip_code: str) -> str:
    """Resolve ZIP → 2-letter state code (or 'US' national fallback)."""
    return str(resolve_zip(zip_code)["state"])


def geocode_us_zip(zip_code: str) -> Dict[str, Any]:
    """
    Resolve a U.S. ZIP to approximate lat/lon via Zippopotam.us (no API key).

    Returns keys: zip, lat, lon, place, state.
    """
    z = normalize_zip(zip_code)
    try:
        resp = requests.get(f"https://api.zippopotam.us/us/{z}", timeout=12)
    except requests.RequestException as exc:
        raise DataLookupError(f"ZIP geocoding failed for {z}: {exc}") from exc
    if resp.status_code == 404:
        raise DataLookupError(f"No geocode found for ZIP {z}.")
    if not resp.ok:
        raise DataLookupError(
            f"ZIP geocoding failed for {z} (HTTP {resp.status_code})."
        )
    payload = resp.json()
    places = payload.get("places") or []
    if not places:
        raise DataLookupError(f"No geocode places returned for ZIP {z}.")
    place = places[0]
    return {
        "zip": z,
        "lat": float(place["latitude"]),
        "lon": float(place["longitude"]),
        "place": str(place.get("place name") or ""),
        "state": str(place.get("state abbreviation") or "").upper(),
    }


def _load_pvwatts_disk_cache() -> Dict[str, Any]:
    if not PVWATTS_CACHE_PATH.exists():
        return {}
    try:
        return json.loads(PVWATTS_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_pvwatts_disk_cache(cache: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        PVWATTS_CACHE_PATH.write_text(
            json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8"
        )
    except OSError:
        # Cache is best-effort; ignore write failures (read-only deploys, etc.).
        pass


def _nrel_api_key() -> str:
    return (
        os.environ.get("NREL_API_KEY")
        or os.environ.get("NLR_API_KEY")
        or "DEMO_KEY"
    )


def fetch_pvwatts_production_factor(lat: float, lon: float) -> Dict[str, Any]:
    """
    Query PVWatts v8 for annual AC kWh at 1 kW-DC (= specific yield).

    Uses fixed open-rack / roof-proxy defaults from assumptions.py.
    """
    params = {
        "api_key": _nrel_api_key(),
        "lat": lat,
        "lon": lon,
        "system_capacity": 1.0,
        "module_type": PVWATTS_MODULE_TYPE,
        "array_type": PVWATTS_ARRAY_TYPE,
        "tilt": PVWATTS_TILT_DEG,
        "azimuth": PVWATTS_AZIMUTH,
        "losses": PVWATTS_LOSSES_PCT,
    }
    last_error: Optional[Exception] = None
    for url in _PVWATTS_URLS:
        try:
            resp = requests.get(url, params=params, timeout=25)
        except requests.RequestException as exc:
            last_error = exc
            continue
        if not resp.ok:
            last_error = DataLookupError(
                f"PVWatts request failed (HTTP {resp.status_code})."
            )
            continue
        payload = resp.json()
        errors = payload.get("errors") or []
        if errors:
            last_error = DataLookupError(f"PVWatts errors: {'; '.join(map(str, errors))}")
            continue
        outputs = payload.get("outputs") or {}
        ac_annual = outputs.get("ac_annual")
        if ac_annual is None:
            last_error = DataLookupError("PVWatts response missing ac_annual.")
            continue
        return {
            "production_factor": float(ac_annual),
            "solrad_annual": float(outputs.get("solrad_annual") or 0.0),
            "capacity_factor": float(outputs.get("capacity_factor") or 0.0),
            "lat": lat,
            "lon": lon,
            "source": "NREL/NLR PVWatts v8",
        }
    raise DataLookupError(
        f"PVWatts lookup failed: {last_error}"
    ) from last_error


@lru_cache(maxsize=256)
def resolve_production_factor(zip_code: str, state: str) -> Dict[str, Any]:
    """
    Prefer ZIP-specific PVWatts yield; fall back to state / national table.

    Returns production_factor plus method/source metadata for the UI.
    """
    state_key = (state or "US").strip().upper()
    state_factor = float(
        PRODUCTION_FACTOR_BY_STATE.get(state_key, DEFAULT_PRODUCTION_FACTOR)
    )
    used_national = state_key not in PRODUCTION_FACTOR_BY_STATE

    try:
        z = normalize_zip(zip_code)
    except ValueError:
        return {
            "production_factor": state_factor,
            "method": "national fallback" if used_national else "state table",
            "source": "assumptions.PRODUCTION_FACTOR_BY_STATE",
            "used_pvwatts": False,
            "warning": None if not used_national else (
                f"No state production factor for {state_key}; "
                f"using national fallback ({DEFAULT_PRODUCTION_FACTOR:,.0f} kWh/kW-year)."
            ),
            "lat": None,
            "lon": None,
            "place": None,
        }

    disk = _load_pvwatts_disk_cache()
    cached = disk.get(z)
    if isinstance(cached, dict) and cached.get("production_factor"):
        return {
            "production_factor": float(cached["production_factor"]),
            "method": "PVWatts (cached ZIP)",
            "source": str(cached.get("source") or "NREL/NLR PVWatts v8"),
            "used_pvwatts": True,
            "warning": None,
            "lat": cached.get("lat"),
            "lon": cached.get("lon"),
            "place": cached.get("place"),
            "solrad_annual": cached.get("solrad_annual"),
        }

    try:
        geo = geocode_us_zip(z)
        pv = fetch_pvwatts_production_factor(geo["lat"], geo["lon"])
        record = {
            "production_factor": round(float(pv["production_factor"]), 1),
            "lat": geo["lat"],
            "lon": geo["lon"],
            "place": geo["place"],
            "source": pv["source"],
            "solrad_annual": pv.get("solrad_annual"),
            "capacity_factor": pv.get("capacity_factor"),
        }
        disk[z] = record
        _save_pvwatts_disk_cache(disk)
        return {
            "production_factor": float(record["production_factor"]),
            "method": "PVWatts (ZIP centroid)",
            "source": pv["source"],
            "used_pvwatts": True,
            "warning": None,
            "lat": geo["lat"],
            "lon": geo["lon"],
            "place": geo["place"],
            "solrad_annual": pv.get("solrad_annual"),
        }
    except (DataLookupError, ValueError, TypeError, KeyError) as exc:
        warning = (
            f"ZIP-specific PVWatts yield unavailable ({exc}). "
            f"Using {'national' if used_national else 'state'} table "
            f"({state_factor:,.0f} kWh/kW-year)."
        )
        return {
            "production_factor": state_factor,
            "method": "national fallback" if used_national else "state table",
            "source": "assumptions.PRODUCTION_FACTOR_BY_STATE",
            "used_pvwatts": False,
            "warning": warning,
            "lat": None,
            "lon": None,
            "place": None,
        }


def has_state_price_coverage(state: str, sector: str) -> bool:
    """True if the seed file has at least one price row for state + sector."""
    df = _load_electricity_prices()
    sector_key = sector.strip().lower()
    state_key = state.strip().upper()
    match = df[(df["state"] == state_key) & (df["sector"] == sector_key)]
    return not match.empty


def get_exact_electricity_price(
    state: str,
    year: int,
    sector: str,
) -> Optional[float]:
    """Return $/kWh for an exact state/year/sector row, or None if missing."""
    df = _load_electricity_prices()
    sector_key = sector.strip().lower()
    state_key = state.strip().upper()
    match = df[
        (df["state"] == state_key)
        & (df["year"] == int(year))
        & (df["sector"] == sector_key)
    ]
    if match.empty:
        return None
    return float(match.iloc[0]["price_cents_per_kwh"]) / 100.0


def get_electricity_price_history(
    state: str,
    sector: str,
) -> pd.DataFrame:
    """
    Historical retail prices ($/kWh) for regression.

    Prefers the requested state series; falls back to US national if the
    state has no rows for that sector.
    """
    df = _load_electricity_prices()
    sector_key = sector.strip().lower()
    state_key = state.strip().upper()

    subset = df[(df["state"] == state_key) & (df["sector"] == sector_key)].copy()
    source_state = state_key
    if subset.empty:
        subset = df[(df["state"] == "US") & (df["sector"] == sector_key)].copy()
        source_state = "US"
    if subset.empty:
        raise DataLookupError(
            f"No electricity price history for sector '{sector_key}' "
            f"(requested {state_key}). Expand data/electricity_prices.csv."
        )

    subset = subset.sort_values("year")
    out = pd.DataFrame(
        {
            "year": subset["year"].astype(int),
            "price_per_kwh": subset["price_cents_per_kwh"].astype(float) / 100.0,
        }
    )
    out.attrs["source_state"] = source_state
    return out.reset_index(drop=True)


def get_electricity_price(
    state: str,
    year: int,
    sector: str,
) -> float:
    """Average retail electricity price in $/kWh."""
    price, _meta = get_electricity_price_with_meta(state, year, sector)
    return price


def get_electricity_price_with_meta(
    state: str,
    year: int,
    sector: str,
) -> Tuple[float, Dict[str, Any]]:
    """
    Average retail price ($/kWh) plus lookup metadata.

    Lookup order: exact state/year → nearest year for state → US/year →
    nearest year for US.
    """
    df = _load_electricity_prices()
    sector_key = sector.strip().lower()
    state_key = state.strip().upper()

    if sector_key not in set(df["sector"].unique()):
        raise DataLookupError(
            f"No electricity price data for sector '{sector}'. "
            f"Available sectors: {', '.join(sorted(df['sector'].unique()))}."
        )

    def _exact(st: str, yr: int) -> Optional[float]:
        match = df[
            (df["state"] == st) & (df["year"] == yr) & (df["sector"] == sector_key)
        ]
        if match.empty:
            return None
        return float(match.iloc[0]["price_cents_per_kwh"]) / 100.0

    def _nearest(st: str, yr: int) -> Optional[Tuple[float, int]]:
        subset = df[(df["state"] == st) & (df["sector"] == sector_key)]
        if subset.empty:
            return None
        nearest_idx = (subset["year"] - yr).abs().idxmin()
        row = subset.loc[nearest_idx]
        return float(row["price_cents_per_kwh"]) / 100.0, int(row["year"])

    price = _exact(state_key, year)
    if price is not None:
        return price, {
            "source_state": state_key,
            "source_year": year,
            "used_fallback": False,
            "fallback_reason": None,
        }

    nearest_state = _nearest(state_key, year)
    if nearest_state is not None:
        price, src_year = nearest_state
        return price, {
            "source_state": state_key,
            "source_year": src_year,
            "used_fallback": src_year != year,
            "fallback_reason": (
                f"No {state_key} {sector_key} price for {year}; used {src_year}."
                if src_year != year
                else None
            ),
        }

    price = _exact("US", year)
    if price is not None:
        return price, {
            "source_state": "US",
            "source_year": year,
            "used_fallback": True,
            "fallback_reason": (
                f"No state-level retail price series for {state_key}; "
                f"used U.S. national average for {year}."
            ),
        }

    nearest_us = _nearest("US", year)
    if nearest_us is None:
        raise DataLookupError(
            f"No electricity price data available for sector '{sector_key}' "
            f"(requested {state_key}, {year}). Expand data/electricity_prices.csv."
        )
    price, src_year = nearest_us
    return price, {
        "source_state": "US",
        "source_year": src_year,
        "used_fallback": True,
        "fallback_reason": (
            f"No state-level series for {state_key}; used U.S. national average "
            f"for {src_year} (nearest to {year})."
        ),
    }


def available_price_states() -> list[str]:
    df = _load_electricity_prices()
    return sorted(s for s in df["state"].unique() if s != "US")


@lru_cache(maxsize=1)
def _load_module_power_density() -> pd.DataFrame:
    path = DATA_DIR / "module_power_density.csv"
    if not path.exists():
        raise DataLookupError(
            f"Module power-density file not found: {path.name}. "
            "Restore the /data folder seed files."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise DataLookupError(f"Unable to read module power-density file: {exc}") from exc

    required = {"year", "module_efficiency_pct", "watts_per_sqft"}
    missing = required - set(df.columns)
    if missing:
        raise DataLookupError(
            "Module power-density file missing columns: "
            f"{', '.join(sorted(missing))}."
        )
    if df.empty:
        raise DataLookupError("Module power-density file is empty.")

    out = df.copy()
    out["year"] = out["year"].astype(int)
    out["module_efficiency_pct"] = pd.to_numeric(
        out["module_efficiency_pct"], errors="coerce"
    )
    out["watts_per_sqft"] = pd.to_numeric(out["watts_per_sqft"], errors="coerce")
    if "watts_per_m2" in out.columns:
        out["watts_per_m2"] = pd.to_numeric(out["watts_per_m2"], errors="coerce")
    else:
        out["watts_per_m2"] = out["module_efficiency_pct"] * 10.0
    out = out.dropna(subset=["module_efficiency_pct", "watts_per_sqft"])
    if out.empty:
        raise DataLookupError("Module power-density file has no usable rows.")
    return out.sort_values("year").reset_index(drop=True)


def get_module_power_density(year: int) -> Dict[str, Any]:
    """
    Commercial module nameplate power density for an install year.

    Returns efficiency (%), W/m², and W/sqft under STC, plus whether a
    nearest-year fallback was used.
    """
    df = _load_module_power_density()
    exact = df[df["year"] == year]
    if not exact.empty:
        row = exact.iloc[0]
        return {
            "year": year,
            "source_year": year,
            "module_efficiency_pct": float(row["module_efficiency_pct"]),
            "watts_per_m2": float(row["watts_per_m2"]),
            "watts_per_sqft": float(row["watts_per_sqft"]),
            "used_fallback": False,
        }

    nearest_idx = (df["year"] - year).abs().idxmin()
    row = df.loc[nearest_idx]
    src_year = int(row["year"])
    return {
        "year": year,
        "source_year": src_year,
        "module_efficiency_pct": float(row["module_efficiency_pct"]),
        "watts_per_m2": float(row["watts_per_m2"]),
        "watts_per_sqft": float(row["watts_per_sqft"]),
        "used_fallback": True,
    }


def module_power_density_table() -> pd.DataFrame:
    """Full module density series for UI / assumptions display."""
    return _load_module_power_density().copy()

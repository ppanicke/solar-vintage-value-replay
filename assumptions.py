"""
Centralized assumptions for Solar Vintage Value Replay.

These values are directional benchmarks for historical economics replay.
Replace with fuller sourced series when available.
"""

from __future__ import annotations

from typing import Dict

# Current analysis year (cash flows run through this calendar year)
CURRENT_YEAR: int = 2026

# Vintage window: install years from CURRENT_YEAR - LOOKBACK_YEARS through CURRENT_YEAR - 1
LOOKBACK_YEARS: int = 10

# Financial defaults
DEFAULT_DISCOUNT_RATE: float = 0.08  # 8%
DEFAULT_DEGRADATION_RATE: float = 0.005  # 0.5% per year
DEFAULT_OM_RATE: float = 0.005  # 0.5% of initial capex per year

# Input bounds used for validation in the model layer
MIN_ROOF_SQFT: float = 100.0
MAX_ROOF_SQFT: float = 5_000_000.0
MIN_SYSTEM_KW: float = 1.0
MAX_SYSTEM_KW: float = 50_000.0
MIN_DISCOUNT_RATE: float = 0.0
MAX_DISCOUNT_RATE: float = 0.30
MIN_DEGRADATION_RATE: float = 0.0
MAX_DEGRADATION_RATE: float = 0.05
MIN_OM_RATE: float = 0.0
MAX_OM_RATE: float = 0.05
MIN_ACCESSIBLE_PCT: float = 0.05
MAX_ACCESSIBLE_PCT: float = 1.0

# Share of roof area assumed accessible to panels by building type (UI default).
# User can override with an explicit accessible-% input.
BUILDING_TYPE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "residential": {"default_accessible_pct": 0.70},
    "office": {"default_accessible_pct": 0.55},
    "retail": {"default_accessible_pct": 0.60},
    "warehouse": {"default_accessible_pct": 0.75},
    "multifamily": {"default_accessible_pct": 0.55},
}

BUILDING_TYPE_LABELS: Dict[str, str] = {
    "residential": "Residential",
    "office": "Office",
    "retail": "Retail",
    "warehouse": "Warehouse",
    "multifamily": "Multifamily",
}

BUILDING_TYPES: list[str] = list(BUILDING_TYPE_DEFAULTS.keys())
CUSTOMER_SECTORS: list[str] = ["residential", "commercial"]

# Fraction of *accessible* roof covered by module footprint (walkways, gaps, setbacks).
# Nameplate W/sqft applies to module area; this packing factor converts to roof area.
MODULE_ARRAY_PACKING_FACTOR: float = 0.85

# Approximate annual production factor (kWh / kW-DC / year) by state.
# Used only when ZIP-level NREL/NLR PVWatts lookup is unavailable.
# Normalized for MVP; not site-specific weather replay.
PRODUCTION_FACTOR_BY_STATE: Dict[str, float] = {
    "AL": 1350,
    "AK": 900,
    "AZ": 1650,
    "AR": 1400,
    "CA": 1550,
    "CO": 1550,
    "CT": 1200,
    "DE": 1300,
    "DC": 1300,
    "FL": 1450,
    "GA": 1400,
    "HI": 1500,
    "ID": 1450,
    "IL": 1300,
    "IN": 1300,
    "IA": 1350,
    "KS": 1450,
    "KY": 1300,
    "LA": 1400,
    "ME": 1150,
    "MD": 1300,
    "MA": 1200,
    "MI": 1200,
    "MN": 1250,
    "MS": 1350,
    "MO": 1400,
    "MT": 1400,
    "NE": 1450,
    "NV": 1650,
    "NH": 1200,
    "NJ": 1250,
    "NM": 1650,
    "NY": 1200,
    "NC": 1400,
    "ND": 1350,
    "OH": 1250,
    "OK": 1500,
    "OR": 1300,
    "PA": 1250,
    "RI": 1200,
    "SC": 1400,
    "SD": 1400,
    "TN": 1350,
    "TX": 1500,
    "UT": 1550,
    "VT": 1150,
    "VA": 1350,
    "WA": 1150,
    "WV": 1250,
    "WI": 1250,
    "WY": 1500,
}

DEFAULT_PRODUCTION_FACTOR: float = 1350.0  # kWh/kW/year national fallback

# Default PVWatts v8 inputs for ZIP-centroid specific yield (1 kW-DC → ac_annual).
# array_type 1 = fixed open rack (proxy for unobstructed rooftop).
PVWATTS_MODULE_TYPE: int = 0  # standard
PVWATTS_ARRAY_TYPE: int = 1  # fixed open rack
PVWATTS_TILT_DEG: float = 20.0
PVWATTS_AZIMUTH: float = 180.0  # south-facing
PVWATTS_LOSSES_PCT: float = 14.0

# Historical installed cost ($/W-DC) by year, inspired by NREL U.S. Solar PV
# System Cost Benchmark trends. Illustrative for MVP; not a full NREL extract.
INSTALLED_COST_PER_W_BY_YEAR: Dict[int, float] = {
    2014: 3.20,
    2015: 2.95,
    2016: 2.70,
    2017: 2.50,
    2018: 2.30,
    2019: 2.15,
    2020: 2.00,
    2021: 1.90,
    2022: 1.95,  # supply-chain / inflation bump
    2023: 1.80,
    2024: 1.70,
    2025: 1.60,
}

# Fallback when a year is missing from the curve
DEFAULT_COST_PER_W: float = 2.00

# Fallback module density if CSV is missing a year (≈20% efficient module)
DEFAULT_MODULE_W_PER_SQFT: float = 18.58
DEFAULT_MODULE_EFFICIENCY_PCT: float = 20.0

MODULE_DENSITY_SOURCE_NOTE: str = (
    "Commercial mainstream crystalline-silicon module efficiency by year, "
    "aligned to Fraunhofer ISE Photovoltaics Report shipment-weighted averages "
    "(2023–2024) and Fraunhofer CalLab mono-Si median trends for earlier years. "
    "Not NREL champion-module records. Power density = efficiency × 1,000 W/m² STC."
)

DISCLAIMER: str = (
    "Directional decision support only—not investment underwriting, "
    "tariff-accurate bill modeling, or site-specific weather replay. "
    "Results use historical average retail electricity prices, "
    "benchmark PV cost curves, and normalized production factors."
)

SCOPE_NOTE: str = (
    "v1 models an unlevered cash purchase with no ITC, depreciation, "
    "tax equity, financing, demand charges, or TOU tariffs."
)

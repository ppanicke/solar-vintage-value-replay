"""
Historical economics engine for Solar Vintage Value Replay.

Cash flows are evaluated at the install date:
  t=0: −capex
  t=1..N: bill savings − O&M for each full calendar year after install
           through CURRENT_YEAR (inclusive of generation in CURRENT_YEAR).

Simple payback uses undiscounted cumulative savings net of O&M.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from assumptions import (
    BUILDING_TYPE_DEFAULTS,
    CURRENT_YEAR,
    DEFAULT_COST_PER_W,
    DEFAULT_DEGRADATION_RATE,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_OM_RATE,
    DEFAULT_PRODUCTION_FACTOR,
    INSTALLED_COST_PER_W_BY_YEAR,
    LOOKBACK_YEARS,
    MAX_ACCESSIBLE_PCT,
    MAX_DEGRADATION_RATE,
    MAX_DISCOUNT_RATE,
    MAX_OM_RATE,
    MAX_ROOF_SQFT,
    MAX_SYSTEM_KW,
    MIN_ACCESSIBLE_PCT,
    MIN_DEGRADATION_RATE,
    MIN_DISCOUNT_RATE,
    MIN_OM_RATE,
    MIN_ROOF_SQFT,
    MIN_SYSTEM_KW,
    MODULE_ARRAY_PACKING_FACTOR,
    PRODUCTION_FACTOR_BY_STATE,
)
from data_loader import (
    DataLookupError,
    get_electricity_price_history,
    get_electricity_price_with_meta,
    get_exact_electricity_price,
    get_module_power_density,
    has_state_price_coverage,
    resolve_production_factor,
    resolve_zip,
)

SizeMode = Literal["roof_area", "system_kw"]


def _as_finite_number(value: Any, label: str) -> float:
    """Coerce to float; reject None, blank, NaN, and inf."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"{label} is required.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid number.") from exc
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _validate_rate(value: float, label: str, low: float, high: float) -> float:
    rate = _as_finite_number(value, label)
    if rate < low or rate > high:
        raise ValueError(
            f"{label} must be between {low * 100:.1f}% and {high * 100:.1f}%."
        )
    return rate


def estimate_system_size(
    roof_sqft: float,
    accessible_pct: float,
    install_year: int,
    packing_factor: float = MODULE_ARRAY_PACKING_FACTOR,
) -> Dict[str, float]:
    """
    Estimate DC system size (kW) from roof area, accessible share, and
    commercial module power density for the install year.

    system_kW = roof_sqft × accessible_pct × packing_factor × W_per_sqft / 1000
    """
    density = get_module_power_density(install_year)
    module_w_per_sqft = float(density["watts_per_sqft"])
    accessible_sqft = roof_sqft * accessible_pct
    module_area_sqft = accessible_sqft * packing_factor
    system_kw = module_area_sqft * module_w_per_sqft / 1000.0
    return {
        "system_kw": round(system_kw, 2),
        "accessible_sqft": round(accessible_sqft, 1),
        "module_area_sqft": round(module_area_sqft, 1),
        "module_efficiency_pct": float(density["module_efficiency_pct"]),
        "module_w_per_sqft": round(module_w_per_sqft, 2),
        "module_w_per_m2": round(float(density["watts_per_m2"]), 1),
        "packing_factor": packing_factor,
        "density_source_year": int(density["source_year"]),
    }


def get_cost_per_w(year: int) -> float:
    """Installed cost $/W-DC for a given year from the benchmark curve."""
    if year in INSTALLED_COST_PER_W_BY_YEAR:
        return INSTALLED_COST_PER_W_BY_YEAR[year]
    years = sorted(INSTALLED_COST_PER_W_BY_YEAR.keys())
    if not years:
        return DEFAULT_COST_PER_W
    nearest = min(years, key=lambda y: abs(y - year))
    return INSTALLED_COST_PER_W_BY_YEAR[nearest]


def annual_generation(
    system_kw: float,
    state: str,
    years_since_install: int = 0,
    degradation_rate: float = DEFAULT_DEGRADATION_RATE,
    production_factor: Optional[float] = None,
) -> float:
    """
    Annual AC energy (kWh) for a given operating year after install.

    years_since_install=0 → first full production year (no degradation yet).
    If production_factor is omitted, falls back to the state table.
    """
    if production_factor is None:
        factor = PRODUCTION_FACTOR_BY_STATE.get(
            state.upper(), DEFAULT_PRODUCTION_FACTOR
        )
    else:
        factor = float(production_factor)
    degraded = (1.0 - degradation_rate) ** max(years_since_install, 0)
    return system_kw * factor * degraded


def yearly_savings(
    generation_kwh: float,
    price_per_kwh: float,
    om_cost: float = 0.0,
) -> float:
    """Bill savings net of O&M for one year."""
    return generation_kwh * price_per_kwh - om_cost


def npv(cash_flows: List[float], discount_rate: float) -> float:
    """
    NPV of cash flows where index 0 is t=0 (install date).

    NPV = Σ CF_t / (1+r)^t
    """
    total = 0.0
    for t, cf in enumerate(cash_flows):
        total += cf / ((1.0 + discount_rate) ** t)
    return total


def payback(cash_flows: List[float]) -> Optional[float]:
    """
    Simple payback in years from undiscounted cash flows.

    cash_flows[0] should be negative capex. Returns None if never recovers.
    """
    cumulative = 0.0
    for t, cf in enumerate(cash_flows):
        prev = cumulative
        cumulative += cf
        if t == 0:
            continue
        if cumulative >= 0:
            if cf == 0:
                return float(t)
            fraction = -prev / cf
            return round((t - 1) + fraction, 2)
    return None


def _operating_years(install_year: int) -> List[int]:
    """Calendar years with a full year of savings after install through today."""
    start = install_year + 1
    end = CURRENT_YEAR
    if start > end:
        return []
    return list(range(start, end + 1))


def _projected_operating_years(install_year: int, horizon_years: int = LOOKBACK_YEARS) -> List[int]:
    """Exactly horizon_years full operating years after install (install+1 .. install+N)."""
    start = install_year + 1
    return list(range(start, start + horizon_years))


def fit_log_linear_price_trend(
    state: str,
    sector: str,
) -> Dict[str, Any]:
    """
    Fit ln(price) = alpha + beta * year on historical retail prices.

    Returns alpha, beta, source_state, and n_obs. Used only to fill years
    without an exact historical price row (not shown in the UI).
    """
    history = get_electricity_price_history(state, sector)
    years = history["year"].to_numpy(dtype=float)
    prices = history["price_per_kwh"].to_numpy(dtype=float)
    if len(years) < 2:
        raise ValueError(
            "Need at least two historical electricity-price points to fit a trend."
        )
    if np.any(prices <= 0):
        raise ValueError("Electricity prices must be positive for log-linear fitting.")

    # polyfit returns highest degree first: ln(p) ≈ beta * year + alpha
    beta, alpha = np.polyfit(years, np.log(prices), 1)
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "source_state": str(history.attrs.get("source_state", state.upper())),
        "n_obs": int(len(years)),
        "year_min": int(years.min()),
        "year_max": int(years.max()),
    }


def price_for_projected_year(
    state: str,
    year: int,
    sector: str,
    trend: Dict[str, Any],
) -> float:
    """Exact historical $/kWh when available; otherwise log-linear forecast."""
    exact = get_exact_electricity_price(state, year, sector)
    if exact is not None:
        return exact
    return float(math.exp(trend["alpha"] + trend["beta"] * float(year)))


def vintage_row(
    install_year: int,
    system_kw: float,
    state: str,
    sector: str,
    discount_rate: float,
    degradation_rate: float,
    om_rate: float,
    price_trend: Dict[str, Any],
    production_factor: float,
    module_efficiency_pct: Optional[float] = None,
    module_w_per_sqft: Optional[float] = None,
) -> Dict[str, Union[int, float, None]]:
    """Compute one install-year vintage row."""
    cost_per_w = get_cost_per_w(install_year)
    total_cost = system_kw * 1000.0 * cost_per_w
    om_annual = total_cost * om_rate

    density = get_module_power_density(install_year)
    if module_efficiency_pct is None:
        module_efficiency_pct = float(density["module_efficiency_pct"])
    if module_w_per_sqft is None:
        module_w_per_sqft = float(density["watts_per_sqft"])

    op_years = _operating_years(install_year)
    cash_flows: List[float] = [-total_cost]

    first_year_savings = 0.0
    cumulative_savings = 0.0

    for i, year in enumerate(op_years):
        gen = annual_generation(
            system_kw,
            state,
            years_since_install=i,
            degradation_rate=degradation_rate,
            production_factor=production_factor,
        )
        price, _ = get_electricity_price_with_meta(state, year, sector)
        bill = gen * price
        net = yearly_savings(gen, price, om_annual)
        cash_flows.append(net)

        if i == 0:
            first_year_savings = bill
        cumulative_savings += bill

    # Equal-horizon projected NPV: install+1 through install+LOOKBACK_YEARS
    projected_years = _projected_operating_years(install_year, LOOKBACK_YEARS)
    projected_flows: List[float] = [-total_cost]
    for i, year in enumerate(projected_years):
        gen = annual_generation(
            system_kw,
            state,
            years_since_install=i,
            degradation_rate=degradation_rate,
            production_factor=production_factor,
        )
        price = price_for_projected_year(state, year, sector, price_trend)
        projected_flows.append(yearly_savings(gen, price, om_annual))

    first_year_gen = annual_generation(
        system_kw,
        state,
        years_since_install=0,
        degradation_rate=degradation_rate,
        production_factor=production_factor,
    )
    price_year = op_years[0] if op_years else install_year
    hist_price, _ = get_electricity_price_with_meta(state, price_year, sector)

    return {
        "install_year": install_year,
        "system_kw": round(system_kw, 2),
        "module_efficiency_pct": round(float(module_efficiency_pct), 1),
        "module_w_per_sqft": round(float(module_w_per_sqft), 2),
        "cost_per_w": round(cost_per_w, 2),
        "total_installed_cost": round(total_cost, 0),
        "annual_generation_kwh": round(first_year_gen, 0),
        "electricity_price_per_kwh": round(hist_price, 4),
        "first_year_bill_savings": round(first_year_savings, 0),
        "cumulative_savings": round(cumulative_savings, 0),
        "npv": round(npv(cash_flows, discount_rate), 0),
        "projected_npv": round(npv(projected_flows, discount_rate), 0),
        "payback_years": payback(cash_flows),
        "operating_years": len(op_years),
    }

def build_vintage_table(
    zip_code: str,
    building_type: str,
    sector: str,
    size_mode: SizeMode,
    roof_sqft: Optional[float] = None,
    system_kw: Optional[float] = None,
    accessible_pct: Optional[float] = None,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    degradation_rate: float = DEFAULT_DEGRADATION_RATE,
    om_rate: float = DEFAULT_OM_RATE,
    packing_factor: float = MODULE_ARRAY_PACKING_FACTOR,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build the vintage results table and a metadata dict for the UI.

    In roof-area mode, system size varies by install year using commercial
    module power density for that vintage. In system-kW mode, size is fixed.
    """
    if building_type.lower() not in BUILDING_TYPE_DEFAULTS:
        raise ValueError(
            f"Unsupported building type '{building_type}'. "
            f"Choose one of: {', '.join(BUILDING_TYPE_DEFAULTS)}."
        )
    if sector.lower() not in {"residential", "commercial"}:
        raise ValueError("Customer sector must be residential or commercial.")

    discount_rate = _validate_rate(
        discount_rate, "Discount rate", MIN_DISCOUNT_RATE, MAX_DISCOUNT_RATE
    )
    degradation_rate = _validate_rate(
        degradation_rate,
        "Degradation rate",
        MIN_DEGRADATION_RATE,
        MAX_DEGRADATION_RATE,
    )
    om_rate = _validate_rate(om_rate, "O&M rate", MIN_OM_RATE, MAX_OM_RATE)
    packing = _as_finite_number(packing_factor, "Module packing factor")
    if packing <= 0 or packing > 1:
        raise ValueError("Module packing factor must be between 0 and 100%.")

    try:
        location = resolve_zip(zip_code)
    except DataLookupError:
        raise
    state = str(location["state"])

    warnings: List[str] = []
    if location.get("warning"):
        warnings.append(str(location["warning"]))

    yield_meta = resolve_production_factor(str(location["zip"]), state)
    production_factor = float(yield_meta["production_factor"])
    used_national_production = yield_meta["method"] == "national fallback"
    if yield_meta.get("warning"):
        warnings.append(str(yield_meta["warning"]))

    price_coverage = has_state_price_coverage(state, sector)
    if not price_coverage and state != "US":
        warnings.append(
            f"No seed retail-price series for {state} ({sector}). "
            "Cash flows use the U.S. national average series."
        )

    probe_year = CURRENT_YEAR - LOOKBACK_YEARS + 1
    try:
        _probe_price, price_meta = get_electricity_price_with_meta(
            state, probe_year, sector
        )
    except DataLookupError as exc:
        raise ValueError(str(exc)) from exc

    if price_meta.get("fallback_reason"):
        reason = str(price_meta["fallback_reason"])
        if reason not in warnings and not (
            not price_coverage and "national average" in reason.lower()
        ):
            warnings.append(reason)

    building_defaults = BUILDING_TYPE_DEFAULTS[building_type.lower()]
    start_year = CURRENT_YEAR - LOOKBACK_YEARS
    end_year = CURRENT_YEAR - 1

    roof: Optional[float] = None
    access: Optional[float] = None
    fixed_kw: Optional[float] = None

    if size_mode == "roof_area":
        roof = _as_finite_number(roof_sqft, "Roof area")
        if roof < MIN_ROOF_SQFT or roof > MAX_ROOF_SQFT:
            raise ValueError(
                f"Roof area must be between {MIN_ROOF_SQFT:,.0f} and "
                f"{MAX_ROOF_SQFT:,.0f} sq ft."
            )
        if accessible_pct is None:
            access = float(building_defaults["default_accessible_pct"])
        else:
            access = _as_finite_number(accessible_pct, "Accessible roof share")
            # Allow either 0–1 or 0–100 UI style
            if access > 1.0:
                access = access / 100.0
            if access < MIN_ACCESSIBLE_PCT or access > MAX_ACCESSIBLE_PCT:
                raise ValueError(
                    f"Accessible roof share must be between "
                    f"{MIN_ACCESSIBLE_PCT * 100:.0f}% and {MAX_ACCESSIBLE_PCT * 100:.0f}%."
                )
    elif size_mode == "system_kw":
        fixed_kw = _as_finite_number(system_kw, "System size")
        if fixed_kw < MIN_SYSTEM_KW or fixed_kw > MAX_SYSTEM_KW:
            raise ValueError(
                f"System size must be between {MIN_SYSTEM_KW:,.0f} and "
                f"{MAX_SYSTEM_KW:,.0f} kW."
            )
    else:
        raise ValueError("System sizing must be roof area or target system size (kW).")

    try:
        price_trend = fit_log_linear_price_trend(state, sector)
    except (DataLookupError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    rows: List[Dict[str, Union[int, float, None]]] = []
    try:
        for y in range(start_year, end_year + 1):
            if size_mode == "roof_area":
                assert roof is not None and access is not None
                sizing = estimate_system_size(
                    roof_sqft=roof,
                    accessible_pct=access,
                    install_year=y,
                    packing_factor=packing,
                )
                kw = float(sizing["system_kw"])
                if kw < MIN_SYSTEM_KW:
                    raise ValueError(
                        f"Estimated system size for {y} is below 1 kW. "
                        "Increase roof area or accessible share."
                    )
                row = vintage_row(
                    install_year=y,
                    system_kw=kw,
                    state=state,
                    sector=sector,
                    discount_rate=discount_rate,
                    degradation_rate=degradation_rate,
                    om_rate=om_rate,
                    price_trend=price_trend,
                    production_factor=production_factor,
                    module_efficiency_pct=float(sizing["module_efficiency_pct"]),
                    module_w_per_sqft=float(sizing["module_w_per_sqft"]),
                )
            else:
                assert fixed_kw is not None
                row = vintage_row(
                    install_year=y,
                    system_kw=fixed_kw,
                    state=state,
                    sector=sector,
                    discount_rate=discount_rate,
                    degradation_rate=degradation_rate,
                    om_rate=om_rate,
                    price_trend=price_trend,
                    production_factor=production_factor,
                )
            rows.append(row)
    except DataLookupError as exc:
        raise ValueError(str(exc)) from exc

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No install years available for the configured vintage window.")

    # Representative system size for chips: latest vintage when roof-sized
    display_kw = float(df.loc[df["install_year"].idxmax(), "system_kw"])

    meta: Dict[str, Any] = {
        "zip": location["zip"],
        "state": state,
        "zip_matched": bool(location["matched"]),
        "zip_method": location["method"],
        "system_kw": display_kw,
        "system_kw_min": float(df["system_kw"].min()),
        "system_kw_max": float(df["system_kw"].max()),
        "size_mode": size_mode,
        "roof_sqft": roof,
        "accessible_pct": access,
        "packing_factor": packing,
        "building_type": building_type,
        "sector": sector,
        "discount_rate": discount_rate,
        "degradation_rate": degradation_rate,
        "om_rate": om_rate,
        "start_year": start_year,
        "end_year": end_year,
        "production_factor": production_factor,
        "production_factor_method": yield_meta.get("method"),
        "production_factor_source": yield_meta.get("source"),
        "used_pvwatts": bool(yield_meta.get("used_pvwatts")),
        "used_national_production": used_national_production,
        "price_coverage": price_coverage or state == "US",
        "price_source_state": price_meta.get("source_state"),
        "price_trend_source_state": price_trend["source_state"],
        "projected_npv_years": LOOKBACK_YEARS,
        "building_default_accessible_pct": float(
            building_defaults["default_accessible_pct"]
        ),
        "warnings": warnings,
    }
    return df, meta


def format_display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a presentation-ready frame with investor-facing column names."""
    out = df.copy()

    def _payback_label(x: Any) -> str:
        if x is None or (isinstance(x, float) and (np.isnan(x) or math.isnan(x))):
            return "Not recovered"
        return f"{float(x):.1f}"

    display = pd.DataFrame(
        {
            "Install year": out["install_year"].astype(int),
            "System (kW)": out["system_kw"].map(lambda x: f"{x:,.1f}"),
            "Module eff.": out["module_efficiency_pct"].map(lambda x: f"{x:.1f}%"),
            "Module W/sq ft": out["module_w_per_sqft"].map(lambda x: f"{x:.1f}"),
            "Cost ($/W)": out["cost_per_w"].map(lambda x: f"${x:.2f}"),
            "Installed cost": out["total_installed_cost"].map(lambda x: f"${x:,.0f}"),
            "Gen. (kWh/yr)": out["annual_generation_kwh"].map(lambda x: f"{x:,.0f}"),
            "Retail ($/kWh)": out["electricity_price_per_kwh"].map(
                lambda x: f"${x:.3f}"
            ),
            "Yr-1 savings": out["first_year_bill_savings"].map(lambda x: f"${x:,.0f}"),
            "Cumulative savings": out["cumulative_savings"].map(lambda x: f"${x:,.0f}"),
            "Real NPV @ Install": out["npv"].map(lambda x: f"${x:,.0f}"),
            "Projected 10 year NPV @ Install": out["projected_npv"].map(
                lambda x: f"${x:,.0f}"
            ),
            "Payback (yrs)": out["payback_years"].map(_payback_label),
        }
    )
    return display

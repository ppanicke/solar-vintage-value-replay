"""
Solar Vintage Value Replay — Streamlit MVP.

Historical economics of rooftop solar by install vintage for real estate
and private equity decision support.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from assumptions import (
    BUILDING_TYPE_DEFAULTS,
    BUILDING_TYPE_LABELS,
    BUILDING_TYPES,
    CURRENT_YEAR,
    CUSTOMER_SECTORS,
    DEFAULT_DEGRADATION_RATE,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_OM_RATE,
    DISCLAIMER,
    INSTALLED_COST_PER_W_BY_YEAR,
    LOOKBACK_YEARS,
    MAX_ROOF_SQFT,
    MAX_SYSTEM_KW,
    MIN_ROOF_SQFT,
    MIN_SYSTEM_KW,
    MODULE_ARRAY_PACKING_FACTOR,
    MODULE_DENSITY_SOURCE_NOTE,
    SCOPE_NOTE,
)
from data_loader import DataLookupError, module_power_density_table
from model import build_vintage_table, format_display_table

st.set_page_config(
    page_title="Solar Vintage Value Replay",
    page_icon="☀",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHART_NAVY = "#1f4e79"
CHART_GREEN = "#2f6f4e"

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1180px; }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2f6 100%);
        border: 1px solid #d5dee8;
        border-radius: 10px;
        padding: 14px 16px 10px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #5a6573 !important;
        font-size: 0.82rem !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 650 !important;
        color: #1a2332 !important;
    }
    h1 { letter-spacing: -0.025em; font-weight: 700 !important; color: #152033; }
    .subtitle {
        color: #4a5568;
        font-size: 1.02rem;
        line-height: 1.45;
        margin-top: -0.35rem;
        margin-bottom: 0.85rem;
        max-width: 52rem;
    }
    .meta-chip {
        display: inline-block;
        background: #f1f5f9;
        border: 1px solid #d5dee8;
        border-radius: 6px;
        padding: 0.28rem 0.7rem;
        margin-right: 0.35rem;
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
        color: #2d3748;
    }
    .section-note {
        color: #5a6573;
        font-size: 0.92rem;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stSidebar"] h2 { font-size: 1.05rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _currency(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _chart_layout(title: str, y_title: str) -> Dict[str, Any]:
    axis_label = dict(color="#000000")
    return dict(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15, color="#000000")),
        xaxis=dict(
            title=dict(text="Install year", font=axis_label),
            dtick=1,
            tickmode="linear",
            showgrid=False,
            zeroline=False,
            color="#000000",
            tickfont=axis_label,
            linecolor="#000000",
        ),
        yaxis=dict(
            title=dict(text=y_title, font=axis_label),
            tickformat="$,.0s",
            separatethousands=True,
            showgrid=True,
            gridcolor="#000000",
            griddash="solid",
            zeroline=True,
            zerolinecolor="#000000",
            zerolinewidth=1,
            color="#000000",
            tickfont=axis_label,
            linecolor="#000000",
        ),
        margin=dict(l=56, r=24, t=48, b=48),
        height=400,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color="#000000"),
        legend=dict(font=dict(color="#000000")),
        hovermode="x unified",
        showlegend=False,
    )


def _render_assumptions(meta: Dict[str, Any]) -> None:
    state = str(meta["state"])
    building = str(meta["building_type"])
    cost_rows = [
        {"Install year": y, "Benchmark cost ($/W-DC)": c}
        for y, c in sorted(INSTALLED_COST_PER_W_BY_YEAR.items())
        if int(meta["start_year"]) <= y <= int(meta["end_year"])
    ]
    cost_df = pd.DataFrame(cost_rows)

    st.markdown("#### What this model is")
    st.markdown(f"{DISCLAIMER}  \n{SCOPE_NOTE}")

    st.markdown("#### Inputs used in this run")
    left, right = st.columns(2)
    with left:
        size_line = (
            f"{float(meta['system_kw_min']):,.1f}–{float(meta['system_kw_max']):,.1f} kW-DC"
            if meta.get("size_mode") == "roof_area"
            else f"{float(meta['system_kw']):,.1f} kW-DC (fixed)"
        )
        st.markdown(
            f"""
| Parameter | Value |
|---|---|
| ZIP | `{meta['zip']}` |
| State resolution | **{state}** via {meta['zip_method']} |
| Building type | {BUILDING_TYPE_LABELS.get(building, building.title())} |
| Customer sector | {str(meta['sector']).title()} retail rates |
| System size | **{size_line}** |
"""
        )
        if meta.get("roof_sqft") is not None and meta.get("accessible_pct") is not None:
            st.markdown(
                f"Roof **{float(meta['roof_sqft']):,.0f} sq ft** × "
                f"**{_pct(float(meta['accessible_pct']))}** accessible × "
                f"**{_pct(float(meta['packing_factor']))}** module packing × "
                "vintage module W/sq ft → system size by year."
            )
    with right:
        st.markdown(
            f"""
| Parameter | Value |
|---|---|
| Discount rate | {_pct(float(meta['discount_rate']))} |
| Degradation | {_pct(float(meta['degradation_rate']))} / year |
| O&M | {_pct(float(meta['om_rate']))} of capex / year |
| Production factor | **{float(meta['production_factor']):,.0f} kWh/kW-year** |
| Yield source | {meta.get('production_factor_method', 'state table')} |
| Price series | {meta.get('price_source_state', state)} average retail |
| Cash-flow window | Install+1 through {CURRENT_YEAR} |
"""
        )

    st.markdown("#### Module power density by vintage")
    st.caption(MODULE_DENSITY_SOURCE_NOTE)
    try:
        dens = module_power_density_table()
        dens = dens[
            (dens["year"] >= int(meta["start_year"]))
            & (dens["year"] <= int(meta["end_year"]))
        ][["year", "module_efficiency_pct", "watts_per_m2", "watts_per_sqft"]].rename(
            columns={
                "year": "Year",
                "module_efficiency_pct": "Module efficiency (%)",
                "watts_per_m2": "W/m² (STC)",
                "watts_per_sqft": "W/sq ft (STC)",
            }
        )
        st.dataframe(
            dens.style.format(
                {
                    "Module efficiency (%)": "{:.1f}",
                    "W/m² (STC)": "{:.0f}",
                    "W/sq ft (STC)": "{:.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=min(360, 42 + 35 * len(dens)),
        )
    except DataLookupError as exc:
        st.warning(str(exc))

    st.markdown("#### Capex curve applied")
    st.caption(
        "Illustrative NREL-benchmark-inspired installed cost by vintage. "
        "Replace with a fuller sourced series for underwriting work."
    )
    st.dataframe(
        cost_df.style.format({"Benchmark cost ($/W-DC)": "${:.2f}"}),
        use_container_width=True,
        hide_index=True,
        height=min(320, 42 + 35 * len(cost_df)),
    )

    st.markdown("#### Calculation logic")
    st.markdown(
        f"""
1. **System size (roof mode)** —
   `roof_sqft × accessible% × packing_factor × module_W_per_sqft(year) / 1,000`.
   Module W/sq ft rises with commercial efficiency by vintage.
2. **Capex (t = 0)** — `system_kW × 1,000 × $/W` for the install year.
3. **Generation** — `system_kW × production_factor × (1 − degradation)^year_index`.
   Production factor prefers NREL/NLR PVWatts v8 at the ZIP centroid
   ({meta.get('production_factor_method', 'state table')}); falls back to the
   state table in `assumptions.py` if offline/unavailable.
4. **Bill savings** — generation × average retail $/kWh for that state, year, and sector.
5. **Net annual CF** — bill savings − O&M (O&M = % of initial capex, constant).
6. **Real NPV** — discount historical net CFs (install through {CURRENT_YEAR}) to the install date.
7. **Projected 10-year NPV** — same discounting over a fixed 10 operating years after install;
   uses historical $/kWh when available and a log-linear price trend (`ln(price) = α + β·year`)
   for years without an exact price row.
8. **Payback** — years until undiscounted cumulative net CF turns ≥ 0
   (“Not recovered” if still negative through {CURRENT_YEAR}).
"""
    )

    st.markdown("#### Explicitly out of scope (v1)")
    st.markdown(
        """
- Financing / leverage / PPA structures  
- Federal or state incentives (ITC, rebates, SRECs)  
- Tax depreciation (MACRS) and tax equity  
- Utility tariff detail (TOU, demand charges, NEM successor rates)  
- Site-specific irradiance, shading, tilt, or PVWatts weather replay  
- Interconnection, structural, or inverter-replacement capex  
"""
    )


def main() -> None:
    st.title("Solar Vintage Value Replay")
    st.markdown(
        '<p class="subtitle">'
        "Screen rooftop solar as a <b>vintage asset</b>: compare install years "
        "from 10 years ago through last year. In roof-area mode, system size "
        "scales with commercial module power density by vintage. "
        "Built for acquisitions and asset-strategy teams."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Asset")
        zip_code = st.text_input(
            "U.S. ZIP code",
            value="94105",
            help="Maps to state for retail electricity prices and production factor.",
            placeholder="e.g. 94105",
        )
        building_type = st.selectbox(
            "Building type",
            options=BUILDING_TYPES,
            format_func=lambda x: BUILDING_TYPE_LABELS.get(x, x.title()),
            index=BUILDING_TYPES.index("warehouse")
            if "warehouse" in BUILDING_TYPES
            else 0,
            help="Sets the default accessible roof share when sizing from roof area.",
        )

        size_mode_label = st.radio(
            "Size basis",
            options=["Roof area", "System size (kW)"],
            index=0,
            horizontal=True,
        )
        if size_mode_label == "Roof area":
            size_mode = "roof_area"
            roof_sqft = st.number_input(
                "Roof area (sq ft)",
                min_value=float(MIN_ROOF_SQFT),
                max_value=float(MAX_ROOF_SQFT),
                value=20_000.0,
                step=500.0,
                format="%.0f",
            )
            default_access = BUILDING_TYPE_DEFAULTS[building_type][
                "default_accessible_pct"
            ]
            accessible_pct_ui = st.slider(
                "Accessible roof area",
                min_value=5,
                max_value=100,
                value=int(round(default_access * 100)),
                step=1,
                format="%d%%",
                help=(
                    "Share of total roof area that can host panels "
                    "(obstructions, setbacks, equipment excluded)."
                ),
            )
            accessible_pct = accessible_pct_ui / 100.0
            system_kw_input = None
            st.caption(
                f"Sizing: accessible roof × {_pct(MODULE_ARRAY_PACKING_FACTOR)} "
                "packing × vintage module W/sq ft "
                "(Fraunhofer-aligned commercial efficiency)."
            )
        else:
            size_mode = "system_kw"
            roof_sqft = None
            accessible_pct = None
            system_kw_input = st.number_input(
                "System size (kW-DC)",
                min_value=float(MIN_SYSTEM_KW),
                max_value=float(MAX_SYSTEM_KW),
                value=500.0,
                step=10.0,
                format="%.1f",
            )

        sector = st.selectbox(
            "Electricity rate sector",
            options=CUSTOMER_SECTORS,
            format_func=lambda x: x.title(),
            index=1 if building_type != "residential" else 0,
            help="Applies the matching average retail price series to generation.",
        )

        st.divider()
        st.header("Returns")
        discount_pct = st.slider(
            "Discount rate",
            min_value=0.0,
            max_value=20.0,
            value=DEFAULT_DISCOUNT_RATE * 100,
            step=0.5,
            format="%.1f%%",
            help="Discount rate applied to cash flows as of the install date.",
        )
        discount_rate = discount_pct / 100.0

        with st.expander("Operating assumptions"):
            degradation_pct = st.slider(
                "Module degradation",
                min_value=0.0,
                max_value=1.5,
                value=DEFAULT_DEGRADATION_RATE * 100,
                step=0.1,
                format="%.1f%%",
            )
            om_pct = st.slider(
                "Annual O&M",
                min_value=0.0,
                max_value=3.0,
                value=DEFAULT_OM_RATE * 100,
                step=0.1,
                format="%.1f%%",
                help="Percent of initial installed cost, charged each operating year.",
            )
            packing_pct = st.slider(
                "Array packing factor",
                min_value=50,
                max_value=100,
                value=int(round(MODULE_ARRAY_PACKING_FACTOR * 100)),
                step=1,
                format="%d%%",
                help=(
                    "Share of accessible roof covered by module footprint "
                    "(walkways, row gaps, edge clearances)."
                ),
            )
        degradation_rate = degradation_pct / 100.0
        om_rate = om_pct / 100.0
        packing_factor = packing_pct / 100.0

        st.caption(
            f"Vintage window: **{CURRENT_YEAR - LOOKBACK_YEARS}–{CURRENT_YEAR - 1}**"
        )

    try:
        df, meta = build_vintage_table(
            zip_code=zip_code,
            building_type=building_type,
            sector=sector,
            size_mode=size_mode,  # type: ignore[arg-type]
            roof_sqft=roof_sqft,
            system_kw=system_kw_input,
            accessible_pct=accessible_pct,
            discount_rate=discount_rate,
            degradation_rate=degradation_rate,
            om_rate=om_rate,
            packing_factor=packing_factor,
        )
    except (ValueError, DataLookupError) as exc:
        st.error(str(exc))
        st.info(
            "Check the ZIP code, confirm numeric inputs are within range, "
            "and ensure the `/data` seed files are present."
        )
        return
    except Exception as exc:  # noqa: BLE001
        st.error("The replay could not be completed.")
        st.caption(f"Technical detail: {exc}")
        return

    warnings: List[str] = list(meta.get("warnings") or [])
    for note in warnings:
        st.warning(note)

    state = str(meta["state"])
    best_idx = int(df["npv"].idxmax())
    best_year = int(df.loc[best_idx, "install_year"])
    best_npv = float(df.loc[best_idx, "npv"])
    latest_year = int(df["install_year"].max())
    latest_npv = float(df.loc[df["install_year"] == latest_year, "npv"].iloc[0])
    latest_kw = float(df.loc[df["install_year"] == latest_year, "system_kw"].iloc[0])
    avg_annual = float(
        (df["cumulative_savings"] / df["operating_years"].clip(lower=1)).mean()
    )

    if meta.get("size_mode") == "roof_area":
        kw_chip = (
            f"{float(meta['system_kw_min']):,.0f}–"
            f"{float(meta['system_kw_max']):,.0f} kW"
        )
        access_chip = (
            f'<span class="meta-chip">Accessible: '
            f'<b>{_pct(float(meta["accessible_pct"]))}</b></span>'
        )
    else:
        kw_chip = f"{latest_kw:,.1f} kW"
        access_chip = ""

    st.markdown(
        f'<span class="meta-chip">Market: <b>{state}</b></span>'
        f'<span class="meta-chip">System: <b>{kw_chip}</b></span>'
        f"{access_chip}"
        f'<span class="meta-chip">Rate class: <b>{str(meta["sector"]).title()}</b></span>'
        f'<span class="meta-chip">Discount: <b>{_pct(float(meta["discount_rate"]))}</b></span>'
        f'<span class="meta-chip">Yield: <b>{float(meta["production_factor"]):,.0f} kWh/kW</b></span>'
        f'<span class="meta-chip">Yield source: <b>{meta.get("production_factor_method", "state table")}</b></span>',
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Best NPV vintage",
        str(best_year),
        delta=f"{_currency(best_npv)} NPV",
        delta_color="off",
    )
    k2.metric(
        f"{latest_year} vintage NPV",
        _currency(latest_npv),
        help=f"Latest vintage system size: {latest_kw:,.1f} kW-DC",
    )
    k3.metric(
        "Avg. annual savings",
        _currency(avg_annual),
        help="Average across vintages of cumulative bill savings ÷ operating years.",
    )

    st.subheader("Vintage comparison")
    note = (
        f"Unlevered cash purchase. In roof-area mode, kW rises with commercial "
        f"module density by vintage. Capex at install; bill savings and O&M "
        f"through {CURRENT_YEAR}. Incentives and taxes excluded."
    )
    st.markdown(f'<p class="section-note">{note}</p>', unsafe_allow_html=True)
    st.dataframe(
        format_display_table(df),
        use_container_width=True,
        hide_index=True,
        height=418,
    )

    best_proj_idx = int(df["projected_npv"].idxmax())
    best_proj_year = int(df.loc[best_proj_idx, "install_year"])
    best_proj_npv = float(df.loc[best_proj_idx, "projected_npv"])

    npv1, npv2 = st.columns(2)
    with npv1:
        fig_npv = go.Figure()
        fig_npv.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=df["npv"],
                mode="lines+markers",
                name="Real NPV",
                line=dict(color=CHART_NAVY, width=2.8),
                marker=dict(size=8, color=CHART_NAVY, line=dict(width=1, color="white")),
                customdata=df[["system_kw", "module_efficiency_pct"]],
                hovertemplate=(
                    "<b>%{x}</b><br>Real NPV: %{y:$,.0f}<br>"
                    "System: %{customdata[0]:,.1f} kW<br>"
                    "Module eff.: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        fig_npv.add_trace(
            go.Scatter(
                x=[best_year],
                y=[best_npv],
                mode="markers",
                marker=dict(
                    size=14, color="#c45c26", symbol="circle-open", line=dict(width=2.5)
                ),
                hovertemplate=(
                    "<b>Best real vintage %{x}</b><br>Real NPV: %{y:$,.0f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig_npv.update_layout(
            **_chart_layout("Real NPV @ Install", "Real NPV at install")
        )
        fig_npv.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_npv, use_container_width=True)

    with npv2:
        fig_proj = go.Figure()
        fig_proj.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=df["projected_npv"],
                mode="lines+markers",
                name="Projected 10yr NPV",
                line=dict(color=CHART_GREEN, width=2.8),
                marker=dict(size=8, color=CHART_GREEN, line=dict(width=1, color="white")),
                customdata=df[["system_kw", "module_efficiency_pct"]],
                hovertemplate=(
                    "<b>%{x}</b><br>Projected 10yr NPV: %{y:$,.0f}<br>"
                    "System: %{customdata[0]:,.1f} kW<br>"
                    "Module eff.: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        fig_proj.add_trace(
            go.Scatter(
                x=[best_proj_year],
                y=[best_proj_npv],
                mode="markers",
                marker=dict(
                    size=14, color="#c45c26", symbol="circle-open", line=dict(width=2.5)
                ),
                hovertemplate=(
                    "<b>Best projected vintage %{x}</b><br>"
                    "Projected 10yr NPV: %{y:$,.0f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig_proj.update_layout(
            **_chart_layout(
                "Projected 10 year NPV @ Install",
                "Projected 10yr NPV at install",
            )
        )
        fig_proj.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_proj, use_container_width=True)

    cost_col, size_col = st.columns(2)
    with cost_col:
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=df["total_installed_cost"],
                mode="lines+markers",
                name="Installed cost",
                line=dict(color=CHART_NAVY, width=2.8),
                marker=dict(size=8, color=CHART_NAVY, line=dict(width=1, color="white")),
                customdata=df[["system_kw", "cost_per_w"]],
                hovertemplate=(
                    "<b>%{x}</b><br>Installed cost: %{y:$,.0f}<br>"
                    "System: %{customdata[0]:,.1f} kW<br>"
                    "Cost: $%{customdata[1]:.2f}/W<extra></extra>"
                ),
            )
        )
        fig_cost.update_layout(
            **_chart_layout("Installation cost by vintage", "Installed cost")
        )
        fig_cost.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_cost, use_container_width=True)

    with size_col:
        fig_size = go.Figure()
        fig_size.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=df["system_kw"],
                mode="lines+markers",
                name="System size",
                line=dict(color=CHART_GREEN, width=2.8),
                marker=dict(size=8, color=CHART_GREEN, line=dict(width=1, color="white")),
                customdata=df[["module_efficiency_pct", "module_w_per_sqft"]],
                hovertemplate=(
                    "<b>%{x}</b><br>System: %{y:,.1f} kW<br>"
                    "Module eff.: %{customdata[0]:.1f}%<br>"
                    "Density: %{customdata[1]:.1f} W/sq ft<extra></extra>"
                ),
            )
        )
        fig_size.update_layout(
            **_chart_layout(
                "System size by vintage (module density)",
                "System size (kW-DC)",
            )
        )
        fig_size.update_yaxes(tickformat=",.0f")
        st.plotly_chart(fig_size, use_container_width=True)

    avg_annual_by_vintage = df["cumulative_savings"] / df["operating_years"].clip(
        lower=1
    )

    s1, s2 = st.columns(2)
    with s1:
        fig_cum = go.Figure()
        fig_cum.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=df["cumulative_savings"],
                mode="lines+markers",
                name="Cumulative savings",
                line=dict(color=CHART_NAVY, width=2.8),
                marker=dict(size=8, color=CHART_NAVY, line=dict(width=1, color="white")),
                hovertemplate=(
                    "<b>%{x}</b><br>Cumulative savings: %{y:$,.0f}<extra></extra>"
                ),
            )
        )
        fig_cum.update_layout(
            **_chart_layout(
                "Cumulative bill savings through today",
                "Cumulative savings",
            )
        )
        fig_cum.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_cum, use_container_width=True)
    with s2:
        fig_avg = go.Figure()
        fig_avg.add_trace(
            go.Scatter(
                x=df["install_year"],
                y=avg_annual_by_vintage,
                mode="lines+markers",
                name="Avg. annual savings",
                line=dict(color=CHART_GREEN, width=2.8),
                marker=dict(size=8, color=CHART_GREEN, line=dict(width=1, color="white")),
                customdata=df[["operating_years", "cumulative_savings"]],
                hovertemplate=(
                    "<b>%{x}</b><br>Avg. annual savings: %{y:$,.0f}<br>"
                    "Operating years: %{customdata[0]:.0f}<br>"
                    "Cumulative: %{customdata[1]:$,.0f}<extra></extra>"
                ),
            )
        )
        fig_avg.update_layout(
            **_chart_layout(
                "Average annual bill savings by vintage",
                "Avg. annual savings",
            )
        )
        fig_avg.update_yaxes(tickformat="$,.0f")
        st.plotly_chart(fig_avg, use_container_width=True)

    with st.expander("Assumptions & methodology", expanded=False):
        _render_assumptions(meta)

    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()

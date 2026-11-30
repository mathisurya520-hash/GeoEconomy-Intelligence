import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


st.set_page_config(
    page_title="GeoEconomy Intelligence",
    page_icon="🌍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #f1f5f9; }
    [data-testid="stSidebar"] { background: #111c30; }
    .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #eaf3ff; }
    </style>
    """,
    unsafe_allow_html=True,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "world_bank_economic_data.csv"
OIL_DATA_PATH = BASE_DIR / "data" / "brent_oil_prices.csv"
TRADE_INDICATORS = {
    "imports_usd": "NE.IMP.GNFS.CD",
    "exports_usd": "NE.EXP.GNFS.CD",
}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


@st.cache_data
def load_oil_data():
    oil_df = pd.read_csv(OIL_DATA_PATH)
    oil_df["date"] = pd.to_datetime(oil_df["date"], errors="coerce")
    oil_df["oil_price"] = pd.to_numeric(oil_df["oil_price"], errors="coerce")
    return oil_df.dropna(subset=["date", "oil_price"]).sort_values("date")


@st.cache_data(ttl=86400, show_spinner="Loading World Bank trade data...")
def load_trade_data(country_codes, start_year=2010, end_year=2025):
    country_path = ";".join(country_codes)
    result = None

    for field, indicator_code in TRADE_INDICATORS.items():
        url = (
            f"https://api.worldbank.org/v2/country/{country_path}"
            f"/indicator/{indicator_code}"
        )
        response = requests.get(
            url,
            params={
                "format": "json",
                "date": f"{start_year}:{end_year}",
                "per_page": 2000,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Unexpected World Bank response for {indicator_code}.")

        observations = payload[1] or []
        indicator_df = pd.DataFrame(
            [
                {
                    "country": record["country"]["value"],
                    "country_code": record["countryiso3code"],
                    "year": pd.to_numeric(record["date"], errors="coerce"),
                    field: pd.to_numeric(record["value"], errors="coerce"),
                }
                for record in observations
            ],
            columns=["country", "country_code", "year", field],
        )
        result = (
            indicator_df
            if result is None
            else result.merge(
                indicator_df,
                on=["country", "country_code", "year"],
                how="outer",
            )
        )

    if result is None:
        raise ValueError("World Bank returned no trade indicators.")
    result["trade_balance_usd"] = result["exports_usd"] - result["imports_usd"]
    return result.sort_values(["country", "year"]).reset_index(drop=True)


def build_forecast_features(observations, is_oil):
    frame = observations.sort_values("time").reset_index(drop=True).copy()
    values = frame["value"]
    if is_oil:
        dates = pd.to_datetime(frame["time"])
        frame["time_index"] = np.arange(len(frame), dtype=float)
        frame["day_sin"] = np.sin(2 * np.pi * dates.dt.day_of_year / 365.25)
        frame["day_cos"] = np.cos(2 * np.pi * dates.dt.day_of_year / 365.25)
        frame["lag_1"] = values.shift(1)
        frame["lag_7"] = values.shift(7)
        frame["lag_30"] = values.shift(30)
        frame["rolling_mean_7"] = values.shift(1).rolling(7).mean()
        frame["rolling_mean_30"] = values.shift(1).rolling(30).mean()
        feature_columns = [
            "time_index", "day_sin", "day_cos", "lag_1", "lag_7",
            "lag_30", "rolling_mean_7", "rolling_mean_30",
        ]
    else:
        years = pd.to_numeric(frame["time"], errors="coerce")
        frame["time_index"] = years - years.min()
        frame["lag_1"] = values.shift(1)
        frame["rolling_mean_3"] = values.shift(1).rolling(3, min_periods=1).mean()
        feature_columns = ["time_index", "lag_1", "rolling_mean_3"]

    ready = frame.dropna(subset=feature_columns + ["value"]).copy()
    return ready, feature_columns


def future_forecast(observations, model, feature_columns, horizon, is_oil):
    history = observations.sort_values("time").reset_index(drop=True).copy()
    values = history["value"].astype(float).tolist()
    start_year = float(history["time"].iloc[0]) if not is_oil else None
    last_time = pd.to_datetime(history["time"].iloc[-1]) if is_oil else int(history["time"].iloc[-1])
    predictions = []

    for step in range(1, horizon + 1):
        if is_oil:
            forecast_time = pd.bdate_range(
                start=last_time + pd.offsets.BDay(1),
                periods=1,
            )[0]
            row = {
                "time_index": float(len(history) + step - 1),
                "day_sin": np.sin(2 * np.pi * forecast_time.day_of_year / 365.25),
                "day_cos": np.cos(2 * np.pi * forecast_time.day_of_year / 365.25),
                "lag_1": values[-1],
                "lag_7": values[-7],
                "lag_30": values[-30],
                "rolling_mean_7": float(np.mean(values[-7:])),
                "rolling_mean_30": float(np.mean(values[-30:])),
            }
            last_time = forecast_time
        else:
            forecast_time = int(last_time) + 1
            row = {
                "time_index": float(forecast_time - start_year),
                "lag_1": values[-1],
                "rolling_mean_3": float(np.mean(values[-3:])),
            }
            last_time = forecast_time

        value = float(model.predict(pd.DataFrame([row], columns=feature_columns))[0])
        values.append(value)
        predictions.append({"time": forecast_time, "value": value})

    return pd.DataFrame(predictions)


try:
    df = load_data()
    oil_df = load_oil_data()
except Exception as exc:
    st.error(f"Unable to load dataset: {exc}")
    st.stop()


def dark_layout(fig, title=None):
    fig.update_layout(
        title=title,
        paper_bgcolor="#111c30",
        plot_bgcolor="#111c30",
        font_color="#eaf3ff",
        hovermode="x unified",
    )
    return fig


def indicator_chart(data, indicator, title, y_label, scale=1):
    chart_data = data[data["indicator"] == indicator].copy()
    chart_data = chart_data.dropna(subset=["value", "year"])
    if chart_data.empty:
        st.info(f"No {indicator.lower()} data is available for the selected countries.")
        return

    chart_data["display_value"] = chart_data["value"] / scale
    fig = px.line(
        chart_data,
        x="year",
        y="display_value",
        color="country",
        markers=True,
        title=title,
        labels={
            "year": "Year",
            "display_value": y_label,
            "country": "Country",
        },
        template="plotly_dark",
    )
    dark_layout(fig)
    st.plotly_chart(fig, width="stretch")


st.sidebar.title("🌍 GeoEconomy")
st.sidebar.caption("Global Economic Intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "War & Conflict Analysis",
        "Energy & Oil Analysis",
        "Global Inflation",
        "International Trade",
        "Economic Forecasting",
        "About Project",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Russia–Ukraine Conflict Case Study")
st.sidebar.caption("World Bank Data | 2020–2025")

countries = sorted(df["country"].dropna().unique())
COUNTRY_CODES = (
    df[["country", "country_code"]]
    .dropna()
    .drop_duplicates("country")
    .set_index("country")["country_code"]
    .astype(str)
    .to_dict()
)
default_countries = [country for country in ("Germany", "India", "Russian Federation", "Ukraine", "United States") if country in countries]

if page == "Overview":
    st.title("🌍 GeoEconomy Intelligence")
    st.write("Global economic trends and the Russia–Ukraine conflict case study.")

    selected_countries = st.multiselect(
        "Countries",
        countries,
        default=default_countries,
        key="overview_countries",
    )
    if not selected_countries:
        st.warning("Select at least one country.")
        st.stop()
    filtered = df[df["country"].isin(selected_countries)].copy()

    valid_years = filtered["year"].dropna()
    latest_year = int(valid_years.max()) if not valid_years.empty else 2025

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Countries", filtered["country"].nunique())
    c2.metric("Indicators", filtered["indicator"].nunique())
    c3.metric("Analysis Period", "2020–2025")
    c4.metric("Latest Data Year", latest_year)

    st.divider()
    st.subheader("📊 Global Economic Indicators")
    st.caption("Historical World Bank observations. Country availability varies by indicator and year.")

    indicator_chart(filtered, "GDP", "GDP Comparison", "GDP (Trillion US$)", 1e12)
    indicator_chart(filtered, "Inflation", "Inflation Rate Comparison", "Inflation (%)")
    indicator_chart(filtered, "Unemployment", "Unemployment Rate Comparison", "Unemployment (%)")

    st.subheader("📋 Dataset Preview")
    st.dataframe(filtered, width="stretch", hide_index=True)
    st.caption(
        f"Total records: {len(filtered)} | "
        f"Missing indicator values: {int(filtered['value'].isna().sum())}"
    )
    st.download_button(
        "Download selected economic observations (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="world_bank_economic_observations.csv",
        mime="text/csv",
    )

elif page == "War & Conflict Analysis":
    st.title("⚔️ War & Conflict Analysis")
    st.write(
        "Explore key conflict events alongside observed economic indicators. "
        "The charts show changes over time; they do not isolate the conflict's causal effect."
    )

    st.subheader("Conflict timeline")
    timeline = [
        {
            "Date": "24 February 2022",
            "Event": "Russia launched its full-scale invasion of Ukraine.",
            "Economic context": "Escalation of a major regional conflict; energy, food, and trade risks increased.",
        },
        {
            "Date": "2 March 2022",
            "Event": "UN General Assembly adopted Resolution ES-11/1.",
            "Economic context": "The resolution demanded an end to the invasion and withdrawal of forces.",
        },
        {
            "Date": "22 July 2022",
            "Event": "Black Sea Grain Initiative was signed.",
            "Economic context": "Created a corridor for commercial food and fertilizer exports from Ukrainian ports.",
        },
        {
            "Date": "5 December 2022",
            "Event": "EU crude-oil price cap and import restrictions took effect.",
            "Economic context": "Changed routes and conditions for Russian seaborne crude trade.",
        },
        {
            "Date": "17 July 2023",
            "Event": "The Black Sea Grain Initiative was not renewed.",
            "Economic context": "Renewed uncertainty for Black Sea shipping and agricultural exports.",
        },
    ]
    for item in timeline:
        st.markdown(f"**{item['Date']} — {item['Event']}**  \n{item['Economic context']}")
    st.markdown(
        "Sources: [UN General Assembly, 2 March 2022]"
        "(https://press.un.org/en/2022/ga12407.doc.htm) · "
        "[UN Black Sea Grain Initiative]"
        "(https://www.un.org/en/black-sea-grain-initiative) · "
        "[EU Council, oil price cap]"
        "(https://www.consilium.europa.eu/en/press/press-releases/2022/12/03/russian-oil-price-cap-eu-agrees-level-of-price-cap/) · "
        "[IEA, World Energy Outlook 2022]"
        "(https://www.iea.org/reports/world-energy-outlook-2022/the-global-energy-crisis)."
    )

    st.divider()
    st.subheader("Economic indicators around the conflict")
    conflict_countries = [
        country
        for country in ("Ukraine", "Russian Federation", "Poland", "Germany", "United States")
        if country in countries
    ]
    selected_countries = st.multiselect(
        "Countries to compare",
        countries,
        default=conflict_countries,
        key="conflict_countries",
    )
    if not selected_countries:
        st.warning("Select at least one country.")
        st.stop()

    conflict_df = df[
        df["country"].isin(selected_countries)
        & df["year"].notna()
        & df["value"].notna()
    ].copy()

    ukraine_df = conflict_df[conflict_df["country"] == "Ukraine"]
    kpi_cols = st.columns(4)
    if not ukraine_df.empty:
        for position, (indicator, label, unit) in enumerate(
            [
                ("GDP", "Ukraine GDP", "US$"),
                ("Inflation", "Ukraine Inflation", "%"),
                ("Unemployment", "Ukraine Unemployment", "%"),
            ]
        ):
            observations = ukraine_df[
                ukraine_df["indicator"] == indicator
            ].sort_values("year")
            if observations.empty:
                kpi_cols[position].metric(label, "Not available")
                continue
            latest = observations.iloc[-1]
            baseline = observations[observations["year"] == 2021]
            if not baseline.empty and baseline.iloc[0]["value"] != 0:
                change_pct = (
                    latest["value"] / baseline.iloc[0]["value"] - 1
                ) * 100
                delta = f"{change_pct:+.1f}% vs 2021"
            else:
                delta = None
            if indicator == "GDP":
                value_text = f"${latest['value'] / 1e12:.2f}T"
            else:
                value_text = f"{latest['value']:.2f}{unit}"
            kpi_cols[position].metric(
                f"{label} ({int(latest['year'])})",
                value_text,
                delta,
                help="Latest observation in the local World Bank data; delta compares with 2021, not a causal estimate.",
            )
    kpi_cols[3].metric(
        "Local data coverage",
        f"{int(conflict_df['year'].min())}–{int(conflict_df['year'].max())}"
        if not conflict_df.empty
        else "Not available",
    )

    indicator_specs = [
        ("GDP", "GDP (Trillion US$)", 1e12, "GDP levels"),
        ("Inflation", "Inflation (%)", 1, "Inflation rate"),
        ("Unemployment", "Unemployment (%)", 1, "Unemployment rate"),
    ]
    for indicator, y_label, scale, chart_title in indicator_specs:
        chart_df = conflict_df[conflict_df["indicator"] == indicator].copy()
        if chart_df.empty:
            st.info(f"No {chart_title.lower()} observations are available.")
            continue
        chart_df["display_value"] = chart_df["value"] / scale
        fig = px.line(
            chart_df,
            x="year",
            y="display_value",
            color="country",
            markers=True,
            title=f"{chart_title} by country",
            labels={
                "year": "Year",
                "display_value": y_label,
                "country": "Country",
            },
            template="plotly_dark",
        )
        dark_layout(fig)
        fig.add_vline(
            x=2022,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="Invasion (2022)",
            annotation_position="top",
        )
        st.plotly_chart(fig, width="stretch")

    with st.expander("📊 View selected economic observations"):
        st.dataframe(
            conflict_df.sort_values(["country", "indicator", "year"]),
            width="stretch",
            hide_index=True,
        )
    st.download_button(
        "Download selected economic observations (CSV)",
        data=conflict_df.to_csv(index=False).encode("utf-8"),
        file_name="conflict_economic_observations.csv",
        mime="text/csv",
    )
    st.caption(
        "Source: local World Bank country-indicator dataset. Values are observed annual "
        "series and can reflect many factors besides conflict."
    )

    st.subheader("Trade and energy-market disruption context")
    st.markdown(
        "The International Energy Agency describes how the invasion sharply exacerbated "
        "an existing global energy crisis, including price volatility and a reorientation "
        "of international energy trade. "
        "[Read the IEA analysis]"
        "(https://www.iea.org/reports/world-energy-outlook-2022/the-global-energy-crisis)."
    )
    conflict_codes = tuple(
        sorted(
            COUNTRY_CODES[country]
            for country in selected_countries
            if country in COUNTRY_CODES
        )
    )
    if conflict_codes:
        try:
            conflict_trade = load_trade_data(conflict_codes)
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(f"Could not retrieve World Bank trade context: {exc}")
        else:
            conflict_trade = conflict_trade.dropna(
                subset=["imports_usd", "exports_usd"]
            )
            if conflict_trade.empty:
                st.info("No complete trade observations are available for this comparison.")
            else:
                trade_long = conflict_trade.melt(
                    id_vars=["country", "year"],
                    value_vars=["imports_usd", "exports_usd"],
                    var_name="flow",
                    value_name="value_usd",
                )
                trade_long["value_usd"] /= 1e9
                trade_long["flow"] = trade_long["flow"].map(
                    {"imports_usd": "Imports", "exports_usd": "Exports"}
                )
                trade_fig = px.line(
                    trade_long,
                    x="year",
                    y="value_usd",
                    color="country",
                    line_dash="flow",
                    markers=True,
                    title="Imports and exports of goods and services",
                    labels={
                        "year": "Year",
                        "value_usd": "US$ billions (current)",
                        "country": "Country",
                        "flow": "Trade flow",
                    },
                    template="plotly_dark",
                )
                dark_layout(trade_fig)
                trade_fig.add_vline(
                    x=2022,
                    line_dash="dash",
                    line_color="#f59e0b",
                    annotation_text="Invasion (2022)",
                    annotation_position="top",
                )
                st.plotly_chart(trade_fig, width="stretch")
                st.caption(
                    "Source: [World Bank WDI imports]"
                    "(https://data.worldbank.org/indicator/NE.IMP.GNFS.CD) and "
                    "[exports](https://data.worldbank.org/indicator/NE.EXP.GNFS.CD). "
                    "Nominal annual trade totals are descriptive and not conflict-attribution estimates."
                )

elif page == "Energy & Oil Analysis":
    st.title("🛢️ Energy & Oil Analysis")
    st.caption("Brent crude oil daily spot price, USD per barrel.")

    date_range = st.date_input(
        "Date range",
        value=(oil_df["date"].min().date(), oil_df["date"].max().date()),
        min_value=oil_df["date"].min().date(),
        max_value=oil_df["date"].max().date(),
    )
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        st.info("Select both a start and end date.")
        st.stop()
    start_date, end_date = (pd.Timestamp(value) for value in date_range)
    ranged_oil = oil_df[
        oil_df["date"].between(start_date, end_date)
    ].copy()
    if ranged_oil.empty:
        st.warning("No Brent observations are available for this date range.")
        st.stop()

    monthly_oil = (
        ranged_oil.assign(month=ranged_oil["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["oil_price"]
        .mean()
    )
    yearly_oil = (
        ranged_oil.assign(year=ranged_oil["date"].dt.year)
        .groupby("year", as_index=False)["oil_price"]
        .mean()
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest Price", f"${ranged_oil.iloc[-1]['oil_price']:.2f}/bbl")
    col2.metric("Selected-period average", f"${ranged_oil['oil_price'].mean():.2f}/bbl")
    col3.metric("Selected-period high", f"${ranged_oil['oil_price'].max():.2f}/bbl")
    col4.metric("Selected-period low", f"${ranged_oil['oil_price'].min():.2f}/bbl")

    daily_tab, monthly_tab, yearly_tab = st.tabs(
        ["Daily prices", "Monthly averages", "Yearly averages"]
    )
    with daily_tab:
        fig = px.line(
            ranged_oil,
            x="date",
            y="oil_price",
            title="Brent Crude Oil Daily Spot Price",
            labels={"date": "Date", "oil_price": "US$ per barrel"},
            template="plotly_dark",
        )
        dark_layout(fig)
        st.plotly_chart(fig, width="stretch")
        st.download_button(
            "Download filtered daily prices (CSV)",
            data=ranged_oil.to_csv(index=False).encode("utf-8"),
            file_name="brent_oil_daily_filtered.csv",
            mime="text/csv",
            key="oil_daily_download",
        )
    with monthly_tab:
        fig = px.line(
            monthly_oil,
            x="month",
            y="oil_price",
            markers=True,
            title="Brent Oil Monthly Average",
            labels={"month": "Month", "oil_price": "US$ per barrel"},
            template="plotly_dark",
        )
        dark_layout(fig)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(monthly_oil, width="stretch", hide_index=True)
    with yearly_tab:
        fig = px.bar(
            yearly_oil,
            x="year",
            y="oil_price",
            title="Brent Oil Yearly Average",
            labels={"year": "Year", "oil_price": "US$ per barrel"},
            template="plotly_dark",
        )
        dark_layout(fig)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(yearly_oil, width="stretch", hide_index=True)

    st.markdown(
        "Source: [FRED — Europe Brent Spot Price FOB (DCOILBRENTEU)]"
        "(https://fred.stlouisfed.org/series/DCOILBRENTEU). "
        "Monthly and yearly figures are arithmetic averages of available daily observations."
    )
    with st.expander("📋 View filtered daily dataset"):
        st.dataframe(ranged_oil, width="stretch", hide_index=True)

elif page == "Global Inflation":
    st.title("📈 Global Inflation")

    selected_countries = st.multiselect(
        "Countries",
        countries,
        default=default_countries,
        key="inflation_countries",
    )
    if not selected_countries:
        st.warning("Select at least one country.")
        st.stop()

    inflation_df = df[
        (df["indicator"] == "Inflation")
        & (df["country"].isin(selected_countries))
    ].dropna(subset=["value", "year"]).copy()
    if inflation_df.empty:
        st.info("No inflation data is available.")
        st.stop()

    latest_year = int(inflation_df["year"].max())
    latest_data = inflation_df[inflation_df["year"] == latest_year]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Countries", latest_data["country"].nunique())
    col2.metric("Selected Countries Avg.", f"{latest_data['value'].mean():.2f}%")
    col3.metric("Highest Inflation", f"{latest_data['value'].max():.2f}%")
    col4.metric("Lowest Inflation", f"{latest_data['value'].min():.2f}%")

    st.divider()
    st.subheader("📈 Year-wise Inflation Trends")
    fig = px.line(
        inflation_df,
        x="year",
        y="value",
        color="country",
        markers=True,
        title="Inflation Rate Comparison Across Countries",
        labels={"year": "Year", "value": "Inflation Rate (%)", "country": "Country"},
        template="plotly_dark",
    )
    dark_layout(fig)
    st.plotly_chart(fig, width="stretch")

    st.subheader(f"🌍 Country-wise Inflation Comparison ({latest_year})")
    bar_fig = px.bar(
        latest_data,
        x="country",
        y="value",
        color="country",
        text_auto=".2f",
        title=f"Inflation Rate by Country - {latest_year}",
        labels={"country": "Country", "value": "Inflation Rate (%)"},
        template="plotly_dark",
    )
    bar_fig.update_layout(showlegend=False)
    dark_layout(bar_fig)
    st.plotly_chart(bar_fig, width="stretch")

    with st.expander("📋 View Inflation Dataset"):
        st.dataframe(
            inflation_df.sort_values(["country", "year"]),
            width="stretch",
            hide_index=True,
        )

elif page == "International Trade":
    st.title("🌐 International Trade Analysis")
    st.caption(
        "World Bank imports and exports of goods and services, current US dollars. "
        "Figures are nominal and are not adjusted for inflation."
    )
    selected_countries = st.multiselect(
        "Countries",
        countries,
        default=default_countries,
        key="trade_countries",
    )
    if not selected_countries:
        st.warning("Select at least one country.")
        st.stop()

    selected_codes = tuple(sorted(COUNTRY_CODES[country] for country in selected_countries))
    try:
        trade_df = load_trade_data(selected_codes)
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Could not retrieve World Bank trade observations: {exc}")
        st.info("Check the internet connection and reload the page. Trade data is fetched from the World Bank API.")
        st.stop()

    available_years = sorted(trade_df["year"].dropna().astype(int).unique())
    if not available_years:
        st.warning("No trade observations are available for the selected countries.")
        st.stop()

    year_range = st.slider(
        "Year range",
        min_value=int(min(available_years)),
        max_value=int(max(available_years)),
        value=(int(min(available_years)), int(max(available_years))),
        key="trade_year_range",
    )
    filtered_trade = trade_df[
        trade_df["country"].isin(selected_countries)
        & trade_df["year"].between(year_range[0], year_range[1])
    ].copy()
    incomplete_rows = int(
        filtered_trade[["imports_usd", "exports_usd"]].isna().any(axis=1).sum()
    )
    complete_trade = filtered_trade.dropna(
        subset=["imports_usd", "exports_usd", "trade_balance_usd"]
    )
    if incomplete_rows:
        st.warning(
            f"{incomplete_rows} country-year row(s) have missing import or export data "
            "and are excluded from KPI totals and charts."
        )
    if complete_trade.empty:
        st.warning("No complete import/export observations are available for this filter.")
        st.stop()

    latest_year = int(complete_trade["year"].max())
    latest_trade = complete_trade[complete_trade["year"] == latest_year]
    total_imports = latest_trade["imports_usd"].sum()
    total_exports = latest_trade["exports_usd"].sum()
    total_balance = latest_trade["trade_balance_usd"].sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Imports ({latest_year})", f"${total_imports / 1e9:,.1f}B")
    k2.metric(f"Exports ({latest_year})", f"${total_exports / 1e9:,.1f}B")
    k3.metric(f"Trade Balance ({latest_year})", f"${total_balance / 1e9:,.1f}B")
    k4.metric(
        "Trade Position",
        "Surplus" if total_balance >= 0 else "Deficit",
        help="Aggregate across the selected countries; individual positions can differ.",
    )

    st.subheader("Imports and exports over time")
    trend_data = complete_trade.melt(
        id_vars=["country", "year"],
        value_vars=["imports_usd", "exports_usd"],
        var_name="flow",
        value_name="value_usd",
    )
    trend_data["flow"] = trend_data["flow"].map(
        {"imports_usd": "Imports", "exports_usd": "Exports"}
    )
    trend_fig = px.line(
        trend_data,
        x="year",
        y="value_usd",
        color="country",
        line_dash="flow",
        markers=True,
        title="Annual Imports and Exports by Country",
        labels={"year": "Year", "value_usd": "US$ (current)", "country": "Country", "flow": "Trade flow"},
        template="plotly_dark",
    )
    dark_layout(trend_fig)
    st.plotly_chart(trend_fig, width="stretch")

    left, right = st.columns(2)
    with left:
        comparison_fig = px.bar(
            latest_trade.melt(
                id_vars=["country"],
                value_vars=["imports_usd", "exports_usd"],
                var_name="flow",
                value_name="value_usd",
            ).assign(
                flow=lambda data: data["flow"].map(
                    {"imports_usd": "Imports", "exports_usd": "Exports"}
                )
            ),
            x="country",
            y="value_usd",
            color="flow",
            barmode="group",
            title=f"Imports vs Exports ({latest_year})",
            labels={"country": "Country", "value_usd": "US$ (current)", "flow": "Trade flow"},
            template="plotly_dark",
        )
        dark_layout(comparison_fig)
        st.plotly_chart(comparison_fig, width="stretch")
    with right:
        balance_fig = px.bar(
            latest_trade,
            x="country",
            y="trade_balance_usd",
            color=latest_trade["trade_balance_usd"].ge(0).map(
                {True: "Surplus", False: "Deficit"}
            ),
            title=f"Trade Surplus / Deficit ({latest_year})",
            labels={
                "country": "Country",
                "trade_balance_usd": "Trade balance (US$)",
                "color": "Position",
            },
            template="plotly_dark",
        )
        dark_layout(balance_fig)
        st.plotly_chart(balance_fig, width="stretch")

    st.caption(
        "Trade balance = exports of goods and services − imports of goods and services. "
        "Missing observations are excluded, never interpreted as zero."
    )
    st.download_button(
        "Download filtered trade data (CSV)",
        data=filtered_trade.to_csv(index=False).encode("utf-8"),
        file_name="world_bank_trade_data.csv",
        mime="text/csv",
    )
    with st.expander("📋 View trade dataset"):
        st.dataframe(
            filtered_trade.sort_values(["country", "year"], ascending=[True, False]),
            width="stretch",
            hide_index=True,
        )
    st.markdown(
        "Source: [World Bank World Development Indicators — Imports "
        "(NE.IMP.GNFS.CD)](https://data.worldbank.org/indicator/NE.IMP.GNFS.CD) "
        "and [Exports (NE.EXP.GNFS.CD)]"
        "(https://data.worldbank.org/indicator/NE.EXP.GNFS.CD)."
    )

elif page == "Economic Forecasting":
    st.title("🔮 Economic Forecasting")
    st.warning(
        "Forecasts are experimental extrapolations, not reliable predictions or causal estimates. "
        "Annual macroeconomic series in this project contain only a few observations."
    )
    target = st.selectbox(
        "Forecast target",
        ["GDP", "Inflation", "Unemployment", "Brent crude oil"],
    )
    is_oil = target == "Brent crude oil"
    if is_oil:
        observations = oil_df[["date", "oil_price"]].rename(
            columns={"date": "time", "oil_price": "value"}
        )
        observations["time"] = pd.to_datetime(observations["time"], errors="coerce")
        observations["value"] = pd.to_numeric(observations["value"], errors="coerce")
        observations = observations.dropna(subset=["time", "value"])
        group_label = "Brent crude oil"
        unit = "Price (US$/barrel)"
        horizon_label = "Forecast horizon (business days)"
        horizon_max = 30
    else:
        selected_country = st.selectbox("Country", countries)
        observations = df[
            (df["indicator"] == target)
            & (df["country"] == selected_country)
        ][["year", "value"]].rename(columns={"year": "time"})
        observations["time"] = pd.to_numeric(observations["time"], errors="coerce")
        observations["value"] = pd.to_numeric(observations["value"], errors="coerce")
        observations = observations.dropna(subset=["time", "value"])
        observations = observations.groupby("time", as_index=False)["value"].mean()
        group_label = selected_country
        unit = {
            "GDP": "GDP (US$, current)",
            "Inflation": "Inflation (%)",
            "Unemployment": "Unemployment (%)",
        }[target]
        horizon_label = "Forecast horizon (years)"
        horizon_max = 5

    observations = observations.sort_values("time").reset_index(drop=True)
    horizon = st.slider(
        horizon_label,
        min_value=1,
        max_value=horizon_max,
        value=min(3, horizon_max),
    )
    if len(observations) < (35 if is_oil else 5):
        st.warning(
            "Not enough complete historical observations to train and evaluate the selected target."
        )
        st.stop()

    feature_frame, feature_columns = build_forecast_features(observations, is_oil)
    if len(feature_frame) < 4:
        st.warning("Not enough usable lagged observations after preprocessing.")
        st.stop()

    st.subheader("Exploratory data overview")
    first_time, last_time = observations["time"].iloc[[0, -1]]
    stat1, stat2, stat3, stat4 = st.columns(4)
    stat1.metric("Observed records", f"{len(observations):,}")
    stat2.metric(
        "Rows excluded by lag window",
        f"{len(observations) - len(feature_frame):,}",
        help="Early rows are omitted when lag and rolling features are unavailable.",
    )
    stat3.metric(
        "Historical range",
        f"{pd.Timestamp(first_time).date()} – {pd.Timestamp(last_time).date()}"
        if is_oil
        else f"{int(first_time)} – {int(last_time)}",
    )
    stat4.metric("Latest observed value", f"{observations['value'].iloc[-1]:,.2f}")

    historical_fig = px.line(
        observations,
        x="time",
        y="value",
        title=f"Historical {target} — {group_label}",
        labels={"time": "Date" if is_oil else "Year", "value": unit},
        template="plotly_dark",
    )
    dark_layout(historical_fig)
    st.plotly_chart(historical_fig, width="stretch")
    with st.expander("Preprocessing and engineered features"):
        st.markdown(
            "- Rows are sorted chronologically, converted to numeric values, and incomplete rows are dropped.\n"
            "- Validation uses a chronological holdout; later observations are never randomly mixed into training.\n"
            "- Features include time, prior observations, and rolling averages. Oil prices also use calendar seasonality and 1-, 7-, and 30-observation lags."
        )
        st.write("Model inputs:", ", ".join(feature_columns))
        st.dataframe(observations.describe().T, width="stretch")

    test_size = min(max(2, int(np.ceil(len(feature_frame) * 0.2))), len(feature_frame) - 2)
    split_index = len(feature_frame) - test_size
    train_features = feature_frame.iloc[:split_index]
    test_features = feature_frame.iloc[split_index:]
    if len(train_features) < 2:
        st.warning("At least two training rows and two chronological test rows are needed.")
        st.stop()

    model_factories = {
        "Linear Regression": lambda: LinearRegression(),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }
    fitted_models = {}
    metric_rows = []
    comparison_frames = []
    for model_name, factory in model_factories.items():
        model = factory()
        model.fit(train_features[feature_columns], train_features["value"])
        predictions = model.predict(test_features[feature_columns])
        actual = test_features["value"].to_numpy(dtype=float)
        rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
        fitted_models[model_name] = model
        metric_rows.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(actual, predictions),
                "RMSE": rmse,
                "R²": r2_score(actual, predictions) if len(actual) >= 3 else np.nan,
                "Train observations": len(train_features),
                "Test observations": len(test_features),
            }
        )
        comparison_frames.append(
            pd.DataFrame(
                {
                    "time": test_features["time"].values,
                    "value": predictions,
                    "series": f"{model_name} prediction",
                }
            )
        )
    comparison_frames.append(
        pd.DataFrame(
            {
                "time": test_features["time"].values,
                "value": test_features["value"].values,
                "series": "Actual",
            }
        )
    )
    metrics_df = pd.DataFrame(metric_rows)
    best_model_name = str(metrics_df.sort_values("RMSE").iloc[0]["Model"])

    st.subheader("Chronological holdout: actual vs predicted")
    st.dataframe(metrics_df, width="stretch", hide_index=True)
    st.caption(
        "Metrics are calculated only on the held-out tail of the history. R² is shown only "
        "when the test set has at least three observations; with short annual series, even "
        "available scores are highly uncertain."
    )
    comparison_fig = px.line(
        pd.concat(comparison_frames, ignore_index=True),
        x="time",
        y="value",
        color="series",
        markers=True,
        title="Held-out actual values vs model predictions",
        labels={"time": "Date" if is_oil else "Year", "value": unit, "series": "Series"},
        template="plotly_dark",
    )
    dark_layout(comparison_fig)
    st.plotly_chart(comparison_fig, width="stretch")

    selected_model_name = st.selectbox(
        "Model for future forecast",
        ["Lowest validation RMSE", *model_factories.keys()],
        index=0,
    )
    if selected_model_name == "Lowest validation RMSE":
        selected_model_name = best_model_name
    final_model = model_factories[selected_model_name]()
    final_model.fit(feature_frame[feature_columns], feature_frame["value"])
    forecast_frame = future_forecast(
        observations,
        final_model,
        feature_columns,
        horizon,
        is_oil,
    )
    forecast_frame["series"] = "Forecast"
    historical_plot = observations[["time", "value"]].copy()
    historical_plot["series"] = "Historical observation"
    future_fig = px.line(
        pd.concat([historical_plot, forecast_frame], ignore_index=True),
        x="time",
        y="value",
        color="series",
        markers=True,
        title=f"{target} forecast — {group_label} ({selected_model_name})",
        labels={"time": "Date" if is_oil else "Year", "value": unit, "series": "Series"},
        template="plotly_dark",
    )
    dark_layout(future_fig)
    st.plotly_chart(future_fig, width="stretch")
    st.caption(
        "Future values are model-generated estimates. Brent forecast dates use weekdays and "
        "do not adjust for market holidays. The Random Forest cannot extrapolate outside "
        "the historical target range."
        if selected_model_name == "Random Forest"
        else "Future values are model-generated estimates, not observed values or reliable predictions."
    )
    st.download_button(
        "Download future forecast (CSV)",
        data=forecast_frame[["time", "value"]].to_csv(index=False).encode("utf-8"),
        file_name="economic_forecast.csv",
        mime="text/csv",
    )
    with st.expander("📋 View forecast values"):
        st.dataframe(forecast_frame[["time", "value"]], width="stretch", hide_index=True)

else:
    st.title("ℹ️ About Project")
    st.markdown(
        """
        **GeoEconomy Intelligence** is an interactive academic case study of
        macroeconomic, trade, and energy-market indicators around the
        Russia–Ukraine conflict.

        ### Objectives
        - Compare GDP, inflation, unemployment, trade flows, and Brent oil prices.
        - Explore changes before and after the February 2022 invasion without
          presenting descriptive correlations as causal effects.
        - Demonstrate transparent time-series validation and communicate forecast
          uncertainty and data limitations.

        ### Research questions
        1. How did the observed indicators change across selected countries and years?
        2. How did imports, exports, and trade balances vary over the available period?
        3. What historical patterns are visible in Brent crude prices?
        4. How do simple models perform on a chronological holdout, and how uncertain
           are their forward estimates?

        ### Dataset sources
        - [World Bank World Development Indicators](https://data.worldbank.org/):
          GDP, inflation, unemployment, and goods-and-services imports/exports.
          Trade data is retrieved from the public World Bank API and cached for a day.
        - [FRED — Europe Brent Spot Price FOB (DCOILBRENTEU)](https://fred.stlouisfed.org/series/DCOILBRENTEU):
          local daily-price CSV; refer to the dataset for its exact date coverage.
        - Conflict chronology references are linked on the War & Conflict Analysis page.

        ### Methodology
        - Clean numeric fields and dates; exclude unavailable values instead of
          substituting zero.
        - Aggregate daily oil observations to monthly/yearly arithmetic averages.
        - Calculate trade balance as exports minus imports (current US$).
        - Compare Linear Regression and Random Forest using a chronological
          train/test split, reporting MAE and RMSE and R² only when the test set
          contains enough observations. Future estimates are separately labeled.

        ### Limitations
        - Local macroeconomic observations cover a small set of countries and a
          short annual period; model scores and forecasts are therefore unstable.
        - Trade values are nominal current US dollars, not inflation-adjusted;
          annual totals are not measures of bilateral trade.
        - A before/after chart cannot identify the conflict's causal impact.
          Other events, policy changes, and measurement revisions also affect
          these indicators.
        - Brent business-day forecasts do not account for market holidays.
        - MySQL appears in the proposed technology stack but is not connected to
          the current Streamlit app.

        ### Technologies
        Python, Streamlit, Pandas, NumPy, Plotly, scikit-learn, and the World Bank
        Indicators API.

        ### Future enhancements
        Add longer historical panels, source-specific bilateral trade data,
        inflation-adjusted measures, uncertainty intervals, model backtesting
        across rolling origins, and a documented optional MySQL data store.
        """
    )

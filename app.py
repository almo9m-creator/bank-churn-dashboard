

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bank Customer Retention",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# DESIGN SYSTEM
# ============================================================

ACCENT = "#2A78D6"
NEUTRAL = "#C9CCC8"
BACKGROUND = "#F6F6F3"
CARD = "#FFFFFF"
TEXT = "#1D1C1A"
MUTED = "#6B6A64"
BORDER = "#E4E2DA"

GOOD = "#0A6E0A"
WARNING = "#A66B00"
BAD = "#B42323"

TARGET = 15.0

AGE_GROUPS = [
    "18-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+"
]

TENURE_GROUPS = [
    "0-2 Years",
    "3-5 Years",
    "6-8 Years",
    "9+ Years"
]

PLOT_CONFIG = {
    "displayModeBar": False,
    "responsive": True
}


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F6F6F3;
    color: #1D1C1A;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    font-size: 2rem !important;
    font-weight: 750 !important;
    letter-spacing: -0.035em;
    color: #1D1C1A !important;
}

h2, h3 {
    font-weight: 650 !important;
    color: #1D1C1A !important;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E4E2DA;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E4E2DA;
    border-radius: 10px;
    padding: 18px 15px;
    min-height: 120px;
}

[data-testid="stMetricLabel"] {
    color: #6B6A64;
    font-size: 12px;
}

[data-testid="stMetricValue"] {
    color: #1D1C1A;
    font-size: 30px;
    font-weight: 700;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 10px;
    background-color: #FFFFFF;
    border-color: #E4E2DA;
}

.stPlotlyChart {
    background-color: #FFFFFF;
    border-radius: 8px;
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

[data-testid="stCaptionContainer"] {
    color: #6B6A64;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD PREPARED DATA
# ============================================================

@st.cache_data
def load_data(path, modified_time):

    data = pd.read_csv(path)

    data["age_group"] = pd.Categorical(
        data["age_group"],
        categories=AGE_GROUPS,
        ordered=True
    )

    data["tenure_group"] = pd.Categorical(
        data["tenure_group"],
        categories=TENURE_GROUPS,
        ordered=True
    )

    return data


DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "prepared_bank_data.csv"
)

if not DATA_PATH.exists():
    st.error("Prepared dataset not found.")
    st.stop()

df = load_data(
    str(DATA_PATH),
    DATA_PATH.stat().st_mtime_ns
)


# ============================================================
# FORMATTING FUNCTIONS
# ============================================================

def format_percent(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def format_ratio(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.2f}x"


def format_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.0f}"


# ============================================================
# KPI CALCULATION
# ============================================================

def calculate_kpis(data):

    total = len(data)

    churned = int(data["churn"].sum())

    rate = data["churn"].mean() * 100

    balance = data.loc[
        data["churn"] == 1,
        "balance"
    ].sum()

    active_rate = data.loc[
        data["active_member"] == 1,
        "churn"
    ].mean() * 100

    inactive_rate = data.loc[
        data["active_member"] == 0,
        "churn"
    ].mean() * 100

    if (
        pd.notna(active_rate)
        and pd.notna(inactive_rate)
        and active_rate > 0
    ):
        ratio = inactive_rate / active_rate

    else:
        ratio = np.nan

    return {
        "total": total,
        "churned": churned,
        "rate": rate,
        "balance": balance,
        "active_rate": active_rate,
        "inactive_rate": inactive_rate,
        "ratio": ratio,
        "gap": rate - TARGET
    }


# ============================================================
# PERFORMANCE STATUS
# ============================================================

def get_status(rate):

    if pd.isna(rate):
        return "N/A"

    if rate <= TARGET:
        return "On Track"

    if rate <= TARGET * 1.25:
        return "Watch"

    return "Action Needed"


def status_color(status):

    colors = {
        "On Track": GOOD,
        "Watch": WARNING,
        "Action Needed": BAD,
        "N/A": MUTED
    }

    return colors.get(status, MUTED)


# ============================================================
# GROUP ANALYSIS
# ============================================================

def churn_summary(data, column):

    summary = (
        data.groupby(column, observed=True)["churn"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    summary.columns = [
        column,
        "Customers",
        "Churned",
        "Churn Rate"
    ]

    summary["Churn Rate"] *= 100

    total_churned = data["churn"].sum()

    if total_churned > 0:

        summary["Churn Share"] = (
            summary["Churned"]
            / total_churned
            * 100
        )

    else:

        summary["Churn Share"] = np.nan

    summary["Gap vs Target"] = (
        summary["Churn Rate"] - TARGET
    )

    summary["Status"] = (
        summary["Churn Rate"].apply(get_status)
    )

    return summary


# ============================================================
# COMMON PLOTLY STYLING
# ============================================================

def style_figure(fig, height=340):

    fig.update_layout(
        template="plotly_white",
        height=height,

        paper_bgcolor=CARD,
        plot_bgcolor=CARD,

        font=dict(
            family="Inter, Arial, sans-serif",
            color=TEXT,
            size=13
        ),

        margin=dict(
            l=25,
            r=35,
            t=25,
            b=25
        ),

        showlegend=False,

        bargap=0.38,

        hoverlabel=dict(
            bgcolor="white",
            font_size=13
        )
    )

    return fig


# ============================================================
# REUSABLE BAR CHART
# ============================================================

def create_bar_chart(
    data,
    column,
    horizontal=False,
    highlight="max",
    sort_values=False
):

    summary = churn_summary(data, column)

    if sort_values:

        summary = summary.sort_values(
            "Churn Rate",
            ascending=False
        )

    summary = summary.reset_index(drop=True)

    if highlight == "min":

        highlight_index = (
            summary["Churn Rate"].idxmin()
        )

    else:

        highlight_index = (
            summary["Churn Rate"].idxmax()
        )

    colors = [
        ACCENT if i == highlight_index else NEUTRAL
        for i in summary.index
    ]

    labels = summary[column].astype(str).tolist()

    values = summary["Churn Rate"].tolist()

    custom_data = summary[[
        "Customers",
        "Churned",
        "Churn Share"
    ]].to_numpy()

    hover_template = (
        "Churn rate: %{text}<br>"
        "Customers: %{customdata[0]:,.0f}<br>"
        "Churned: %{customdata[1]:,.0f}<br>"
        "Share of churn: %{customdata[2]:.1f}%"
        "<extra></extra>"
    )

    if horizontal:

        fig = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,

                text=[
                    f"{v:.1f}%" for v in values
                ],

                textposition="outside",
                cliponaxis=False,
                customdata=custom_data,

                hovertemplate=(
                    "%{y}<br>" + hover_template
                )
            )
        )

        fig.add_vline(
            x=TARGET,
            line_color="#777777",
            line_dash="dash",
            annotation_text="15% target",
            annotation_position="top right"
        )

        fig.update_xaxes(
            range=[0, 115],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticksuffix="%",
            gridcolor="#ECEBE6",
            title=None
        )

        fig.update_yaxes(
            type="category",
            autorange="reversed",
            showgrid=False
        )

    else:

        fig = go.Figure(
            go.Bar(
                x=labels,
                y=values,

                marker_color=colors,

                text=[
                    f"{v:.1f}%" for v in values
                ],

                textposition="outside",
                cliponaxis=False,

                customdata=custom_data,

                hovertemplate=(
                    "%{x}<br>" + hover_template
                )
            )
        )

        fig.add_hline(
            y=TARGET,
            line_color="#777777",
            line_dash="dash",
            annotation_text="15% target",
            annotation_position="top right"
        )

        fig.update_yaxes(
            range=[0, 115],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticksuffix="%",
            gridcolor="#ECEBE6",
            title=None
        )

        fig.update_xaxes(
            type="category",
            showgrid=False
        )

    return style_figure(fig), summary


# ============================================================
# HEATMAP CHART
# ============================================================

def create_heatmap(data, row_column, col_column):

    rates = pd.pivot_table(
        data,
        values="churn",
        index=row_column,
        columns=col_column,
        aggfunc="mean",
        observed=True
    ) * 100

    counts = pd.pivot_table(
        data,
        values="customer_id",
        index=row_column,
        columns=col_column,
        aggfunc="count",
        observed=True
    )

    counts = counts.reindex(
        index=rates.index,
        columns=rates.columns
    )

    row_labels = rates.index.astype(str).tolist()
    column_labels = rates.columns.astype(str).tolist()

    fig = go.Figure(
        go.Heatmap(
            z=rates.to_numpy(),
            x=column_labels,
            y=row_labels,

            customdata=counts.to_numpy(),

            colorscale=[
                [0.0, "#E6F0FC"],
                [0.3, "#86B6EF"],
                [0.6, "#2A78D6"],
                [1.0, "#104281"]
            ],

            zmin=0,
            zmax=100,

            xgap=3,
            ygap=3,

            colorbar=dict(
                title="Churn %",
                ticksuffix="%"
            ),

            hovertemplate=(
                "%{y} / %{x}<br>"
                "Churn rate: %{z:.1f}%<br>"
                "Customers: %{customdata:,.0f}"
                "<extra></extra>"
            )
        )
    )

    for i, row in enumerate(row_labels):

        for j, column in enumerate(column_labels):

            value = rates.iloc[i, j]

            if pd.notna(value):

                fig.add_annotation(
                    x=column,
                    y=row,
                    text=f"{value:.1f}%",
                    showarrow=False,

                    font=dict(
                        color=(
                            "white"
                            if value >= 55
                            else "#173C64"
                        ),
                        size=13
                    )
                )

    fig.update_xaxes(type="category")

    fig.update_yaxes(
        type="category",
        autorange="reversed"
    )

    return style_figure(fig, height=340)


# ============================================================
# BOX PLOT
# ============================================================

def create_boxplot(data, column):

    fig = go.Figure()

    for status, color in [
        ("Stayed", NEUTRAL),
        ("Churned", ACCENT)
    ]:

        values = data.loc[
            data["churn_status"] == status,
            column
        ]

        if not values.empty:

            fig.add_trace(
                go.Box(
                    y=values,
                    name=status,
                    marker_color=color,
                    line_color=color,
                    boxpoints="outliers"
                )
            )

    fig.update_yaxes(
        gridcolor="#ECEBE6",
        tickformat=",.0f"
    )

    return style_figure(fig, height=340)


# ============================================================
# CUSTOMER SEGMENTATION
# ============================================================

def create_segments(data):

    definitions = [
        ["country", "activity_status"],
        ["products_number", "activity_status"],
        ["age_group"],
        ["products_number"],
        ["country", "products_number"],
        ["age_group", "activity_status"]
    ]

    results = []

    for columns in definitions:

        grouped = (
            data.groupby(
                columns,
                observed=True
            )["churn"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        grouped["Segment"] = grouped.apply(
            lambda row: " / ".join(
                f"{col.replace('_', ' ').title()}: "
                f"{row[col]}"
                for col in columns
            ),
            axis=1
        )

        grouped = grouped.rename(
            columns={
                "count": "Customers",
                "sum": "Churned",
                "mean": "Churn Rate"
            }
        )

        grouped["Churn Rate"] *= 100

        results.append(
            grouped[[
                "Segment",
                "Customers",
                "Churned",
                "Churn Rate"
            ]]
        )

    segments = pd.concat(
        results,
        ignore_index=True
    )

    total_churned = data["churn"].sum()

    segments["Churn Share"] = (
        segments["Churned"] / total_churned * 100
        if total_churned > 0
        else np.nan
    )

    segments["Gap vs Target"] = (
        segments["Churn Rate"] - TARGET
    )

    segments["Status"] = (
        segments["Churn Rate"].apply(get_status)
    )

    return segments


# ============================================================
# TABLE CONFIGURATION
# ============================================================

def show_segment_table(data):

    st.dataframe(
        data,
        hide_index=True,
        use_container_width=True,

        column_config={

            "Segment": st.column_config.TextColumn(
                "Customer Segment",
                width="large"
            ),

            "Customers": st.column_config.NumberColumn(
                format="%d"
            ),

            "Churned": st.column_config.NumberColumn(
                format="%d"
            ),

            "Churn Rate": st.column_config.NumberColumn(
                format="%.1f%%"
            ),

            "Churn Share": st.column_config.NumberColumn(
                format="%.1f%%"
            ),

            "Gap vs Target": st.column_config.NumberColumn(
                format="%.1f pp"
            )
        }
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Customer Retention")

st.sidebar.caption(
    "Bank Customer Churn Dashboard"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Deep Dive Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.header("Filters")

countries = sorted(
    df["country"].unique().tolist()
)

products = sorted(
    df["products_number"].unique().tolist()
)

genders = sorted(
    df["gender"].unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Country",
    countries,
    default=countries,
    key="countries"
)

selected_ages = st.sidebar.multiselect(
    "Age Group",
    AGE_GROUPS,
    default=AGE_GROUPS,
    key="ages"
)

selected_products = st.sidebar.multiselect(
    "Number of Products",
    products,
    default=products,
    key="products"
)

selected_genders = st.sidebar.multiselect(
    "Gender",
    genders,
    default=genders,
    key="genders"
)


# ============================================================
# APPLY FILTERS
# ============================================================

filtered_df = df[
    df["country"].isin(selected_countries)
    & df["age_group"].isin(selected_ages)
    & df["products_number"].isin(selected_products)
    & df["gender"].isin(selected_genders)
].copy()

if filtered_df.empty:

    st.warning(
        "No customers match your filters. "
        "Please change the selected filters."
    )

    st.stop()

st.sidebar.divider()

st.sidebar.metric(
    "Customers in scope",
    f"{len(filtered_df):,}"
)

st.sidebar.caption(
    f"{len(filtered_df) / len(df) * 100:.1f}% "
    "of the complete dataset"
)

st.sidebar.caption(
    "Educational churn target: 15%"
)

kpis = calculate_kpis(filtered_df)

segments = create_segments(filtered_df)


# ============================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ============================================================



# ============================================================
# UPGRADED DASHBOARD DESIGN SYSTEM
# ============================================================

from html import escape as html_escape

st.markdown("""
<style>

/* KPI layout */

.churn-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin: 18px 0 12px;
}

.churn-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E4E2DA;
    border-radius: 12px;
    padding: 17px 15px;
    min-height: 165px;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
}

.churn-kpi-label {
    color: #6B6A64;
    font-size: 11px;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    min-height: 34px;
}

.churn-kpi-value {
    font-size: 32px;
    font-weight: 750;
    color: #1D1C1A;
    letter-spacing: -0.035em;
    line-height: 1.25;
    margin: 7px 0;
    font-variant-numeric: tabular-nums;
}

.churn-kpi-comparison {
    font-size: 12px;
    font-weight: 600;
    color: #4D525A;
    margin-top: 6px;
}

.churn-kpi-note {
    font-size: 11px;
    color: #6B6A64;
    line-height: 1.5;
    margin-top: 5px;
}

/* Status badges */

.churn-badge {
    display: inline-flex;
    align-items: center;
    width: fit-content;
    gap: 6px;
    font-size: 11px;
    line-height: 1.4;
    font-weight: 650;
    padding: 4px 9px;
    border-radius: 30px;
    white-space: nowrap;
}

.churn-badge::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
}

.churn-badge-good {
    color: #0A6E0A;
    background: #E3F2E3;
}

.churn-badge-watch {
    color: #7A5000;
    background: #FBEFD2;
}

.churn-badge-bad {
    color: #B42323;
    background: #FBE3E3;
}

/* KPI comparison bar */

.churn-progress {
    width: 100%;
    height: 6px;
    background: #ECEEEB;
    border-radius: 5px;
    position: relative;
    margin-top: 12px;
}

.churn-progress-fill {
    height: 6px;
    background: #2A78D6;
    border-radius: 5px;
}

.churn-target-marker {
    position: absolute;
    top: -3px;
    height: 12px;
    width: 2px;
    background: #303030;
}

/* Management insight cards */

.churn-insight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
    margin-top: 16px;
}

.churn-insight-card {
    background: white;
    border: 1px solid #E4E2DA;
    border-radius: 12px;
    padding: 20px;
    box-sizing: border-box;
}

.churn-insight-category {
    font-size: 11px;
    font-weight: 650;
    color: #6B6A64;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
}

.churn-insight-title {
    font-size: 19px;
    font-weight: 700;
    color: #1D1C1A;
    margin-bottom: 12px;
    line-height: 1.35;
}

.churn-insight-rate {
    font-size: 34px;
    font-weight: 750;
    color: #2A78D6;
    letter-spacing: -0.03em;
}

.churn-insight-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 18px 0;
    padding: 13px 0;
    border-top: 1px solid #E4E2DA;
    border-bottom: 1px solid #E4E2DA;
}

.churn-insight-metric-label {
    font-size: 11px;
    color: #6B6A64;
}

.churn-insight-metric-value {
    font-size: 20px;
    font-weight: 700;
    color: #1D1C1A;
}

.churn-insight-text {
    font-size: 13px;
    color: #4D525A;
    line-height: 1.65;
    margin: 8px 0;
}

.churn-insight-action {
    border-left: 3px solid #2A78D6;
    padding-left: 12px;
    margin-top: 14px;
    color: #1D1C1A;
    font-size: 13px;
    line-height: 1.65;
}

/* Priority table */

.churn-table-wrapper {
    overflow-x: auto;
    background: white;
    border: 1px solid #E4E2DA;
    border-radius: 12px;
    margin: 15px 0;
}

.churn-priority-table {
    border-collapse: collapse;
    width: 100%;
    min-width: 760px;
    font-size: 13px;
}

.churn-priority-table th {
    text-align: left;
    background: #F6F6F3;
    color: #6B6A64;
    padding: 13px 12px;
    font-size: 11px;
    font-weight: 650;
    text-transform: uppercase;
}

.churn-priority-table td {
    border-top: 1px solid #E4E2DA;
    padding: 13px 12px;
    color: #1D1C1A;
    vertical-align: middle;
}

.churn-priority-table td:first-child {
    font-weight: 600;
}

.churn-priority-table tr:hover td {
    background: #FAFAF8;
}

@media (max-width: 600px) {

    .churn-kpi-grid {
        grid-template-columns: 1fr;
    }

    .churn-insight-grid {
        grid-template-columns: 1fr;
    }

    .churn-kpi-value {
        font-size: 28px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# STATUS BADGE
# ============================================================

def render_badge(status):

    classes = {
        "On Track": "churn-badge-good",
        "Watch": "churn-badge-watch",
        "Action Needed": "churn-badge-bad"
    }

    css_class = classes.get(status)

    if css_class is None:
        return ""

    return (
        f'<span class="churn-badge {css_class}">'
        f'{html_escape(status)}</span>'
    )


# ============================================================
# KPI COMPARISON TEXT
# ============================================================

def comparison_text(gap, suffix):

    if abs(gap) < 0.000001:
        return "At target"

    if gap > 0:
        return f"{abs(gap):,.2f} {suffix} above target"

    return f"{abs(gap):,.2f} {suffix} below target"


# ============================================================
# CREATE INDIVIDUAL KPI CARD
# ============================================================

def make_kpi_card(
    label,
    value,
    comparison,
    note,
    badge="",
    progress=None,
    target_marker=None
):

    progress_html = ""

    if progress is not None:

        progress = max(0, min(100, float(progress)))

        marker_html = ""

        if target_marker is not None:

            marker_html = (
                f'<div class="churn-target-marker" '
                f'style="left:{target_marker}%"></div>'
            )

        progress_html = (
            '<div class="churn-progress">'
            f'<div class="churn-progress-fill" '
            f'style="width:{progress}%"></div>'
            f'{marker_html}'
            '</div>'
        )

    return f"""
<div class="churn-kpi-card">
<div class="churn-kpi-label">{html_escape(str(label))}</div>
{badge}
<div class="churn-kpi-value">{html_escape(str(value))}</div>
<div class="churn-kpi-comparison">
{html_escape(str(comparison))}
</div>
<div class="churn-kpi-note">{html_escape(str(note))}</div>
{progress_html}
</div>
"""


# ============================================================
# RENDER FIVE KPI CARDS
# ============================================================

def render_kpi_cards(data, full_data, kpis):

    total = kpis["total"]
    churned = kpis["churned"]
    churn_rate = kpis["rate"]
    balance = kpis["balance"]
    ratio = kpis["ratio"]

    status = get_status(churn_rate)

    scope_share = total / len(full_data) * 100

    target_count = int(
        np.floor(total * TARGET / 100)
    )

    count_gap = churned - target_count

    balance_total = data["balance"].sum()

    balance_share = (
        balance / balance_total * 100
        if balance_total > 0
        else np.nan
    )

    # -------------------------------
    # KPI 1: TOTAL CUSTOMERS
    # -------------------------------

    card1 = make_kpi_card(
        label="Total Customers",
        value=f"{total:,}",
        comparison=f"{scope_share:.1f}% of complete dataset",
        note=f"Full dataset: {len(full_data):,} customers",
        progress=scope_share
    )

    # -------------------------------
    # KPI 2: CHURN RATE
    # -------------------------------

    card2 = make_kpi_card(
        label="Churn Rate",
        value=f"{churn_rate:.2f}%",
        comparison=comparison_text(
            churn_rate - TARGET,
            "pp"
        ),
        note=f"Educational target: {TARGET:.0f}%",
        badge=render_badge(status),
        progress=churn_rate,
        target_marker=TARGET
    )

    # -------------------------------
    # KPI 3: CHURNED CUSTOMERS
    # -------------------------------

    if count_gap > 0:

        count_comparison = (
            f"{count_gap:,} above target count"
        )

    elif count_gap < 0:

        count_comparison = (
            f"{abs(count_gap):,} below target count"
        )

    else:

        count_comparison = "At target count"

    card3 = make_kpi_card(
        label="Churned Customers",
        value=f"{churned:,}",
        comparison=count_comparison,
        note=(
            f"Target scenario: maximum "
            f"{target_count:,} exits"
        ),
        badge=render_badge(status)
    )

    # -------------------------------
    # KPI 4: CHURNED BALANCE
    # -------------------------------

    balance_comparison = (
        f"{balance_share:.1f}% of recorded balance"
        if pd.notna(balance_share)
        else "Balance share unavailable"
    )

    card4 = make_kpi_card(
        label="Churned Customer Balance",
        value=f"{balance / 1e6:,.2f}M",
        comparison=balance_comparison,
        note="Recorded balance; not confirmed financial loss",
        progress=(
            balance_share
            if pd.notna(balance_share)
            else None
        )
    )

    # -------------------------------
    # KPI 5: INACTIVE / ACTIVE RATIO
    # -------------------------------

    ratio_comparison = (
        f"{format_percent(kpis['inactive_rate'])} inactive"
        f" vs {format_percent(kpis['active_rate'])} active"
    )

    card5 = make_kpi_card(
        label="Inactive / Active Churn Ratio",
        value=format_ratio(ratio),
        comparison=ratio_comparison,
        note="1.00x represents equal observed churn rates"
    )

    cards = (
        card1 + card2 + card3 + card4 + card5
    )

    html = (
        '<div class="churn-kpi-grid">'
        + cards
        + '</div>'
    )

    st.markdown(
        html,
        unsafe_allow_html=True
    )

    st.caption(
        "Status thresholds: On Track ≤ 15% | "
        "Watch > 15% to 18.75% | "
        "Action Needed > 18.75%. "
        "The target and thresholds are educational assumptions. "
        "Neutral KPIs have no status badge."
    )

    st.caption(
        "The dataset does not specify an observation period "
        "or currency. The balance KPI is not a measure "
        "of confirmed financial loss."
    )


# ============================================================
# MANAGEMENT SEGMENT ANALYSIS
# ============================================================

def management_summary(data, columns):

    summary = (
        data.groupby(columns, observed=True)["churn"]
        .agg(
            Customers="size",
            Churned="sum"
        )
        .reset_index()
    )

    summary["Rate"] = (
        summary["Churned"]
        / summary["Customers"]
        * 100
    )

    total_churned = data["churn"].sum()

    summary["Share"] = (
        summary["Churned"]
        / total_churned
        * 100
        if total_churned > 0
        else np.nan
    )

    summary["Gap"] = summary["Rate"] - TARGET

    return summary


# ============================================================
# EXTRACT PRIORITY SEGMENTS
# ============================================================

def extract_management_priorities(
    data,
    minimum_size=50
):

    priorities = []

    def eligible_groups(columns):

        table = management_summary(
            data,
            columns
        )

        return table[
            (table["Customers"] >= minimum_size)
            & (table["Rate"] > TARGET)
        ].copy()

    # --------------------------------------------------------
    # PRIORITY 1: PRODUCT COUNT AND ACTIVITY
    # Largest number of observed exits
    # --------------------------------------------------------

    product_activity = eligible_groups([
        "products_number",
        "activity_status"
    ])

    if not product_activity.empty:

        row = product_activity.sort_values(
            ["Churned", "Rate"],
            ascending=False
        ).iloc[0]

        products = int(row["products_number"])
        activity = str(row["activity_status"])

        if activity == "Inactive":

            action = (
                "Investigate barriers to engagement and "
                "product usage. Test a targeted reactivation "
                "campaign against a control group."
            )

        else:

            action = (
                "Investigate service issues, complaints "
                "and product experience among this segment."
            )

        priorities.append({
            "category": "Largest product-activity churn concentration",
            "segment": f"{products} product(s) / {activity}",
            "customers": int(row["Customers"]),
            "churned": int(row["Churned"]),
            "rate": float(row["Rate"]),
            "share": float(row["Share"]),
            "gap": float(row["Gap"]),
            "reason": (
                f"This group accounts for "
                f"{row['Share']:.1f}% of all observed exits "
                "in the selected population."
            ),
            "action": action,
            "measure": (
                "Campaign response, engagement and "
                "subsequent churn rate."
            )
        })

    # --------------------------------------------------------
    # PRIORITY 2: COUNTRY AND ACTIVITY
    # Largest number of observed exits
    # --------------------------------------------------------

    country_activity = eligible_groups([
        "country",
        "activity_status"
    ])

    if not country_activity.empty:

        row = country_activity.sort_values(
            ["Churned", "Rate"],
            ascending=False
        ).iloc[0]

        country = str(row["country"])
        activity = str(row["activity_status"])

        priorities.append({
            "category": "Priority market segment",
            "segment": f"{country} / {activity}",
            "customers": int(row["Customers"]),
            "churned": int(row["Churned"]),
            "rate": float(row["Rate"]),
            "share": float(row["Share"]),
            "gap": float(row["Gap"]),
            "reason": (
                f"Observed churn is {row['Gap']:.1f} "
                "percentage points above the educational target."
            ),
            "action": (
                f"Investigate customer experience in "
                f"{country}, including service quality, "
                "product suitability and engagement barriers. "
                "Account for differences in customer composition."
            ),
            "measure": (
                "Service complaints, customer feedback, "
                "engagement and subsequent churn."
            )
        })

    # --------------------------------------------------------
    # PRIORITY 3: HIGHEST PRODUCT CHURN RATE
    # --------------------------------------------------------

    products_table = eligible_groups([
        "products_number"
    ])

    if not products_table.empty:

        row = products_table.sort_values(
            ["Rate", "Churned"],
            ascending=False
        ).iloc[0]

        products = int(row["products_number"])

        priorities.append({
            "category": "Highest observed product churn",
            "segment": f"{products} banking product(s)",
            "customers": int(row["Customers"]),
            "churned": int(row["Churned"]),
            "rate": float(row["Rate"]),
            "share": float(row["Share"]),
            "gap": float(row["Gap"]),
            "reason": (
                "This product-count group has the highest "
                "observed churn rate among eligible "
                "product-count groups."
            ),
            "action": (
                "Review product suitability, fees, complaints "
                "and account closure reasons. Validate this "
                "pattern before changing product strategy."
            ),
            "measure": (
                "Product-level complaints, usage, "
                "closure reasons and retention outcomes."
            )
        })

    # --------------------------------------------------------
    # PRIORITY 4: AGE GROUP
    # Highest observed churn rate
    # --------------------------------------------------------

    age_table = eligible_groups([
        "age_group"
    ])

    if not age_table.empty:

        row = age_table.sort_values(
            ["Rate", "Churned"],
            ascending=False
        ).iloc[0]

        age = str(row["age_group"])

        priorities.append({
            "category": "Highest observed age-group churn",
            "segment": f"Age group {age}",
            "customers": int(row["Customers"]),
            "churned": int(row["Churned"]),
            "rate": float(row["Rate"]),
            "share": float(row["Share"]),
            "gap": float(row["Gap"]),
            "reason": (
                f"The group has an observed churn rate "
                f"of {row['Rate']:.1f}%."
            ),
            "action": (
                "Investigate unmet financial needs, customer "
                "experience and accessibility. Improve services "
                "without restricting access on the basis of age."
            ),
            "measure": (
                "Customer feedback, accessibility indicators "
                "and subsequent retention."
            )
        })

    return priorities


# ============================================================
# BUILD MANAGEMENT INSIGHT CARD
# ============================================================

def make_insight_card(item):

    badge = render_badge(
        get_status(item["rate"])
    )

    return f"""
<div class="churn-insight-card">

<div class="churn-insight-category">
{html_escape(item["category"])}
</div>

<div class="churn-insight-title">
{html_escape(item["segment"])}
</div>

{badge}

<div class="churn-insight-rate">
{item["rate"]:.1f}%
</div>

<div class="churn-insight-text">
{item["gap"]:+.1f} percentage points vs 15% target
</div>

<div class="churn-insight-metrics">

<div>
<div class="churn-insight-metric-label">Customers</div>
<div class="churn-insight-metric-value">
{item["customers"]:,}
</div>
</div>

<div>
<div class="churn-insight-metric-label">Churned</div>
<div class="churn-insight-metric-value">
{item["churned"]:,}
</div>
</div>

<div>
<div class="churn-insight-metric-label">Churn Share</div>
<div class="churn-insight-metric-value">
{item["share"]:.1f}%
</div>
</div>

</div>

<div class="churn-insight-text">
<strong>Why investigate?</strong><br>
{html_escape(item["reason"])}
</div>

<div class="churn-insight-action">
<strong>Recommended action</strong><br>
{html_escape(item["action"])}
</div>

<div class="churn-insight-text">
<strong>Measure success:</strong><br>
{html_escape(item["measure"])}
</div>

</div>
"""


# ============================================================
# BUILD PRIORITY TABLE WITH STATUS BADGES
# ============================================================

def render_priority_table(priorities):

    ordered = sorted(
        priorities,
        key=lambda item: (
            item["churned"],
            item["rate"]
        ),
        reverse=True
    )

    rows = ""

    for i, item in enumerate(ordered, start=1):

        badge = render_badge(
            get_status(item["rate"])
        )

        rows += f"""
<tr>
<td>{i}</td>
<td>{html_escape(item["segment"])}</td>
<td>{item["customers"]:,}</td>
<td>{item["churned"]:,}</td>
<td>{item["rate"]:.1f}%</td>
<td>{item["share"]:.1f}%</td>
<td>{item["gap"]:+.1f} pp</td>
<td>{badge}</td>
</tr>
"""

    table = f"""
<div class="churn-table-wrapper">

<table class="churn-priority-table">

<thead>
<tr>
<th>Rank</th>
<th>Priority Segment</th>
<th>Customers</th>
<th>Churned</th>
<th>Churn Rate</th>
<th>Churn Share</th>
<th>Target Gap</th>
<th>Status</th>
</tr>
</thead>

<tbody>
{rows}
</tbody>

</table>

</div>
"""

    st.markdown(
        table,
        unsafe_allow_html=True
    )


# ============================================================
# FINAL MANAGEMENT INSIGHTS SECTION
# ============================================================

def render_management_insights(
    data,
    minimum_size=50
):

    st.divider()

    st.header(
        "Priority Segments & Retention Actions"
    )

    st.caption(
        "From descriptive evidence to management decisions"
    )

    priorities = extract_management_priorities(
        data,
        minimum_size
    )

    if not priorities:

        st.info(
            "No eligible segments exceed the target "
            "under the current filters and minimum size."
        )

        return

    total_churned = int(data["churn"].sum())

    largest = max(
        priorities,
        key=lambda item: item["churned"]
    )

    highest = max(
        priorities,
        key=lambda item: item["rate"]
    )

    # Executive insight

    st.markdown(
        f"""
**Management takeaway**

- **Largest churn concentration among selected priorities:**
  {largest['segment']} accounts for
  {largest['churned']:,} of {total_churned:,} observed exits
  ({largest['share']:.1f}%).

- **Highest observed rate among selected priorities:**
  {highest['segment']} has a churn rate of
  {highest['rate']:.1f}%.

- Investigate both the volume of churn and the severity
  of churn before allocating retention resources.
"""
    )

    # Detailed management cards

    ordered = sorted(
        priorities,
        key=lambda item: item["churned"],
        reverse=True
    )

    cards_html = "".join(
        make_insight_card(item)
        for item in ordered
    )

    st.markdown(
        '<div class="churn-insight-grid">'
        + cards_html
        + '</div>',
        unsafe_allow_html=True
    )

    # Summary table

    st.subheader(
        "Retention Action Priorities"
    )

    st.caption(
        f"Sorted by observed churn count. "
        f"Minimum segment size: {minimum_size} customers."
    )

    render_priority_table(priorities)

    # Target scenario

    target_count = int(
        np.floor(len(data) * TARGET / 100)
    )

    reduction = max(
        0,
        total_churned - target_count
    )

    st.markdown(
        f"""
### Decision objective

To reach the educational churn target of **{TARGET:.0f}%**
in an equally sized customer population, observed exits
would need to be no higher than **{target_count:,}**.

This corresponds to **{reduction:,} fewer exits**
relative to the selected dataset.
"""
    )

    with st.expander(
        "Interpretation & Decision Rules"
    ):

        st.markdown("""
- Churn rate measures severity within a segment.
- Churn share measures contribution to all observed exits.
- Segment counts and shares overlap and must not be added.
- Minimum segment size is an exploratory filter,
  not proof of statistical significance.
- High observed churn does not prove a causal relationship.
- Recommended actions are hypotheses to investigate
  and test, not proven solutions.
- The target scenario is illustrative, not a forecast.
- Collect customer feedback, closure reasons and
  time-based outcomes before evaluating interventions.
        """)



if page == "Executive Overview":

    st.title(
        "Why Are Our Customers Leaving?"
    )

    st.caption(
        "Customer Churn & Retention Analysis "
        "for the Customer Retention Manager"
    )

    st.write(
        "Identify customer segments with elevated churn "
        "and prioritize retention interventions."
    )

    # --------------------------------------------------------
    # FIVE KPI CARDS
    # --------------------------------------------------------


    # Upgraded KPI cards

    render_kpi_cards(
        filtered_df,
        df,
        kpis
    )

    st.divider()

    # CHART 1: NUMBER OF PRODUCTS

    with st.container(border=True):

        product_fig, product_summary = create_bar_chart(
            filtered_df,
            "products_number",
            highlight="min"
        )

        lowest_product = product_summary.loc[
            product_summary["Churn Rate"].idxmin()
        ]

        largest_loss = product_summary.loc[
            product_summary["Churned"].idxmax()
        ]

        st.subheader(
            f"Customers with "
            f"{int(lowest_product['products_number'])} "
            f"product(s) have the lowest churn: "
            f"{lowest_product['Churn Rate']:.1f}%"
        )

        st.caption(
            "Churn rate by number of banking products"
        )

        st.plotly_chart(
            product_fig,
            use_container_width=True,
            config=PLOT_CONFIG
        )

        st.write(
            f"**Key insight:** Customers with "
            f"{int(largest_loss['products_number'])} "
            f"product(s) account for "
            f"{largest_loss['Churned']:,.0f} exits "
            "in the selected population."
        )

        st.caption(
            "Investigate product suitability, customer "
            "experience, fees and complaints."
        )

    # --------------------------------------------------------
    # CHARTS 2 & 3: ACTIVITY AND COUNTRY
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            activity_fig, activity_summary = create_bar_chart(
                filtered_df,
                "activity_status"
            )

            ratio = kpis["ratio"]

            if pd.notna(ratio) and ratio >= 1:

                activity_title = (
                    f"Inactive customers churn "
                    f"{ratio:.2f}x as often"
                )

            elif pd.notna(ratio):

                activity_title = (
                    f"Inactive churn is "
                    f"{ratio:.2f}x active churn"
                )

            else:

                activity_title = (
                    "Churn by customer activity"
                )

            st.subheader(activity_title)

            st.caption(
                "Active vs inactive customers"
            )

            st.plotly_chart(
                activity_fig,
                use_container_width=True,
                config=PLOT_CONFIG
            )

            st.write(
                f"**Inactive:** "
                f"{format_percent(kpis['inactive_rate'])}"
                f" | **Active:** "
                f"{format_percent(kpis['active_rate'])}"
            )

            st.caption(
                "Investigate disengagement and test "
                "customer reactivation campaigns."
            )

    with right:

        with st.container(border=True):

            country_fig, country_summary = create_bar_chart(
                filtered_df,
                "country",
                horizontal=True,
                sort_values=True
            )

            top_country = country_summary.loc[
                country_summary["Churn Rate"].idxmax()
            ]

            st.subheader(
                f"{top_country['country']} has the "
                f"highest churn: "
                f"{top_country['Churn Rate']:.1f}%"
            )

            st.caption(
                "Churn rate by country"
            )

            st.plotly_chart(
                country_fig,
                use_container_width=True,
                config=PLOT_CONFIG
            )

            st.write(
                f"**{top_country['country']}:** "
                f"{top_country['Churned']:,.0f} exits "
                f"from "
                f"{top_country['Customers']:,.0f} customers."
            )

            st.caption(
                "Investigate market and customer "
                "composition differences."
            )

    # --------------------------------------------------------
    # CHART 4: AGE GROUP
    # --------------------------------------------------------

    with st.container(border=True):

        age_fig, age_summary = create_bar_chart(
            filtered_df,
            "age_group"
        )

        top_age = age_summary.loc[
            age_summary["Churn Rate"].idxmax()
        ]

        largest_age = age_summary.loc[
            age_summary["Churned"].idxmax()
        ]

        st.subheader(
            f"Customers aged "
            f"{top_age['age_group']} "
            f"have the highest churn: "
            f"{top_age['Churn Rate']:.1f}%"
        )

        st.caption(
            "Churn rate by customer age group"
        )

        st.plotly_chart(
            age_fig,
            use_container_width=True,
            config=PLOT_CONFIG
        )

        st.write(
            f"**Key insight:** The "
            f"{largest_age['age_group']} age group "
            f"accounts for "
            f"{largest_age['Churned']:,.0f} exits."
        )

        st.caption(
            "Investigate customer needs and service "
            "experience across age groups without "
            "restricting access based on age."
        )

    # --------------------------------------------------------
    # PRIORITY SEGMENTS TABLE
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Priority Customer Segments to Investigate"
    )

    st.caption(
        "Consider both churn severity and the "
        "number of customers lost."
    )

    t1, t2 = st.columns(2)

    with t1:

        minimum_size = st.selectbox(
            "Minimum segment size",
            [10, 25, 50, 100, 200],
            index=2,
            key="overview_minimum"
        )

    with t2:

        sort_by = st.selectbox(
            "Sort priority segments by",
            [
                "Churned",
                "Churn Rate",
                "Churn Share",
                "Gap vs Target"
            ],
            key="overview_sort"
        )

    priority_table = segments[
        (segments["Customers"] >= minimum_size)
        & (segments["Churn Rate"] > TARGET)
    ].sort_values(
        sort_by,
        ascending=False
    ).head(10)

    if priority_table.empty:

        st.info(
            "No segments match the current "
            "priority criteria."
        )

    else:

        show_segment_table(priority_table)

    st.caption(
        "Segments overlap. Churn counts and shares "
        "must not be added together. A minimum group "
        "size does not establish statistical significance."
    )

    # --------------------------------------------------------
    # TARGET GAP SCENARIO
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Retention Target Scenario"
    )

    target_count = int(
        np.floor(
            kpis["total"] * TARGET / 100
        )
    )

    required_reduction = max(
        0,
        kpis["churned"] - target_count
    )

    a, b, c = st.columns(3)

    a.metric(
        "Current Churn",
        format_percent(kpis["rate"])
    )

    b.metric(
        "Educational Target",
        f"{TARGET:.0f}%"
    )

    c.metric(
        "Fewer Churns Required",
        f"{required_reduction:,}"
    )

    target_fig = go.Figure(
        go.Bar(
            x=[kpis["rate"]],
            y=["Current churn"],
            orientation="h",
            marker_color=ACCENT,
            text=[format_percent(kpis["rate"])],
            textposition="outside",
            cliponaxis=False
        )
    )

    target_fig.add_vline(
        x=TARGET,
        line_width=3,
        line_color=TEXT,
        annotation_text="15% target"
    )

    target_fig.update_xaxes(
        range=[0, 115],
        tickvals=[0, 20, 40, 60, 80, 100],
        ticksuffix="%",
        gridcolor="#ECEBE6"
    )

    st.plotly_chart(
        style_figure(target_fig, height=180),
        use_container_width=True,
        config=PLOT_CONFIG
    )

    st.caption(
        "Illustrative target scenario with a fixed "
        "customer population. This is not a forecast."
    )




    # FINAL DATA-DRIVEN MANAGEMENT INSIGHTS

    render_management_insights(
        filtered_df,
        minimum_size=minimum_size
    )


# ============================================================
# PAGE 2: DEEP DIVE ANALYSIS
# ============================================================

else:

    st.title(
        "Customer Churn — Deep Dive"
    )

    st.caption(
        "Combined Segment and Customer Characteristics Analysis"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Customers in Scope",
        f"{kpis['total']:,}"
    )

    b.metric(
        "Churn Rate",
        format_percent(kpis["rate"])
    )

    c.metric(
        "Churned Customers",
        f"{kpis['churned']:,}"
    )

    st.divider()

    # --------------------------------------------------------
    # TWO HEATMAPS
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader(
                "Country × Activity Status"
            )

            st.caption(
                "Where does disengagement coincide "
                "with higher churn?"
            )

            st.plotly_chart(
                create_heatmap(
                    filtered_df,
                    "country",
                    "activity_status"
                ),
                use_container_width=True,
                config=PLOT_CONFIG
            )

    with right:

        with st.container(border=True):

            st.subheader(
                "Products × Activity Status"
            )

            st.caption(
                "Combined product and activity segments"
            )

            st.plotly_chart(
                create_heatmap(
                    filtered_df,
                    "products_number",
                    "activity_status"
                ),
                use_container_width=True,
                config=PLOT_CONFIG
            )

    st.caption(
        "Hover over heatmap cells to see the sample size. "
        "Interpret small groups cautiously."
    )

    # --------------------------------------------------------
    # TWO BOX PLOTS
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader(
                "Account Balance Distribution"
            )

            st.caption(
                "Stayed versus churned customers"
            )

            st.plotly_chart(
                create_boxplot(
                    filtered_df,
                    "balance"
                ),
                use_container_width=True,
                config=PLOT_CONFIG
            )

            medians = filtered_df.groupby(
                "churn_status"
            )["balance"].median()

            st.write(
                f"Median stayed balance: "
                f"{format_number(medians.get('Stayed', np.nan))}"
            )

            st.write(
                f"Median churned balance: "
                f"{format_number(medians.get('Churned', np.nan))}"
            )

    with right:

        with st.container(border=True):

            st.subheader(
                "Credit Score Distribution"
            )

            st.caption(
                "Stayed versus churned customers"
            )

            st.plotly_chart(
                create_boxplot(
                    filtered_df,
                    "credit_score"
                ),
                use_container_width=True,
                config=PLOT_CONFIG
            )

            medians = filtered_df.groupby(
                "churn_status"
            )["credit_score"].median()

            st.write(
                f"Median stayed score: "
                f"{format_number(medians.get('Stayed', np.nan))}"
            )

            st.write(
                f"Median churned score: "
                f"{format_number(medians.get('Churned', np.nan))}"
            )

    # --------------------------------------------------------
    # ADDITIONAL VARIABLE EXPLORER
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Explore Customer Characteristics"
    )

    variables = {
        "Gender": "gender",
        "Tenure": "tenure_group",
        "Credit Card": "credit_card_status",
        "Balance Status": "balance_status",
        "Age Group": "age_group",
        "Country": "country",
        "Number of Products": "products_number",
        "Activity Status": "activity_status"
    }

    selected_variable = st.selectbox(
        "Select customer characteristic",
        list(variables.keys())
    )

    column = variables[selected_variable]

    with st.container(border=True):

        extra_fig, extra_summary = create_bar_chart(
            filtered_df,
            column,
            horizontal=True,
            sort_values=True
        )

        top_group = extra_summary.loc[
            extra_summary["Churn Rate"].idxmax()
        ]

        st.subheader(
            f"{top_group[column]} has the highest "
            f"observed churn: "
            f"{top_group['Churn Rate']:.1f}%"
        )

        st.plotly_chart(
            extra_fig,
            use_container_width=True,
            config=PLOT_CONFIG
        )

        with st.expander(
            "View underlying statistics"
        ):

            st.dataframe(
                extra_summary,
                use_container_width=True,
                hide_index=True
            )

    # --------------------------------------------------------
    # CUSTOMER SEGMENT EXPLORER
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Customer Segment Explorer"
    )

    a, b, c = st.columns(3)

    with a:

        minimum_size = st.selectbox(
            "Minimum customers",
            [10, 25, 50, 100, 200],
            index=2,
            key="deep_minimum"
        )

    with b:

        minimum_rate = st.slider(
            "Minimum churn rate (%)",
            min_value=0,
            max_value=100,
            value=15
        )

    with c:

        sort_by = st.selectbox(
            "Sort by",
            [
                "Churned",
                "Churn Rate",
                "Churn Share",
                "Gap vs Target"
            ],
            key="deep_sort"
        )

    explored_segments = segments[
        (segments["Customers"] >= minimum_size)
        & (segments["Churn Rate"] >= minimum_rate)
    ].sort_values(
        sort_by,
        ascending=False
    )

    show_segment_table(
        explored_segments
    )

    st.caption(
        "Segments may overlap. High observed churn "
        "in small groups should be interpreted cautiously."
    )

    st.download_button(
        label="Download Segment Analysis",
        data=explored_segments.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="customer_segments.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # DATA QUALITY REPORT
    # --------------------------------------------------------

    st.divider()

    with st.expander(
        "Data Quality & Preprocessing"
    ):

        original_columns = [
            "customer_id",
            "credit_score",
            "country",
            "gender",
            "age",
            "tenure",
            "balance",
            "products_number",
            "credit_card",
            "active_member",
            "estimated_salary",
            "churn"
        ]

        original = df[original_columns]

        q1, q2, q3 = st.columns(3)

        q1.metric(
            "Missing Values",
            int(original.isnull().sum().sum())
        )

        q2.metric(
            "Duplicate Rows",
            int(original.duplicated().sum())
        )

        q3.metric(
            "Duplicate IDs",
            int(df["customer_id"].duplicated().sum())
        )

        quality_report = pd.DataFrame({
            "Column": original.columns,
            "Data Type": original.dtypes.astype(str).values,
            "Missing Values": original.isnull().sum().values,
            "Unique Values": original.nunique().values
        })

        st.dataframe(
            quality_report,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("""
        **Preprocessing decisions**

        - Original customer records are preserved.
        - Valid zero balances are retained.
        - Outliers are not automatically removed.
        - Age and tenure groups are derived.
        - Binary values receive readable labels.
        - No class balancing is applied.
        - No machine learning model is used.
        """)


# ============================================================
# COMMON FOOTER
# ============================================================

st.divider()

st.caption(
    "Source: Bank Customer Churn Prediction dataset. "
    "Educational target: 15%. "
    "Results reflect the selected customer population. "
    "Associations do not establish causal relationships. "
    "Observation period and currency are unspecified."
)


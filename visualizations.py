"""
visualizations.py
-----------------
All 5 required charts for the InsightForge BI dashboard.
Returns Plotly figures — used directly in Streamlit.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


COLORS = {
    "primary":   "#4F46E5",
    "secondary": "#06B6D4",
    "success":   "#10B981",
    "warning":   "#F59E0B",
    "danger":    "#EF4444",
    "purple":    "#8B5CF6",
    "palette":   ["#4F46E5", "#06B6D4", "#10B981", "#F59E0B"],
}

LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=13, color="#374151"),
    margin=dict(l=10, r=10, t=50, b=10),
    legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#E5E7EB", borderwidth=1),
)


def fig_sales_trend(df: pd.DataFrame) -> go.Figure:
    """1. Monthly sales trend over time."""
    monthly = (
        df.groupby("YearMonth")["Sales"]
        .sum()
        .reset_index()
        .sort_values("YearMonth")
    )
    monthly["MA3"] = monthly["Sales"].rolling(3, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["YearMonth"], y=monthly["Sales"],
        name="Monthly Sales", mode="lines",
        line=dict(color=COLORS["primary"], width=1.5),
        fill="tozeroy", fillcolor="rgba(79,70,229,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=monthly["YearMonth"], y=monthly["MA3"],
        name="3-Month MA", mode="lines",
        line=dict(color=COLORS["warning"], width=2.5, dash="dot"),
    ))

    # Show every 6th label to avoid clutter
    labels = monthly["YearMonth"].tolist()
    tick_vals = labels[::6]

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Sales Trend Over Time", font=dict(size=16, color="#111827")),
        xaxis=dict(
            tickvals=tick_vals, ticktext=tick_vals,
            tickangle=-35, gridcolor="#F3F4F6", showgrid=True,
        ),
        yaxis=dict(title="Total Sales", gridcolor="#F3F4F6"),
        hovermode="x unified",
    )
    return fig


def fig_product_performance(df: pd.DataFrame) -> go.Figure:
    """2. Product performance comparison (sales + satisfaction)."""
    prod = df.groupby("Product").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
        Count=("Sales", "count"),
    ).reset_index().sort_values("Total_Sales", ascending=True)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Total Sales by Product", "Avg Satisfaction by Product"),
        horizontal_spacing=0.15,
    )

    # Horizontal bar — total sales
    fig.add_trace(go.Bar(
        y=prod["Product"], x=prod["Total_Sales"],
        orientation="h", name="Total Sales",
        marker_color=COLORS["palette"],
        text=[f"{v:,.0f}" for v in prod["Total_Sales"]],
        textposition="outside",
    ), row=1, col=1)

    # Satisfaction dot plot
    sat = prod.sort_values("Avg_Satisfaction")
    fig.add_trace(go.Scatter(
        x=sat["Avg_Satisfaction"], y=sat["Product"],
        mode="markers+text",
        marker=dict(size=18, color=COLORS["secondary"], symbol="circle"),
        text=[f"{v:.2f}" for v in sat["Avg_Satisfaction"]],
        textposition="middle right",
        name="Avg Satisfaction",
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Product Performance Analysis", font=dict(size=16, color="#111827")),
        showlegend=False,
        height=340,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F3F4F6")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_regional_analysis(df: pd.DataFrame) -> go.Figure:
    """3. Regional sales analysis — choropleth-style bar + heatmap."""
    reg = df.groupby("Region").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Sales=("Sales", "mean"),
        Transactions=("Sales", "count"),
        Avg_Satisfaction=("Customer_Satisfaction", "mean"),
    ).reset_index()

    prod_region = df.pivot_table(
        index="Product", columns="Region", values="Sales", aggfunc="sum"
    ).round(0)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Total Sales by Region", "Product × Region Heatmap"),
        horizontal_spacing=0.12,
    )

    colors_sorted = [COLORS["palette"][i] for i in range(len(reg))]
    fig.add_trace(go.Bar(
        x=reg["Region"], y=reg["Total_Sales"],
        marker_color=colors_sorted,
        text=[f"{v:,.0f}" for v in reg["Total_Sales"]],
        textposition="outside",
        name="Total Sales",
    ), row=1, col=1)

    fig.add_trace(go.Heatmap(
        z=prod_region.values,
        x=prod_region.columns.tolist(),
        y=prod_region.index.tolist(),
        colorscale="Blues",
        text=[[f"{v:,.0f}" for v in row] for row in prod_region.values],
        texttemplate="%{text}",
        showscale=True,
        colorbar=dict(len=0.8, thickness=12),
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Regional Sales Analysis", font=dict(size=16, color="#111827")),
        showlegend=False,
        height=360,
    )
    return fig


def fig_customer_demographics(df: pd.DataFrame) -> go.Figure:
    """4. Customer demographics — age distribution + gender split."""
    age_bins = [18, 25, 35, 45, 55, 65, 70]
    age_labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-69"]
    df["Age_Bin"] = pd.cut(df["Customer_Age"], bins=age_bins, labels=age_labels, right=False)

    age_gender = df.groupby(["Age_Bin", "Customer_Gender"], observed=True)["Sales"].sum().reset_index()
    gender_counts = df["Customer_Gender"].value_counts()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sales by Age Group & Gender", "Gender Split"),
        column_widths=[0.65, 0.35],
        specs=[[{"type": "xy"}, {"type": "domain"}]],
        horizontal_spacing=0.1,
    )

    for gender, color in [("Female", COLORS["primary"]), ("Male", COLORS["secondary"])]:
        gdata = age_gender[age_gender["Customer_Gender"] == gender]
        fig.add_trace(go.Bar(
            x=gdata["Age_Bin"].astype(str), y=gdata["Sales"],
            name=gender, marker_color=color,
            text=[f"{v:,.0f}" for v in gdata["Sales"]],
            textposition="outside",
        ), row=1, col=1)

    fig.add_trace(go.Pie(
        labels=gender_counts.index,
        values=gender_counts.values,
        marker_colors=[COLORS["primary"], COLORS["secondary"]],
        hole=0.55,
        textinfo="label+percent",
        showlegend=False,
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Customer Demographics & Segmentation", font=dict(size=16, color="#111827")),
        barmode="group",
        height=360,
    )
    return fig


def fig_satisfaction_analysis(df: pd.DataFrame) -> go.Figure:
    """5. Customer satisfaction deep-dive — violin + trend."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Satisfaction Distribution by Product", "Satisfaction Trend (Monthly Avg)"),
        horizontal_spacing=0.12,
    )

    for i, prod in enumerate(sorted(df["Product"].unique())):
        subset = df[df["Product"] == prod]["Customer_Satisfaction"]
        fig.add_trace(go.Violin(
            y=subset, name=prod,
            box_visible=True, meanline_visible=True,
            line_color=COLORS["palette"][i],
            fillcolor=COLORS["palette"][i],
            opacity=0.6,
        ), row=1, col=1)

    monthly_sat = (
        df.groupby("YearMonth")["Customer_Satisfaction"]
        .mean()
        .reset_index()
        .sort_values("YearMonth")
    )
    labels = monthly_sat["YearMonth"].tolist()
    tick_vals = labels[::6]

    fig.add_trace(go.Scatter(
        x=monthly_sat["YearMonth"],
        y=monthly_sat["Customer_Satisfaction"],
        mode="lines+markers",
        line=dict(color=COLORS["purple"], width=2),
        marker=dict(size=4),
        name="Avg Satisfaction",
    ), row=1, col=2)

    # Reference line at mean
    mean_sat = df["Customer_Satisfaction"].mean()
    fig.add_hline(y=mean_sat, line_dash="dot", line_color="#9CA3AF",
                  annotation_text=f"Mean: {mean_sat:.2f}", row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Customer Satisfaction Analysis", font=dict(size=16, color="#111827")),
        showlegend=False,
        height=380,
    )
    fig.update_xaxes(
        tickvals=tick_vals, ticktext=tick_vals, tickangle=-35, row=1, col=2
    )
    return fig


def get_all_figures(df: pd.DataFrame) -> dict:
    return {
        "sales_trend":        fig_sales_trend(df),
        "product_performance": fig_product_performance(df),
        "regional_analysis":  fig_regional_analysis(df),
        "demographics":       fig_customer_demographics(df),
        "satisfaction":       fig_satisfaction_analysis(df),
    }


if __name__ == "__main__":
    from data_loader import load_sales_data
    df = load_sales_data("sales_data.csv")
    figs = get_all_figures(df)
    print(f"Generated {len(figs)} charts:")
    for name in figs:
        print(f"  - {name}: {type(figs[name]).__name__}")

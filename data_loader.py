"""
data_loader.py
--------------
Loads and preprocesses sales_data.csv, computing all key statistics
used by the RAG knowledge base and visualizations.
"""

import pandas as pd
import numpy as np


def load_sales_data(filepath: str = "sales_data.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%B")
    df["Quarter"] = df["Date"].dt.quarter
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    return df


def compute_summary_statistics(df: pd.DataFrame) -> dict:
    """Return a rich dict of pre-computed stats for the knowledge base."""
    stats = {}

    # ── Overall sales ──────────────────────────────────────────────────────
    stats["total_sales"] = int(df["Sales"].sum())
    stats["avg_sales"] = round(df["Sales"].mean(), 2)
    stats["median_sales"] = round(df["Sales"].median(), 2)
    stats["std_sales"] = round(df["Sales"].std(), 2)
    stats["min_sales"] = int(df["Sales"].min())
    stats["max_sales"] = int(df["Sales"].max())
    stats["total_transactions"] = len(df)
    stats["date_range"] = f"{df['Date'].min().date()} to {df['Date'].max().date()}"

    # ── By product ────────────────────────────────────────────────────────
    prod = df.groupby("Product")["Sales"].agg(["sum", "mean", "count"]).round(2)
    stats["by_product"] = prod.to_dict()
    stats["top_product"] = prod["sum"].idxmax()
    stats["bottom_product"] = prod["sum"].idxmin()

    # ── By region ─────────────────────────────────────────────────────────
    reg = df.groupby("Region")["Sales"].agg(["sum", "mean", "count"]).round(2)
    stats["by_region"] = reg.to_dict()
    stats["top_region"] = reg["sum"].idxmax()
    stats["bottom_region"] = reg["sum"].idxmin()

    # ── By year ───────────────────────────────────────────────────────────
    yr = df.groupby("Year")["Sales"].sum().to_dict()
    stats["by_year"] = {str(k): int(v) for k, v in yr.items()}

    # ── By quarter ────────────────────────────────────────────────────────
    qtr = df.groupby(["Year", "Quarter"])["Sales"].sum().reset_index()
    qtr["label"] = qtr["Year"].astype(str) + " Q" + qtr["Quarter"].astype(str)
    stats["by_quarter"] = dict(zip(qtr["label"], qtr["Sales"].astype(int)))

    # ── Customer demographics ─────────────────────────────────────────────
    stats["avg_customer_age"] = round(df["Customer_Age"].mean(), 1)
    stats["median_customer_age"] = round(df["Customer_Age"].median(), 1)
    stats["age_std"] = round(df["Customer_Age"].std(), 1)

    gender_dist = df["Customer_Gender"].value_counts(normalize=True).round(3) * 100
    stats["gender_distribution"] = {k: f"{v:.1f}%" for k, v in gender_dist.items()}

    age_bins = [18, 30, 45, 60, 70]
    age_labels = ["18-29", "30-44", "45-59", "60-69"]
    df["Age_Group"] = pd.cut(df["Customer_Age"], bins=age_bins, labels=age_labels, right=False)
    age_grp = df.groupby("Age_Group", observed=True)["Sales"].agg(["sum", "mean", "count"]).round(2)
    stats["by_age_group"] = age_grp.to_dict()

    # ── Customer satisfaction ─────────────────────────────────────────────
    stats["avg_satisfaction"] = round(df["Customer_Satisfaction"].mean(), 3)
    stats["median_satisfaction"] = round(df["Customer_Satisfaction"].median(), 3)
    stats["satisfaction_std"] = round(df["Customer_Satisfaction"].std(), 3)

    sat_by_product = df.groupby("Product")["Customer_Satisfaction"].mean().round(3).to_dict()
    stats["satisfaction_by_product"] = sat_by_product
    sat_by_region = df.groupby("Region")["Customer_Satisfaction"].mean().round(3).to_dict()
    stats["satisfaction_by_region"] = sat_by_region

    # ── Cross-tabulations ─────────────────────────────────────────────────
    prod_region = df.groupby(["Product", "Region"])["Sales"].sum().unstack(fill_value=0)
    stats["product_region_matrix"] = prod_region.to_dict()

    gender_product = df.groupby(["Customer_Gender", "Product"])["Sales"].mean().round(2)
    stats["gender_product_sales"] = gender_product.to_dict()

    return stats


def build_knowledge_chunks(df: pd.DataFrame, stats: dict) -> list[str]:
    """
    Convert statistics into human-readable text chunks for FAISS indexing.
    Each chunk is a self-contained paragraph the LLM can reason over.
    """
    chunks = []

    # Chunk 1 — overall summary
    chunks.append(
        f"Overall Business Summary: The dataset covers {stats['total_transactions']} sales "
        f"transactions from {stats['date_range']}. Total sales revenue is {stats['total_sales']:,}. "
        f"Average transaction value is {stats['avg_sales']}, median is {stats['median_sales']}, "
        f"and standard deviation is {stats['std_sales']}. "
        f"The minimum single transaction is {stats['min_sales']} and maximum is {stats['max_sales']}."
    )

    # Chunk 2 — product performance
    prod_sum = stats["by_product"]["sum"]
    prod_mean = stats["by_product"]["mean"]
    prod_count = stats["by_product"]["count"]
    prod_lines = [
        f"{p}: total sales = {prod_sum[p]:,}, avg = {prod_mean[p]}, transactions = {int(prod_count[p])}"
        for p in prod_sum
    ]
    chunks.append(
        f"Product Performance Analysis: There are {len(prod_sum)} products. "
        + " | ".join(prod_lines)
        + f". The best-performing product is {stats['top_product']} and the lowest is {stats['bottom_product']}."
    )

    # Chunk 3 — regional analysis
    reg_sum = stats["by_region"]["sum"]
    reg_mean = stats["by_region"]["mean"]
    reg_lines = [
        f"{r}: total = {reg_sum[r]:,}, avg = {reg_mean[r]}"
        for r in reg_sum
    ]
    chunks.append(
        f"Regional Sales Analysis: Sales span four regions. "
        + " | ".join(reg_lines)
        + f". Top-performing region: {stats['top_region']}. Lowest: {stats['bottom_region']}."
    )

    # Chunk 4 — time series / yearly
    yr_lines = [f"{y}: {v:,}" for y, v in stats["by_year"].items()]
    chunks.append(
        f"Sales Trends Over Time (Annual): " + " | ".join(yr_lines)
        + ". Use these figures to identify growth or decline year over year."
    )

    # Chunk 5 — quarterly
    qtr_lines = [f"{q}: {v:,}" for q, v in list(stats["by_quarter"].items())[:16]]
    chunks.append(
        f"Quarterly Sales Breakdown: " + " | ".join(qtr_lines)
        + ". Quarterly data reveals seasonality patterns across the business cycle."
    )

    # Chunk 6 — customer demographics
    gender_str = ", ".join([f"{g}: {p}" for g, p in stats["gender_distribution"].items()])
    chunks.append(
        f"Customer Demographics: Average customer age is {stats['avg_customer_age']} years "
        f"(median {stats['median_customer_age']}, std {stats['age_std']}). "
        f"Gender split — {gender_str}. "
        f"Younger customers (18-29) and older segments (60-69) may show distinct purchasing patterns."
    )

    # Chunk 7 — age group breakdown
    age_sum = stats["by_age_group"]["sum"]
    age_mean = stats["by_age_group"]["mean"]
    age_lines = [f"{g}: total = {age_sum[g]:,}, avg = {age_mean[g]}" for g in age_sum]
    chunks.append(
        f"Sales by Age Group: " + " | ".join(age_lines)
        + ". Age-group analysis helps target marketing and product strategy."
    )

    # Chunk 8 — satisfaction
    sat_prod = " | ".join([f"{p}: {v}" for p, v in stats["satisfaction_by_product"].items()])
    sat_reg = " | ".join([f"{r}: {v}" for r, v in stats["satisfaction_by_region"].items()])
    chunks.append(
        f"Customer Satisfaction: Overall avg satisfaction score = {stats['avg_satisfaction']} "
        f"(scale 1-5, median {stats['median_satisfaction']}, std {stats['satisfaction_std']}). "
        f"By product — {sat_prod}. By region — {sat_reg}."
    )

    # Chunk 9 — gender x product
    gp = stats["gender_product_sales"]
    gp_lines = [f"{k}: avg {v}" for k, v in gp.items()]
    chunks.append(
        f"Sales by Gender and Product: " + " | ".join(gp_lines)
        + ". These cross-segments reveal which products resonate most with each gender group."
    )

    return chunks


if __name__ == "__main__":
    df = load_sales_data("sales_data.csv")
    stats = compute_summary_statistics(df)
    chunks = build_knowledge_chunks(df, stats)
    print(f"Loaded {len(df)} rows. Generated {len(chunks)} knowledge chunks.")
    for i, c in enumerate(chunks, 1):
        print(f"\n[Chunk {i}]\n{c}")

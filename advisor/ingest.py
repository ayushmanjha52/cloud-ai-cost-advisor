"""Load the three inputs and turn them into per-resource and per-app tables.

* CUR: AWS Cost and Usage Report (legacy column names such as
  ``lineItem/UnblendedCost``). Only the columns we need are read.
* Telemetry: one row per resource per day, as exported from Datadog, OTEL or
  New Relic (p95 CPU and memory, active hours, latency, error rate).
* AI usage: one row per model request from the LLM gateway (tokens, model,
  latency, cache hits, retries, request hashes, task type).
"""
from __future__ import annotations

import pandas as pd

from .pricing import HOURS_PER_MONTH, token_cost

CUR_COLUMNS = {
    "lineItem/UsageStartDate": "date",
    "lineItem/ResourceId": "resource_id",
    "lineItem/ProductCode": "service",
    "lineItem/UsageType": "usage_type",
    "lineItem/UsageAmount": "usage_amount",
    "lineItem/UnblendedCost": "cost",
    "product/instanceType": "instance_type",
    "pricing/term": "pricing_term",
    "resourceTags/user:app": "app",
    "resourceTags/user:env": "env",
}


def load_cur(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    missing = [c for c in CUR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CUR file is missing columns: {missing}")
    df = df[list(CUR_COLUMNS)].rename(columns=CUR_COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["app"] = df["app"].fillna("untagged")
    df["env"] = df["env"].fillna("unknown")
    return df


def load_telemetry(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def load_ai_usage(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["cost"] = [
        token_cost(m, i, o, c)
        for m, i, o, c in zip(df["model"], df["input_tokens"], df["output_tokens"], df["cached_input_tokens"])
    ]
    df["input_cost"] = [
        token_cost(m, i, 0, c) for m, i, c in zip(df["model"], df["input_tokens"], df["cached_input_tokens"])
    ]
    return df


def resource_features(cur: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    """One row per compute resource with cost, utilization and usage shape."""
    compute = cur[cur["service"] == "AmazonEC2"]
    days = max(compute["date"].nunique(), 1)
    cost = compute.groupby("resource_id").agg(
        app=("app", "first"),
        env=("env", "first"),
        instance_type=("instance_type", "first"),
        hours=("usage_amount", "sum"),
        cost=("cost", "sum"),
        on_demand_share=("pricing_term", lambda s: (s == "OnDemand").mean()),
    )
    cost["monthly_cost"] = cost["cost"] / days * 30
    cost["monthly_hours"] = cost["hours"] / days * 30

    tel = telemetry.groupby("resource_id").agg(
        cpu_p95=("cpu_p95", lambda s: s.quantile(0.95)),
        mem_p95=("mem_p95", lambda s: s.quantile(0.95)),
        active_hours_per_day=("active_hours", "mean"),
        latency_p95_ms=("latency_p95_ms", "median"),
        error_rate=("error_rate", "mean"),
        telemetry_days=("date", "nunique"),
    )
    features = cost.join(tel, how="left")
    features["telemetry_coverage"] = (features["telemetry_days"].fillna(0) / days).clip(upper=1)
    features["running_share"] = (features["monthly_hours"] / HOURS_PER_MONTH).clip(upper=1)
    return features.reset_index()


def ai_app_features(ai: pd.DataFrame) -> pd.DataFrame:
    """One row per (app, model) with the signals the AI rules need."""
    days = max(ai["timestamp"].dt.date.nunique(), 1)
    scale = 30 / days

    def per_group(g: pd.DataFrame) -> pd.Series:
        prefix_counts = g["prompt_prefix_hash"].map(g["prompt_prefix_hash"].value_counts())
        repeated_prefix = g[prefix_counts >= 20]
        dup = g.duplicated(subset=["request_hash"], keep="first") & ~g["is_retry"]
        minutes = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 60 or 1
        return pd.Series(
            {
                "requests": len(g),
                "monthly_cost": g["cost"].sum() * scale,
                "avg_input_tokens": g["input_tokens"].mean(),
                "avg_output_tokens": g["output_tokens"].mean(),
                "cache_hit_share": g["cached_input_tokens"].sum() / max(g["input_tokens"].sum(), 1),
                "repeated_prefix_tokens": repeated_prefix["prefix_tokens"].sum() * scale,
                "simple_task_share": g["task_type"].isin(["classification", "extraction"]).mean(),
                "simple_task_cost": g.loc[g["task_type"].isin(["classification", "extraction"]), "cost"].sum() * scale,
                "simple_task_quality": g.loc[g["task_type"].isin(["classification", "extraction"]), "quality_score"].mean(),
                "duplicate_share": dup.mean(),
                "duplicate_cost": g.loc[dup, "cost"].sum() * scale,
                "retry_share": g["is_retry"].mean(),
                "retry_cost": g.loc[g["is_retry"], "cost"].sum() * scale,
                "async_share": (~g["realtime"]).mean(),
                "async_cost": g.loc[~g["realtime"], "cost"].sum() * scale,
                "input_cost": g["input_cost"].sum() * scale,
                "tokens_per_min": (g["input_tokens"].sum() + g["output_tokens"].sum()) / minutes,
                "latency_p95_ms": g["latency_ms"].quantile(0.95),
                "days": g["timestamp"].dt.date.nunique(),
            }
        )

    out = ai.groupby(["app", "model"]).apply(per_group, include_groups=False)
    return out.reset_index()


def unit_economics(cur: pd.DataFrame, ai: pd.DataFrame, outcomes: pd.DataFrame | None) -> pd.DataFrame:
    """Monthly cost per app (infra + AI) and, if outcomes are given, cost per outcome."""
    days = max(cur["date"].nunique(), 1)
    infra = cur[cur["service"] != "AmazonBedrock"].groupby("app")["cost"].sum() / days * 30
    ai_days = max(ai["timestamp"].dt.date.nunique(), 1)
    ai_cost = ai.groupby("app")["cost"].sum() / ai_days * 30
    req = ai.groupby("app").size() / ai_days * 30
    table = pd.DataFrame({"infra_monthly": infra, "ai_monthly": ai_cost, "ai_requests_monthly": req}).fillna(0)
    table["total_monthly"] = table["infra_monthly"] + table["ai_monthly"]
    table["ai_cost_per_1k_requests"] = (table["ai_monthly"] / table["ai_requests_monthly"].replace(0, pd.NA) * 1000)
    if outcomes is not None and len(outcomes):
        o_days = max(pd.to_datetime(outcomes["date"]).dt.date.nunique(), 1)
        per_app = outcomes.groupby("app").agg(outcome=("outcome", "first"), outcomes_monthly=("count", "sum"))
        per_app["outcomes_monthly"] = per_app["outcomes_monthly"] / o_days * 30
        table = table.join(per_app, how="left")
        table["cost_per_outcome"] = table["total_monthly"] / table["outcomes_monthly"]
    return table.reset_index().rename(columns={"index": "app"}).sort_values("total_monthly", ascending=False)

"""Generate a realistic sample dataset for company "XYZ".

Writes four files next to this script:
  cur.csv          30 days of AWS CUR line items (EC2, RDS, S3, Bedrock)
  telemetry.csv    30 days of per-resource daily p95 CPU/memory, active hours
  ai_usage.csv     7 days of LLM gateway logs (one row per request)
  outcomes.csv     business outcomes per app per day

The data is synthetic but shaped like real fleets: some over-provisioned
services, 24x7 dev boxes, steady prod baselines, a chatbot that sends simple
intent-classification calls to the premium model, nightly summarisation jobs,
and an agent with a retry loop.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
rng = np.random.default_rng(42)
START = date(2026, 11, 1)
DAYS = 30
AI_DAYS = 7

import sys  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from advisor.pricing import EC2_PRICES, token_cost  # noqa: E402

# (app, env, instance_type, count, cpu_p95 mean, mem_p95 mean, active hours/day)
FLEET = [
    ("checkout-api", "prod", "m5.xlarge", 4, 58, 62, 24),
    ("search-svc", "prod", "c5.2xlarge", 3, 17, 28, 24),
    ("reporting-batch", "prod", "r5.2xlarge", 2, 38, 64, 24),
    ("internal-tools", "prod", "m5.large", 5, 9, 30, 24),
    ("dev-env", "dev", "m5.2xlarge", 4, 14, 25, 9),
    ("staging", "staging", "c5.xlarge", 3, 22, 35, 10),
]


def build_infra() -> tuple[pd.DataFrame, pd.DataFrame]:
    cur, tel = [], []
    for app, env, itype, count, cpu, mem, active in FLEET:
        for n in range(count):
            rid = f"i-{hashlib.md5(f'{app}{n}'.encode()).hexdigest()[:12]}"
            for d in range(DAYS):
                day = START + timedelta(days=d)
                weekend = day.weekday() >= 5
                hours = 24.0
                cur.append(
                    {
                        "lineItem/UsageStartDate": f"{day}T00:00:00Z",
                        "lineItem/ResourceId": rid,
                        "lineItem/ProductCode": "AmazonEC2",
                        "lineItem/UsageType": f"BoxUsage:{itype}",
                        "lineItem/UsageAmount": hours,
                        "lineItem/UnblendedCost": round(hours * EC2_PRICES[itype], 4),
                        "product/instanceType": itype,
                        "pricing/term": "OnDemand",
                        "resourceTags/user:app": app,
                        "resourceTags/user:env": env,
                    }
                )
                act = active if env == "prod" else (0.5 if weekend else active + rng.normal(0, 0.8))
                tel.append(
                    {
                        "date": day.isoformat(),
                        "resource_id": rid,
                        "cpu_p95": float(np.clip(rng.normal(cpu, cpu * 0.12), 1, 100)),
                        "mem_p95": float(np.clip(rng.normal(mem, 4), 5, 100)),
                        "active_hours": float(np.clip(act, 0, 24)),
                        "latency_p95_ms": float(np.clip(rng.normal(180 if app != "reporting-batch" else 900, 25), 20, 5000)),
                        "error_rate": float(np.clip(rng.normal(0.004, 0.002), 0, 1)),
                    }
                )
    # Non-compute line items (not analysed by the infra rules, but part of spend)
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for rid, svc, utype, cost, app in [
            ("db-checkout", "AmazonRDS", "InstanceUsage:db.r5.xlarge", 24 * 0.48, "checkout-api"),
            ("xyz-assets", "AmazonS3", "TimedStorage-ByteHrs", 18.5, "checkout-api"),
        ]:
            cur.append(
                {
                    "lineItem/UsageStartDate": f"{day}T00:00:00Z",
                    "lineItem/ResourceId": rid,
                    "lineItem/ProductCode": svc,
                    "lineItem/UsageType": utype,
                    "lineItem/UsageAmount": 24,
                    "lineItem/UnblendedCost": round(cost, 4),
                    "product/instanceType": None,
                    "pricing/term": "OnDemand",
                    "resourceTags/user:app": app,
                    "resourceTags/user:env": "prod",
                }
            )
    return pd.DataFrame(cur), pd.DataFrame(tel)


# app: (model, requests/day, task mix, prefix tokens, mean extra input, mean output,
#       realtime share, duplicate share, retry share)
AI_APPS = {
    "support-chatbot": ("claude-sonnet", 1400, {"classification": 0.45, "extraction": 0.15, "chat": 0.40}, 2800, 600, 180, 1.0, 0.14, 0.01),
    "doc-summarizer": ("claude-sonnet", 220, {"summarization": 1.0}, 400, 11500, 320, 0.15, 0.02, 0.01),
    "agent-workflows": ("claude-haiku", 900, {"reasoning": 0.6, "extraction": 0.4}, 1500, 2500, 400, 1.0, 0.03, 0.14),
    "search-rerank": ("nova-pro", 1200, {"classification": 0.8, "chat": 0.2}, 300, 800, 40, 1.0, 0.05, 0.01),
    "code-review-bot": ("llama3-70b", 120, {"reasoning": 1.0}, 600, 3000, 500, 0.6, 0.01, 0.02),
}


def build_ai() -> pd.DataFrame:
    rows = []
    for app, (model, per_day, mix, prefix, extra_in, out_mean, rt, dup, retry) in AI_APPS.items():
        tasks, probs = list(mix), list(mix.values())
        prefix_hash = hashlib.md5(f"{app}-system-prompt".encode()).hexdigest()[:10]
        pool: list[str] = []
        for d in range(AI_DAYS):
            day = datetime(2026, 11, 24) + timedelta(days=d)
            n = int(rng.poisson(per_day))
            for _ in range(n):
                ts = day + timedelta(seconds=float(rng.uniform(0, 86400)))
                task = str(rng.choice(tasks, p=probs))
                if pool and rng.random() < dup:
                    req_hash = str(rng.choice(pool))
                else:
                    req_hash = hashlib.md5(str(rng.random()).encode()).hexdigest()[:12]
                    pool.append(req_hash)
                extra = max(50, int(rng.normal(extra_in, extra_in * 0.3)))
                inp = prefix + extra
                outp = max(5, int(rng.normal(out_mean, out_mean * 0.3)))
                simple = task in ("classification", "extraction")
                quality = float(np.clip(rng.normal(0.94 if simple else 0.88, 0.03), 0, 1))
                base = {
                    "app": app, "model": model, "input_tokens": inp, "output_tokens": outp,
                    "cached_input_tokens": 0, "prefix_tokens": prefix,
                    "latency_ms": int(max(150, rng.normal(400 + outp * 12, 120))),
                    "request_hash": req_hash, "prompt_prefix_hash": prefix_hash,
                    "realtime": bool(rng.random() < rt), "task_type": task, "quality_score": round(quality, 3),
                }
                rows.append({"timestamp": ts.isoformat(timespec="seconds"), "is_retry": False, **base})
                if rng.random() < retry:
                    for k in range(int(rng.integers(1, 4))):
                        rows.append({"timestamp": (ts + timedelta(seconds=5 * (k + 1))).isoformat(timespec="seconds"), "is_retry": True, **base})
    df = pd.DataFrame(rows).sort_values("timestamp")
    return df


def build_outcomes() -> pd.DataFrame:
    rows = []
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for app, outcome, mean in [
            ("checkout-api", "orders", 5200),
            ("search-svc", "searches", 88000),
            ("support-chatbot", "tickets_resolved", 950),
            ("doc-summarizer", "documents_summarised", 210),
            ("agent-workflows", "workflows_completed", 610),
        ]:
            rows.append({"date": day.isoformat(), "app": app, "outcome": outcome, "count": int(rng.normal(mean, mean * 0.08))})
    return pd.DataFrame(rows)


def main() -> None:
    cur, tel = build_infra()
    ai = build_ai()
    # Add Bedrock spend to the CUR (daily average from the gateway logs)
    ai_cost = ai.assign(cost=[token_cost(m, i, o, c) for m, i, o, c in zip(ai.model, ai.input_tokens, ai.output_tokens, ai.cached_input_tokens)])
    daily = ai_cost.groupby(["app", "model"]).cost.sum() / AI_DAYS
    bedrock = []
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for (app, model), cost in daily.items():
            bedrock.append(
                {
                    "lineItem/UsageStartDate": f"{day}T00:00:00Z", "lineItem/ResourceId": f"bedrock:{model}",
                    "lineItem/ProductCode": "AmazonBedrock", "lineItem/UsageType": f"USE1-{model}-tokens",
                    "lineItem/UsageAmount": 1, "lineItem/UnblendedCost": round(cost, 4), "product/instanceType": None,
                    "pricing/term": "OnDemand", "resourceTags/user:app": app, "resourceTags/user:env": "prod",
                }
            )
    cur = pd.concat([cur, pd.DataFrame(bedrock)], ignore_index=True)
    cur.to_csv(HERE / "cur.csv", index=False)
    tel.to_csv(HERE / "telemetry.csv", index=False)
    ai.to_csv(HERE / "ai_usage.csv", index=False)
    build_outcomes().to_csv(HERE / "outcomes.csv", index=False)
    print(f"cur: {len(cur)} rows, telemetry: {len(tel)}, ai_usage: {len(ai)}")


if __name__ == "__main__":
    main()

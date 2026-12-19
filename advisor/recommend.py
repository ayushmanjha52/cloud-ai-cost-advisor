"""Rules that turn features into ranked, explainable recommendations.

Every recommendation carries an estimated monthly saving, the expected
performance or quality impact, a confidence score (0-1) and a rationale.
Rules for the same resource that cannot both be applied share a ``group``;
headline totals count only the best option per group.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd

from .pricing import (
    BATCH_DISCOUNT,
    CACHE_READ_FACTOR,
    CACHE_WRITE_PREMIUM,
    CHEAPER_MODEL,
    EC2_PRICES,
    HOURS_PER_MONTH,
    MODEL_PRICES,
    PROVISIONED,
    SAVINGS_PLAN_DISCOUNT,
    graviton_equivalent,
    one_size_down,
)

RISK_PENALTY = {"low": 0.0, "medium": 0.15, "high": 0.30}


@dataclass
class Recommendation:
    target: str
    app: str
    area: str  # "Infrastructure" | "AI"
    kind: str
    action: str
    monthly_saving: float
    impact: str
    confidence: float
    risk: str
    rationale: str
    group: str

    @property
    def score(self) -> float:
        return self.monthly_saving * self.confidence * (1 - RISK_PENALTY[self.risk])


def _clamp(x: float, lo: float = 0.05, hi: float = 0.97) -> float:
    return round(max(lo, min(hi, x)), 2)


# ---------------------------------------------------------------- infra rules

def rightsize(r: pd.Series) -> Recommendation | None:
    if pd.isna(r.cpu_p95) or r.cpu_p95 >= 25 or r.mem_p95 >= 45:
        return None
    smaller = one_size_down(r.instance_type)
    if not smaller:
        return None
    saving = (EC2_PRICES[r.instance_type] - EC2_PRICES[smaller]) * r.monthly_hours
    new_cpu = min(r.cpu_p95 * 2, 100)
    headroom = (25 - r.cpu_p95) / 25
    return Recommendation(
        target=r.resource_id, app=r.app, area="Infrastructure", kind="Rightsize",
        action=f"Downsize {r.instance_type} → {smaller}",
        monthly_saving=saving,
        impact=f"p95 CPU ~{r.cpu_p95:.0f}% → ~{new_cpu:.0f}%, memory p95 ~{min(r.mem_p95 * 2, 100):.0f}%; latency unchanged below 60% CPU",
        confidence=_clamp(0.55 + 0.3 * headroom * r.telemetry_coverage),
        risk="low" if r.env != "prod" else "medium",
        rationale=f"30-day p95 CPU {r.cpu_p95:.0f}% and memory {r.mem_p95:.0f}%: half the instance is idle at peak.",
        group=f"{r.resource_id}:size",
    )


def change_family(r: pd.Series) -> Recommendation | None:
    target = graviton_equivalent(r.instance_type)
    if not target:
        return None
    saving = (EC2_PRICES[r.instance_type] - EC2_PRICES[target]) * r.monthly_hours
    return Recommendation(
        target=r.resource_id, app=r.app, area="Infrastructure", kind="Change family",
        action=f"Move {r.instance_type} → {target} (Graviton)",
        monthly_saving=saving,
        impact="Similar or better price-performance; needs an ARM64 build of the service image",
        confidence=_clamp(0.5 + 0.2 * r.telemetry_coverage),
        risk="medium",
        rationale="Same vCPU/memory at ~20% lower hourly price; CPU-bound services usually run as fast or faster on Graviton.",
        group=f"{r.resource_id}:size",
    )


def schedule(r: pd.Series) -> Recommendation | None:
    if r.env == "prod" or pd.isna(r.active_hours_per_day) or r.running_share < 0.9:
        return None
    active_share = r.active_hours_per_day / 24
    if active_share > 0.45:
        return None
    keep_share = min(1.0, active_share + 0.10)  # 10% buffer around working hours
    saving = r.monthly_cost * (1 - keep_share)
    return Recommendation(
        target=r.resource_id, app=r.app, area="Infrastructure", kind="Schedule",
        action=f"Stop outside working hours (keep ~{keep_share * 24:.0f} h/day)",
        monthly_saving=saving,
        impact="Not available nights/weekends; ~2 min start-up on first use",
        confidence=_clamp(0.6 + 0.35 * r.telemetry_coverage),
        risk="low",
        rationale=f"{r.env} instance runs 24×7 but is busy only ~{r.active_hours_per_day:.1f} h/day.",
        group=f"{r.resource_id}:schedule",
    )


def consolidate(features: pd.DataFrame) -> list[Recommendation]:
    recs = []
    for (app, env), g in features.groupby(["app", "env"]):
        low = g[(g.cpu_p95 < 15) & g.instance_type.notna()]
        if len(low) < 3:
            continue
        needed = max(1, math.ceil(low.cpu_p95.sum() / 50))
        if needed >= len(low):
            continue
        avg_cost = low.monthly_cost.mean()
        saving = (len(low) - needed) * avg_cost
        recs.append(
            Recommendation(
                target=f"{len(low)} instances", app=app, area="Infrastructure", kind="Consolidate",
                action=f"Consolidate {len(low)} → {needed} instances of {app} ({env})",
                monthly_saving=saving,
                impact=f"Combined p95 CPU ~{low.cpu_p95.sum() / needed:.0f}% per instance; keep 2+ for availability in prod",
                confidence=0.55,
                risk="medium" if env == "prod" else "low",
                rationale=f"Each instance peaks at {low.cpu_p95.min():.0f}–{low.cpu_p95.max():.0f}% CPU; the work fits on fewer.",
                group=f"{app}:{env}:consolidate",
            )
        )
    return recs


def commitment(features: pd.DataFrame) -> list[Recommendation]:
    steady = features[(features.env == "prod") & (features.running_share >= 0.95) & (features.on_demand_share >= 0.9)]
    if steady.empty:
        return []
    baseline = steady.monthly_cost.sum()
    saving = baseline * SAVINGS_PLAN_DISCOUNT
    hourly = baseline / HOURS_PER_MONTH
    return [
        Recommendation(
            target=f"{len(steady)} prod instances", app="(fleet)", area="Infrastructure", kind="Commitment",
            action=f"Buy a 1-yr Compute Savings Plan at ~${hourly * 0.72:.2f}/h",
            monthly_saving=saving,
            impact="No performance change; a 1-year spend commitment",
            confidence=0.85,
            risk="medium",
            rationale=f"{len(steady)} prod instances run 24×7 on on-demand pricing (${baseline:,.0f}/month steady baseline).",
            group="fleet:commitment",
        )
    ]


# ------------------------------------------------------------------ AI rules

def route_model(a: pd.Series) -> Recommendation | None:
    cheaper = CHEAPER_MODEL.get(a.model)
    if not cheaper or a.simple_task_share < 0.4 or a.simple_task_cost <= 0:
        return None
    ratio = (MODEL_PRICES[cheaper][0] + MODEL_PRICES[cheaper][1]) / (MODEL_PRICES[a.model][0] + MODEL_PRICES[a.model][1])
    saving = a.simple_task_cost * (1 - ratio)
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Model routing",
        action=f"Route classification/extraction calls to {cheaper}",
        monthly_saving=saving,
        impact=f"Expected quality change ≈ −1 to −2 pts on simple tasks (current eval {a.simple_task_quality:.2f}); confirm with a 200-sample shadow eval",
        confidence=_clamp(0.5 + 0.3 * a.simple_task_share),
        risk="medium",
        rationale=f"{a.simple_task_share:.0%} of requests are simple tasks running on {a.model}, the most expensive tier.",
        group=f"{a.app}:{a.model}:model",
    )


def prompt_cache(a: pd.Series) -> Recommendation | None:
    if a.cache_hit_share > 0.3 or a.repeated_prefix_tokens <= 0:
        return None
    price_in = MODEL_PRICES[a.model][0] / 1_000_000
    saving = a.repeated_prefix_tokens * price_in * (1 - CACHE_READ_FACTOR) - a.repeated_prefix_tokens * 0.02 * price_in * CACHE_WRITE_PREMIUM
    if saving < 1:
        return None
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Prompt caching",
        action="Enable prompt caching for the shared system prompt / tool definitions",
        monthly_saving=saving,
        impact="Lower time-to-first-token; no quality change (identical prompts)",
        confidence=0.85,
        risk="low",
        rationale=f"Large prompt prefixes repeat across requests but only {a.cache_hit_share:.0%} of input tokens are cache hits.",
        group=f"{a.app}:{a.model}:cache",
    )


def response_cache(a: pd.Series) -> Recommendation | None:
    if a.duplicate_share < 0.08:
        return None
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Semantic cache",
        action="Add an exact/semantic response cache (TTL 24 h)",
        monthly_saving=a.duplicate_cost * 0.9,
        impact="Cached answers return in <50 ms; risk of stale answers if source data changes within the TTL",
        confidence=0.75,
        risk="medium",
        rationale=f"{a.duplicate_share:.0%} of requests repeat a prompt already answered in the window.",
        group=f"{a.app}:{a.model}:respcache",
    )


def trim_context(a: pd.Series) -> Recommendation | None:
    if a.avg_input_tokens < 6000 or a.avg_input_tokens / max(a.avg_output_tokens, 1) < 25:
        return None
    saving = a.input_cost * 0.35
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Context reduction",
        action="Cut context: retrieve top-k chunks instead of whole documents, summarise chat history",
        monthly_saving=saving,
        impact="Expected −35% input tokens, faster responses; small quality risk on long-context questions",
        confidence=0.5,
        risk="medium",
        rationale=f"Average prompt is {a.avg_input_tokens:,.0f} tokens for a {a.avg_output_tokens:,.0f}-token answer.",
        group=f"{a.app}:{a.model}:context",
    )


def batch(a: pd.Series) -> Recommendation | None:
    if a.async_share < 0.5:
        return None
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Batching",
        action="Send non-real-time requests through Bedrock batch inference",
        monthly_saving=a.async_cost * BATCH_DISCOUNT,
        impact="Results within hours instead of seconds (fine for reports and offline jobs)",
        confidence=0.85,
        risk="low",
        rationale=f"{a.async_share:.0%} of this app's requests are flagged non-real-time.",
        group=f"{a.app}:{a.model}:batch",
    )


def retry_waste(a: pd.Series) -> Recommendation | None:
    if a.retry_share < 0.05:
        return None
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Retry/loop waste",
        action="Cap retries (max 2, exponential backoff, idempotency key) and add a loop guard",
        monthly_saving=a.retry_cost * 0.8,
        impact="No quality loss; fewer duplicate actions in agent flows",
        confidence=0.9,
        risk="low",
        rationale=f"{a.retry_share:.0%} of calls are retries of an earlier request.",
        group=f"{a.app}:{a.model}:retry",
    )


def provisioned(a: pd.Series) -> Recommendation | None:
    p = PROVISIONED.get(a.model)
    if not p:
        return None
    units = math.ceil(a.tokens_per_min / p["tokens_per_min"])
    cost = units * p["unit_hour"] * HOURS_PER_MONTH
    utilisation = a.tokens_per_min / (units * p["tokens_per_min"])
    if cost >= a.monthly_cost or utilisation < 0.6:
        return None
    return Recommendation(
        target=f"{a.app} · {a.model}", app=a.app, area="AI", kind="Provisioned throughput",
        action=f"Move to {units} provisioned model unit(s)",
        monthly_saving=a.monthly_cost - cost,
        impact="Predictable latency; capacity is fixed, so bursts above it need on-demand fallback",
        confidence=0.6,
        risk="high",
        rationale=f"Steady ~{a.tokens_per_min:,.0f} tokens/min keeps {units} unit(s) {utilisation:.0%} busy.",
        group=f"{a.app}:{a.model}:throughput",
    )


INFRA_RULES = [rightsize, change_family, schedule]
AI_RULES = [route_model, prompt_cache, response_cache, trim_context, batch, retry_waste, provisioned]


def _combine(cost: float, savings: list[float]) -> float:
    """Savings on the same scope compound rather than add: two 30% cuts
    leave 49% of the cost, not 40%."""
    if cost <= 0:
        return 0.0
    remaining = 1.0
    for s in savings:
        remaining *= max(0.0, 1 - min(s, cost) / cost)
    return cost * (1 - remaining)


def recommend(resources: pd.DataFrame, ai_apps: pd.DataFrame) -> pd.DataFrame:
    """Run every rule and return recommendations ranked by
    expected value = saving × confidence × (1 − risk penalty).

    ``counted_saving`` is the part of each saving that the headline total
    includes, after removing overlaps:
      * only the best option per ``group`` counts (e.g. downsize *or* move
        to Graviton);
      * savings on the same resource / app compound instead of adding up;
      * instances proposed for consolidation do not also count their
        per-instance changes;
      * the Savings Plan is sized on what is left after all other changes.
    """
    infra: list[Recommendation] = []
    for _, r in resources.iterrows():
        infra += [rec for rule in INFRA_RULES if (rec := rule(r))]
    consolidations = consolidate(resources)
    ai: list[Recommendation] = []
    for _, a in ai_apps.iterrows():
        ai += [rec for rule in AI_RULES if (rec := rule(a))]

    all_recs = [r for r in infra + consolidations + ai if r.monthly_saving >= 1]
    best_in_group: dict[str, Recommendation] = {}
    for rec in sorted(all_recs, key=lambda r: r.score, reverse=True):
        best_in_group.setdefault(rec.group, rec)
    counted: dict[int, float] = {id(r): 0.0 for r in all_recs}

    consolidated = {
        rid
        for c in consolidations
        for rid in resources[(resources.app == c.app) & (resources.cpu_p95 < 15)].resource_id
    }
    cost_by_resource = resources.set_index("resource_id").monthly_cost.to_dict()
    remaining_cost = dict(cost_by_resource)

    # Per-resource infra savings
    scopes: dict[str, list[Recommendation]] = {}
    for rec in infra:
        if best_in_group.get(rec.group) is rec and rec.target not in consolidated:
            scopes.setdefault(rec.target, []).append(rec)
    for rid, recs in scopes.items():
        cost = cost_by_resource[rid]
        combined = _combine(cost, [r.monthly_saving for r in recs])
        raw = sum(r.monthly_saving for r in recs)
        for r in recs:
            counted[id(r)] = combined * r.monthly_saving / raw
        remaining_cost[rid] = cost - combined
    for c in consolidations:
        if best_in_group.get(c.group) is c:
            counted[id(c)] = c.monthly_saving
            ids = resources[(resources.app == c.app) & (resources.cpu_p95 < 15)].resource_id
            share = c.monthly_saving / max(sum(cost_by_resource[i] for i in ids), 1)
            for i in ids:
                remaining_cost[i] = cost_by_resource[i] * (1 - share)

    # Savings Plan on the steady prod baseline that is left
    steady = resources[(resources.env == "prod") & (resources.running_share >= 0.95) & (resources.on_demand_share >= 0.9)]
    plan = commitment(steady.assign(monthly_cost=steady.resource_id.map(remaining_cost)))
    for p in plan:
        counted[id(p)] = p.monthly_saving
    all_recs += plan

    # Per app/model AI savings
    ai_cost = {f"{a.app} · {a.model}": a.monthly_cost for _, a in ai_apps.iterrows()}
    ai_scopes: dict[str, list[Recommendation]] = {}
    for rec in ai:
        if best_in_group.get(rec.group) is rec and rec.monthly_saving >= 1:
            ai_scopes.setdefault(rec.target, []).append(rec)
    for target, recs in ai_scopes.items():
        combined = _combine(ai_cost[target], [r.monthly_saving for r in recs])
        raw = sum(r.monthly_saving for r in recs)
        for r in recs:
            counted[id(r)] = combined * r.monthly_saving / raw

    rows = []
    for rec in all_recs:
        row = asdict(rec)
        row["score"] = rec.score
        row["counted_saving"] = counted[id(rec)]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # One row per action per app (e.g. "Downsize m5.2xlarge → m5.xlarge" on 4 dev
    # instances) so owners review decisions, not individual instance ids.
    agg = (
        df.groupby(["app", "area", "kind", "action"], sort=False)
        .agg(
            impact=("impact", "first"),
            risk=("risk", "first"),
            rationale=("rationale", "first"),
            targets=("target", lambda t: ", ".join(sorted(set(t)))),
            n_targets=("target", "nunique"),
            monthly_saving=("monthly_saving", "sum"),
            counted_saving=("counted_saving", "sum"),
            confidence=("confidence", "mean"),
            score=("score", "sum"),
        )
        .reset_index()
    )
    agg["monthly_saving"] = agg["monthly_saving"].round(2)
    agg["counted_saving"] = agg["counted_saving"].round(2)
    agg["confidence"] = agg["confidence"].round(2)
    agg = agg.sort_values("score", ascending=False).reset_index(drop=True)
    agg.insert(0, "rank", range(1, len(agg) + 1))
    agg["overlaps"] = agg["counted_saving"] < agg["monthly_saving"] * 0.99
    return agg


def total_saving(recs: pd.DataFrame) -> float:
    if recs.empty:
        return 0.0
    return float(recs["counted_saving"].sum())

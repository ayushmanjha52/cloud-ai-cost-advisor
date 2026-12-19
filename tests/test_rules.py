import pandas as pd
import pytest

from advisor import recommend as R
from advisor.pricing import EC2_PRICES, one_size_down, graviton_equivalent, token_cost


def resource(**kw):
    base = dict(
        resource_id="i-1", app="svc", env="prod", instance_type="m5.2xlarge",
        monthly_hours=720, monthly_cost=720 * EC2_PRICES["m5.2xlarge"], cpu_p95=12.0, mem_p95=30.0,
        active_hours_per_day=24.0, telemetry_coverage=1.0, running_share=0.99, on_demand_share=1.0,
    )
    base.update(kw)
    return pd.Series(base)


def ai_app(**kw):
    base = dict(
        app="bot", model="claude-sonnet", monthly_cost=500.0, simple_task_share=0.6, simple_task_cost=300.0,
        simple_task_quality=0.94, cache_hit_share=0.0, repeated_prefix_tokens=50_000_000, duplicate_share=0.1,
        duplicate_cost=50.0, avg_input_tokens=2000, avg_output_tokens=200, input_cost=200.0, async_share=0.0,
        async_cost=0.0, retry_share=0.0, retry_cost=0.0, tokens_per_min=2000,
    )
    base.update(kw)
    return pd.Series(base)


def test_price_helpers():
    assert one_size_down("m5.2xlarge") == "m5.xlarge"
    assert one_size_down("m5.large") is None
    assert graviton_equivalent("c5.xlarge") == "c6g.xlarge"
    assert token_cost("claude-sonnet", 1_000_000, 0) == pytest.approx(3.0)
    assert token_cost("claude-sonnet", 1_000_000, 0, cached_tokens=1_000_000) == pytest.approx(0.3)


def test_rightsize_saving_is_price_difference_times_hours():
    rec = R.rightsize(resource())
    assert rec.action == "Downsize m5.2xlarge → m5.xlarge"
    assert rec.monthly_saving == pytest.approx((0.384 - 0.192) * 720)
    assert rec.risk == "medium"  # prod


def test_rightsize_skips_busy_instances():
    assert R.rightsize(resource(cpu_p95=40)) is None
    assert R.rightsize(resource(mem_p95=70)) is None


def test_schedule_only_for_non_prod_idle_boxes():
    assert R.schedule(resource()) is None
    rec = R.schedule(resource(env="dev", active_hours_per_day=8))
    keep = 8 / 24 + 0.10
    assert rec.monthly_saving == pytest.approx(resource().monthly_cost * (1 - keep))


def test_model_routing_uses_price_ratio():
    rec = R.route_model(ai_app())
    ratio = (0.80 + 4.00) / (3.00 + 15.00)
    assert rec.monthly_saving == pytest.approx(300 * (1 - ratio))
    assert R.route_model(ai_app(simple_task_share=0.2)) is None


def test_batching_and_retry_thresholds():
    assert R.batch(ai_app(async_share=0.3, async_cost=100)) is None
    assert R.batch(ai_app(async_share=0.8, async_cost=100)).monthly_saving == pytest.approx(50)
    assert R.retry_waste(ai_app(retry_share=0.02, retry_cost=10)) is None
    assert R.retry_waste(ai_app(retry_share=0.10, retry_cost=10)).monthly_saving == pytest.approx(8)


def test_total_counts_one_option_per_resource_and_compounds():
    resources = pd.DataFrame([resource(env="dev", active_hours_per_day=8)])
    apps = pd.DataFrame([ai_app(simple_task_share=0.0, repeated_prefix_tokens=0, duplicate_share=0.0)])
    recs = R.recommend(resources, apps)
    kinds = set(recs.kind)
    assert {"Rightsize", "Change family", "Schedule"} <= kinds
    # downsize and Graviton are alternatives: only one counts
    fam = recs[recs.kind == "Change family"].iloc[0]
    assert fam.counted_saving == 0
    # schedule + downsize compound, never more than the instance costs
    assert R.total_saving(recs) < resources.monthly_cost.sum()


def test_combine_compounds():
    assert R._combine(100, [30, 30]) == pytest.approx(51)
    assert R._combine(100, [150]) == pytest.approx(100)

# Cloud + AI Cost Advisor

A prototype recommendation system for company **XYZ**. It ingests AWS **CUR** files, infrastructure **telemetry** (Datadog / OTEL / New Relic exports) and **LLM gateway logs**, joins them, and produces a **ranked list of actionable recommendations**. Each one comes with an estimated monthly saving, the expected performance or quality impact, a confidence score and a rationale, so owners can accept or reject it knowing the trade-off.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
python -m pytest -q           # rule tests
```

On first run the app generates a sample dataset for XYZ (`data/generate_sample.py`: 30 days of CUR and telemetry, 7 days of gateway logs, business outcomes). You can also upload your own files from the sidebar.

## What it recommends

**Infrastructure:** rightsizing, changing instance family (x86 → Graviton), scheduling non-prod boxes, consolidating under-used fleets, and Savings Plan coverage for the steady prod baseline.

**AI usage:** routing simple tasks to cheaper models, prompt caching, semantic/response caching, cutting unnecessary context, batching non-real-time requests, removing retry and loop waste, and on-demand vs provisioned throughput.

Rules, thresholds and saving formulas are listed in [METHOD.md](METHOD.md) and shown in the app's *How it works* tab.

## How the ranking works

* **Expected value** = monthly saving × confidence × (1 − risk penalty).
* **Confidence** depends on data coverage (days of telemetry vs. the billing period), signal strength (headroom below a threshold) and how reversible the change is.
* **No double counting.** Alternatives on the same resource (downsize *or* Graviton) count once. Savings on the same scope compound instead of adding up. The Savings Plan is sized after the other changes. The *Counted* column shows what each recommendation contributes to the headline total.
* **Unit economics.** Cost per 1k AI requests and cost per business outcome (orders, tickets resolved, documents summarised) per app.

## Inputs

| File | Key columns |
|---|---|
| CUR (CSV) | `lineItem/UsageStartDate`, `lineItem/ResourceId`, `lineItem/ProductCode`, `lineItem/UsageAmount`, `lineItem/UnblendedCost`, `product/instanceType`, `pricing/term`, `resourceTags/user:app`, `resourceTags/user:env` |
| Telemetry (CSV) | `date`, `resource_id`, `cpu_p95`, `mem_p95`, `active_hours`, `latency_p95_ms`, `error_rate` |
| AI usage (CSV) | `timestamp`, `app`, `model`, `input_tokens`, `output_tokens`, `cached_input_tokens`, `prefix_tokens`, `latency_ms`, `request_hash`, `prompt_prefix_hash`, `is_retry`, `realtime`, `task_type`, `quality_score` |
| Outcomes (optional) | `date`, `app`, `outcome`, `count` |

## Project layout

```
advisor/
  ingest.py      load + validate inputs, build per-resource and per-app features, unit economics
  pricing.py     EC2 and Bedrock price tables (illustrative list prices, one place to swap in real rates)
  recommend.py   rules, scoring, overlap-aware totals, grouping per action
app.py           Streamlit UI: KPIs, ranked table with accept/reject + CSV export, drill-downs
data/            sample data generator
tests/           rule tests
```

## Limitations and next steps

* Prices are illustrative on-demand list prices. Production would use the AWS Price List API and the customer's negotiated discounts (EDP, existing RIs/SPs from the CUR).
* Quality impact for model routing and context cuts is an estimate. Before rollout, run a shadow evaluation: replay a sample of real prompts on the cheaper model or the shorter context, score them with the app's own eval, and only promote if the drop is within the owner's tolerance.
* Next steps: per-hour utilisation for scheduling, memory-aware family choice, anomaly alerts, Slack/Jira hand-off for accepted actions, and tracking realised vs. estimated savings to recalibrate confidence.

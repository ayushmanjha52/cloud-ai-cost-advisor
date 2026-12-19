### Pipeline

1. **Ingest.** CUR line items (cost, usage, pricing term, tags), telemetry (daily p95 CPU and memory, active hours, latency, errors) and LLM gateway logs (tokens, model, cache hits, retries, request and prompt-prefix hashes, task type, real-time flag).
2. **Join and build features.** Spend is joined to telemetry on the resource id and to AI usage on the `app` tag. Per instance: monthly cost, p95 utilisation, active hours, share on on-demand pricing. Per app × model: cost, token mix, cache-hit rate, simple-task share, duplicate and retry rates, real-time share, tokens per minute.
3. **Rules → candidate actions.** Each rule checks a measurable signal and estimates the saving with the price tables in `advisor/pricing.py`.
4. **Score and rank.** Expected value = saving × confidence × (1 − risk penalty). Risk penalties are 0 (low), 0.15 (medium) and 0.30 (high).
5. **De-duplicate the total.** Only one option per resource counts (downsize *or* Graviton). Savings on the same scope compound instead of adding up. The Savings Plan is sized on what remains after the other changes.

### Rules

| Area | Rule | Signal | Saving estimate |
|---|---|---|---|
| Infra | Rightsize | p95 CPU < 25% and memory < 45% | price difference to one size down × hours |
| Infra | Change family | x86 m5/c5/r5 | Graviton price difference × hours |
| Infra | Schedule | non-prod, 24×7 but busy < 45% of the day | cost × (1 − busy share − 10% buffer) |
| Infra | Consolidate | ≥ 3 same-app instances, each p95 CPU < 15% | instances removed × average cost |
| Infra | Commitment | prod, running ≥ 95% of hours, ≥ 90% on-demand | 28% of the steady baseline |
| AI | Model routing | ≥ 40% classification/extraction on a premium model | simple-task cost × (1 − price ratio) |
| AI | Prompt caching | repeated prompt prefixes, cache hits < 30% | repeated prefix tokens × input price × 90% |
| AI | Response cache | ≥ 8% repeated prompts | 90% of duplicate cost |
| AI | Context reduction | input > 6k tokens and input ≥ 25× output | 35% of input cost |
| AI | Batching | ≥ 50% non-real-time requests | 50% of their cost |
| AI | Retry/loop waste | ≥ 5% retries | 80% of retry cost |
| AI | Provisioned throughput | steady tokens/min, units ≥ 60% busy, cheaper than on-demand | on-demand minus provisioned cost |

### Confidence

Confidence is built from how much data supports a rule (days of telemetry relative to the CUR period), how strong the signal is (headroom below the threshold) and how reversible the change is. Quality impacts for model routing and context reduction are estimates; the README explains how to confirm them with a shadow evaluation before rollout.

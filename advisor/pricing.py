"""Price tables used to estimate savings.

All prices are illustrative list prices in USD (us-east-1, on-demand) and
are kept in one place so they can be replaced with the AWS Price List API or
a customer's negotiated rates.
"""

HOURS_PER_MONTH = 730

# $/hour, Linux on-demand
EC2_PRICES: dict[str, float] = {
    "m5.large": 0.096, "m5.xlarge": 0.192, "m5.2xlarge": 0.384, "m5.4xlarge": 0.768,
    "m6g.large": 0.077, "m6g.xlarge": 0.154, "m6g.2xlarge": 0.308, "m6g.4xlarge": 0.616,
    "c5.large": 0.085, "c5.xlarge": 0.170, "c5.2xlarge": 0.340, "c5.4xlarge": 0.680,
    "c6g.large": 0.068, "c6g.xlarge": 0.136, "c6g.2xlarge": 0.272, "c6g.4xlarge": 0.544,
    "r5.large": 0.126, "r5.xlarge": 0.252, "r5.2xlarge": 0.504, "r5.4xlarge": 1.008,
    "r6g.large": 0.1008, "r6g.xlarge": 0.2016, "r6g.2xlarge": 0.4032, "r6g.4xlarge": 0.8064,
}

SIZES = ["large", "xlarge", "2xlarge", "4xlarge"]

# x86 family -> Graviton (ARM) equivalent
GRAVITON = {"m5": "m6g", "c5": "c6g", "r5": "r6g"}

# Discount of a 1-year, no-upfront Compute Savings Plan vs on-demand
SAVINGS_PLAN_DISCOUNT = 0.28

# $ per 1M tokens: (input, output). Cached input is billed at 10% of input.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet": (3.00, 15.00),
    "claude-haiku": (0.80, 4.00),
    "llama3-70b": (0.72, 0.72),
    "nova-pro": (0.80, 3.20),
    "nova-lite": (0.06, 0.24),
}
CACHE_READ_FACTOR = 0.10
CACHE_WRITE_PREMIUM = 0.25
BATCH_DISCOUNT = 0.50

# Cheaper model suggested for simple tasks, per premium model
CHEAPER_MODEL = {"claude-sonnet": "claude-haiku", "nova-pro": "nova-lite", "llama3-70b": "nova-lite"}

# Provisioned throughput: $/hour per model unit and tokens/minute one unit sustains
PROVISIONED = {
    "claude-sonnet": {"unit_hour": 39.60, "tokens_per_min": 120_000},
    "claude-haiku": {"unit_hour": 12.00, "tokens_per_min": 300_000},
}


def split_type(instance_type: str) -> tuple[str, str]:
    family, size = instance_type.split(".", 1)
    return family, size


def one_size_down(instance_type: str) -> str | None:
    family, size = split_type(instance_type)
    if size not in SIZES or SIZES.index(size) == 0:
        return None
    candidate = f"{family}.{SIZES[SIZES.index(size) - 1]}"
    return candidate if candidate in EC2_PRICES else None


def graviton_equivalent(instance_type: str) -> str | None:
    family, size = split_type(instance_type)
    target = GRAVITON.get(family)
    if not target:
        return None
    candidate = f"{target}.{size}"
    return candidate if candidate in EC2_PRICES else None


def token_cost(model: str, input_tokens: float, output_tokens: float, cached_tokens: float = 0.0) -> float:
    price_in, price_out = MODEL_PRICES[model]
    uncached = max(input_tokens - cached_tokens, 0)
    return (
        uncached * price_in
        + cached_tokens * price_in * CACHE_READ_FACTOR
        + output_tokens * price_out
    ) / 1_000_000

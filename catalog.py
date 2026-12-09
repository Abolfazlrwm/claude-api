"""Model catalog (from price-comparison.html) and free API presets (from free-api-ranking.html)."""

from __future__ import annotations

import math

# Realistic Claude Desktop agentic usage (5h/day * 30d = 150h/mo):
# ~300M raw input with ~90% Prompt Caching (~60M effective input) + ~18M output (including Thinking & Tool Calls)
MONTHLY_INPUT_MILLIONS = 60.0
MONTHLY_OUTPUT_MILLIONS = 18.0

RAW_MODELS = [
    {"name": "Qwen3.7 Flash", "id": "qwen/qwen3.7-flash", "provider": "Alibaba Qwen", "region": "CN", "power": 70, "in_price": 0.03, "out_price": 0.13},
    {"name": "DeepSeek V4.1 Flash 1017", "id": "deepseek/deepseek-v4.1-flash-1017", "provider": "DeepSeek", "region": "CN", "power": 71, "in_price": 0.02, "out_price": 0.20},
    {"name": "Qwen3 Coder 30B A3B", "id": "qwen/qwen3-coder-30b-a3b-instruct", "provider": "Alibaba Qwen", "region": "CN", "power": 72, "in_price": 0.07, "out_price": 0.28},
    {"name": "Claude Haiku 5.5", "id": "anthropic/claude-haiku-5.5", "provider": "Anthropic", "region": "US", "power": 75, "in_price": 0.10, "out_price": 0.50},
    {"name": "MiniMax M3.1 Flash", "id": "minimax/minimax-m3.1-flash", "provider": "MiniMax", "region": "CN", "power": 75, "in_price": 0.07, "out_price": 0.30},
    {"name": "GPT-6 Luna", "id": "openai/gpt-6-luna", "provider": "OpenAI", "region": "US", "power": 76, "in_price": 0.10, "out_price": 0.50},
    {"name": "DeepSeek V4.1 Flash", "id": "deepseek/deepseek-v4.1-flash", "provider": "DeepSeek", "region": "CN", "power": 78, "in_price": 0.12, "out_price": 0.50},
    {"name": "GLM 5.3", "id": "z-ai/glm-5.3", "provider": "Zhipu AI", "region": "CN", "power": 80, "in_price": 0.07, "out_price": 1.40},
    {"name": "Qwen3 Coder Next", "id": "qwen/qwen3-coder-next", "provider": "Alibaba Qwen", "region": "CN", "power": 81, "in_price": 0.12, "out_price": 0.80},
    {"name": "MiniMax M3", "id": "minimax/minimax-m3", "provider": "MiniMax", "region": "CN", "power": 84, "in_price": 0.30, "out_price": 1.20},
    {"name": "DeepSeek V4 Pro", "id": "deepseek/deepseek-v4-pro", "provider": "DeepSeek", "region": "CN", "power": 88, "in_price": 0.89, "out_price": 1.51},
    {"name": "Kimi K3.1 Pro", "id": "moonshotai/kimi-k3.1-pro", "provider": "Moonshot AI", "region": "CN", "power": 89, "in_price": 0.25, "out_price": 8.10},
    {"name": "Gemini 4 Hydrogen", "id": "google/gemini-4-hydrogen", "provider": "Google", "region": "US", "power": 89, "in_price": 1.50, "out_price": 7.50},
    {"name": "Grok 4.7", "id": "x-ai/grok-4.7", "provider": "xAI", "region": "US", "power": 90, "in_price": 2.00, "out_price": 6.00},
    {"name": "Claude Sonnet 5.5", "id": "anthropic/claude-sonnet-5.5", "provider": "Anthropic", "region": "US", "power": 92, "in_price": 2.00, "out_price": 10.00},
    {"name": "GLM 5.4", "id": "z-ai/glm-5.4", "provider": "Zhipu AI", "region": "CN", "power": 92, "in_price": 1.40, "out_price": 4.40},
    {"name": "GPT-6.2 Sol", "id": "openai/gpt-6.2-sol", "provider": "OpenAI", "region": "US", "power": 93, "in_price": 2.00, "out_price": 10.00},
    {"name": "Qwen4 Max", "id": "qwen/qwen4-max", "provider": "Alibaba Qwen", "region": "CN", "power": 93, "in_price": 1.43, "out_price": 4.28},
    {"name": "Gemini 4 Neon", "id": "google/gemini-4-neon", "provider": "Google", "region": "US", "power": 95, "in_price": 3.00, "out_price": 15.00},
    {"name": "Claude Opus 5.5", "id": "anthropic/claude-opus-5.5", "provider": "Anthropic", "region": "US", "power": 96, "in_price": 4.00, "out_price": 20.00},
    {"name": "GPT-6.2 Astra", "id": "openai/gpt-6.2-astra", "provider": "OpenAI", "region": "US", "power": 98, "in_price": 8.00, "out_price": 40.00},
    {"name": "Claude Fable 5.2", "id": "anthropic/claude-fable-5.2", "provider": "Anthropic", "region": "US", "power": 99, "in_price": 8.00, "out_price": 40.00},
]


def get_catalog_models(
    *, input_millions: float = MONTHLY_INPUT_MILLIONS,
    output_millions: float = MONTHLY_OUTPUT_MILLIONS,
) -> list[dict]:
    """Return models in the panel's usual order with estimated monthly USD costs."""
    if not all(math.isfinite(v) and v >= 0 for v in (input_millions, output_millions)):
        raise ValueError("token volumes must be finite and non-negative")
    result = []
    for m in sorted(RAW_MODELS, key=lambda x: (x["power"], x["in_price"])):
        monthly = round(
            input_millions * m["in_price"] + output_millions * m["out_price"],
            2,
        )
        if not math.isfinite(monthly):
            raise ValueError("token volumes are too large to estimate")
        result.append({**m, "monthly_cost": monthly})
    return result


MODELS_BY_ID = {m["id"]: m for m in get_catalog_models()}


def estimate_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    is_free: bool = False,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    if is_free:
        return 0.0
    info = MODELS_BY_ID.get(model_id)
    if not info:
        # Try partial match on suffix after '/'
        short = model_id.split("/")[-1].lower()
        for mid, entry in MODELS_BY_ID.items():
            if mid.split("/")[-1].lower() == short:
                info = entry
                break
    if not info:
        return 0.0
    # Uncached input at 1.0x, cache writes at ~1.0x, cache reads at ~0.1x of input price
    effective_in = input_tokens + cache_creation_tokens + (cache_read_tokens * 0.1)
    cost = (effective_in / 1_000_000.0) * info["in_price"] + (output_tokens / 1_000_000.0) * info["out_price"]
    return round(cost, 6)


DEFAULT_SLOTS = [
    {
        "alias": "anthropic/claude-haiku-5.5",
        "keyword": "haiku",
        "label": "Claude Haiku 5.5",
        "role": "سریع و اقتصادی",
        "target": "deepseek/deepseek-v4.1-flash-1017",
    },
    {
        "alias": "anthropic/claude-sonnet-5.5",
        "keyword": "sonnet",
        "label": "Claude Sonnet 5.5",
        "role": "پیش‌فرض کدنویسی و کار روزمره",
        "target": "deepseek/deepseek-v4.1-flash",
    },
    {
        "alias": "anthropic/claude-opus-5.5",
        "keyword": "opus",
        "label": "Claude Opus 5.5",
        "role": "تحلیل و کارهای سنگین",
        "target": "deepseek/deepseek-v4-pro",
    },
]


DEFAULT_PROVIDERS = [
    {
        "id": "packet_ai",
        "name": "Packet.ai (Serverless)",
        "enabled": False,
        "is_free": True,
        "format": "openai",
        "base_url": "https://api.packet.ai/v1",
        "signup_url": "https://dash.packet.ai/serverless",
        "api_key": "",
        "model": "deepseek/deepseek-v4.1-flash",
        "suggested_models": ["deepseek/deepseek-v4.1-flash", "minimax/minimax-m3.1-flash"],
        "note": "رایگان نامحدود تا ۱۶ دسامبر ۲۰۲۶ — مناسب Agent و کدنویسی",
        "builtin": True,
    },
    {
        "id": "experiential_labs",
        "name": "Experiential Labs",
        "enabled": False,
        "is_free": True,
        "format": "openai",
        "base_url": "https://platform.experientiallabs.ai/api/v1",
        "signup_url": "https://platform.experientiallabs.ai/models/deepseek-v4.1-flash-uncensored-fast",
        "api_key": "",
        "model": "deepseek-v4.1-flash-uncensored-fast:free",
        "suggested_models": ["deepseek-v4.1-flash-uncensored-fast:free"],
        "note": "کانتکست ۱ میلیون توکنی — پشتیبان رایگان عالی برای Agent",
        "builtin": True,
    },
    {
        "id": "tokenrouter",
        "name": "TokenRouter",
        "enabled": False,
        "is_free": True,
        "format": "openai",
        "base_url": "https://api.tokenrouter.com/v1",
        "signup_url": "https://tokenrouter.com",
        "api_key": "",
        "model": "deepseek-4.1",
        "suggested_models": ["deepseek-4.1"],
        "note": "API رایگان DeepSeek 4.1 — قبل از اتکا دکمه تست Tool Call را بزنید",
        "builtin": True,
    },
    {
        "id": "openrouter",
        "name": "OpenRouter (پشتیبان پولی)",
        "enabled": True,
        "is_free": False,
        "format": "anthropic",
        "base_url": "https://openrouter.ai/api/v1",
        "signup_url": "https://openrouter.ai/keys",
        "api_key": "",
        "model": "",
        "suggested_models": [],
        "note": "پشتیبان اصلی و مطمئن — از مدل انتخابی هر اسلات کلود استفاده می‌کند",
        "builtin": True,
    },
]


def main() -> None:
    """Compare catalogue prices offline; do not load or modify router settings."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Compare model costs using the built-in price catalogue.")
    parser.add_argument("--input-millions", type=float, default=MONTHLY_INPUT_MILLIONS,
                        help="effective input tokens per month, in millions")
    parser.add_argument("--output-millions", type=float, default=MONTHLY_OUTPUT_MILLIONS,
                        help="output tokens per month, in millions")
    parser.add_argument("--budget", type=float, help="maximum estimated monthly cost in USD (inclusive)")
    args = parser.parse_args()
    if args.budget is not None and (not math.isfinite(args.budget) or args.budget < 0):
        parser.error("budget must be finite and non-negative")
    try:
        models = get_catalog_models(input_millions=args.input_millions, output_millions=args.output_millions)
    except ValueError as error:
        parser.error(str(error))
    matches = sorted((m for m in models if args.budget is None or m["monthly_cost"] <= args.budget),
                     key=lambda m: (m["monthly_cost"], m["id"]))
    print(json.dumps({
        "currency": "USD",
        "input_millions": args.input_millions,
        "output_millions": args.output_millions,
        "budget": args.budget,
        "models": [{key: m[key] for key in ("id", "name", "monthly_cost")} for m in matches],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

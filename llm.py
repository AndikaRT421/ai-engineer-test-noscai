"""Send a prompt to the LLM and get JSON text back. Choose the provider with LLM_PROVIDER in .env."""

import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" or "anthropic"

# Price in USD per 1M tokens (input, output). A local model costs nothing.
# The Anthropic price is for claude-opus-5-5; change it if you use another model.
PRICE = {"ollama": (0.0, 0.0), "anthropic": (4.0, 20.0)}

def ask_json(system: str, user: str, schema: dict, model: str) -> tuple[str, int, int]:
    """Return (json_text, input_tokens, output_tokens). The schema limits what the model can write."""
    if PROVIDER == "anthropic":
        import anthropic

        resp = anthropic.Anthropic().messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = next((block.text for block in resp.content if block.type == "text"), "")
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    import ollama

    resp = ollama.chat(
        model=model,
        format=schema,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.message.content, resp.prompt_eval_count or 0, resp.eval_count or 0

def cost_usd(input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICE[PROVIDER]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

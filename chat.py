import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
USD_TO_INR = float(os.getenv("USD_TO_INR", "86.5"))
MAX_TURNS = 20
LOG_PATH = Path("cost_log.csv")

MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

SYSTEM_PROMPT = (
    "You are a concise, helpful engineering assistant. "
    "Keep answers clear and practical."
)


def has_real_api_key() -> bool:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    return bool(key) and not key.startswith("sk-ant-your-key")


def is_retryable_api_error(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.RateLimitError):
        return True
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return True
    return isinstance(exc, anthropic.APIConnectionError)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> tuple[float, float]:
    in_rate, out_rate = MODEL_PRICING_USD_PER_M.get(model, (1.00, 5.00))
    cost_usd = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    cost_inr = cost_usd * USD_TO_INR
    return cost_usd, cost_inr


def log_call(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    cost_inr: float,
    mode: str = "live",
) -> None:
    file_exists = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp_utc",
                "model",
                "mode",
                "input_tokens",
                "output_tokens",
                "cost_usd",
                "cost_inr",
            ])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            model,
            mode,
            input_tokens,
            output_tokens,
            f"{cost_usd:.6f}",
            f"{cost_inr:.4f}",
        ])


@retry(
    retry=retry_if_exception(is_retryable_api_error),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def stream_turn_live(
    client: anthropic.Anthropic,
    history: list[dict[str, str]],
) -> tuple[str, int, int]:
    chunks: list[str] = []
    with client.messages.stream(
        model=MODEL,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=history,
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            chunks.append(text)
        print()
        final_msg = stream.get_final_message()

    usage = final_msg.usage
    return "".join(chunks), usage.input_tokens, usage.output_tokens


def stream_turn_simulated(history: list[dict[str, str]]) -> tuple[str, int, int]:
    last_user_msg = history[-1]["content"] if history else ""
    reply = (
        f"[Simulated offline reply] Received turn {len(history) // 2 + 1}: '{last_user_msg}'. "
        "Add a real ANTHROPIC_API_KEY to .env for live Claude streaming."
    )
    for word in reply.split(" "):
        print(word + " ", end="", flush=True)
        time.sleep(0.03)
    print()

    # Approximate token growth as conversation history accumulates
    history_chars = sum(len(m["content"]) for m in history) + len(SYSTEM_PROMPT)
    in_tok = max(10, history_chars // 4)
    out_tok = max(8, len(reply) // 4)
    return reply, in_tok, out_tok


def main() -> None:
    live_mode = has_real_api_key()
    client = anthropic.Anthropic() if live_mode else None
    history: list[dict[str, str]] = []
    total_usd = 0.0

    mode_label = "LIVE API" if live_mode else "SIMULATED (no ANTHROPIC_API_KEY in .env)"
    print(f"Streaming CLI ready ({MODEL}) [{mode_label}]. Type 'exit' or 'quit' to stop.\n")

    for turn in range(1, MAX_TURNS + 1):
        user_input = input(f"[Turn {turn}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        history.append({"role": "user", "content": user_input})
        print("Assistant: ", end="", flush=True)

        try:
            if live_mode and client is not None:
                reply, in_tok, out_tok = stream_turn_live(client, history)
            else:
                reply, in_tok, out_tok = stream_turn_simulated(history)
        except Exception as exc:
            history.pop()
            print(f"\n[Error] Request failed after retries: {exc}\n")
            continue

        history.append({"role": "assistant", "content": reply})
        cost_usd, cost_inr = estimate_cost(MODEL, in_tok, out_tok)
        total_usd += cost_usd
        log_call(
            MODEL,
            in_tok,
            out_tok,
            cost_usd,
            cost_inr,
            mode="live" if live_mode else "simulated",
        )

        print(
            f"  -> tokens: in={in_tok}, out={out_tok} | "
            f"turn=${cost_usd:.6f} (₹{cost_inr:.4f}) | "
            f"session=${total_usd:.6f}\n"
        )


if __name__ == "__main__":
    main()
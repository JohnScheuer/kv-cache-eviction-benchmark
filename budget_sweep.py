import gc
import json
import os
import time
from datetime import UTC, datetime

import pandas as pd
import torch

from kv_eviction_benchmark import (
    DEVICE,
    EVAL_LEN,
    MODEL_NAME,
    PREFIX_LEN,
    PROMPTS,
    build_long_ids,
    evaluate_policy,
    load_model,
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("KV-CACHE EVICTION BUDGET SWEEP")
    print("=" * 60)

    budgets = [64, 128, 192, 256, 384]

    policies = [{"name": "full", "type": "full", "budget": 640}]
    for b in budgets:
        policies.append({"name": f"sliding_{b}", "type": "sliding", "budget": b})
        policies.append({"name": f"sink8_window{b-8}", "type": "sink_window", "sink": 8, "window": b-8, "budget": b})
        policies.append({"name": f"attention_{b}", "type": "attention", "budget": b})

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "model": MODEL_NAME,
        "prefix_len": PREFIX_LEN,
        "eval_len": EVAL_LEN,
        "budgets": budgets,
    }

    tokenizer, model = load_model()
    rows = []

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n--- Prompt: {prompt_name} ---")
        full_ids = build_long_ids(tokenizer, prompt_text, PREFIX_LEN + EVAL_LEN)

        for policy in policies:
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            result = evaluate_policy(model, full_ids, policy)

            row = {
                "prompt": prompt_name,
                "policy": policy["name"],
                "policy_type": policy["type"],
                "target_budget": policy.get("budget", PREFIX_LEN + EVAL_LEN),
                "ppl": result["ppl"],
                "mean_step_ms": result["mean_step_ms"],
                "mean_cache_tokens": result["mean_cache_tokens"],
            }
            rows.append(row)

            print(
                f"  {policy['name']:18s} | "
                f"PPL: {row['ppl']:8.4f} | "
                f"Cache: {row['mean_cache_tokens']:5.1f} tok"
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "budget_sweep_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()

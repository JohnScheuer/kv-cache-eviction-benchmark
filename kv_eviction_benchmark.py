import gc
import json
import os
import random
import time
from datetime import UTC, datetime

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

MODEL_NAME = "gpt2-medium"

PROMPTS = {
    "repetitive": (
        "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
        "The cat sat on the mat. The cat sat on the mat."
    ),
    "wikipedia_style": (
        "The Graphics Processing Unit (GPU) is a specialized electronic circuit "
        "designed to rapidly manipulate and alter memory to accelerate the creation "
        "of images in a frame buffer intended for output to a display device. GPUs "
        "are used in embedded systems, mobile phones, personal computers, workstations, "
        "and game consoles."
    ),
    "technical_ml": (
        "Transformer models use self-attention mechanisms to process sequences "
        "in parallel rather than sequentially. Each layer computes attention scores "
        "between all pairs of tokens, allowing the model to capture long-range "
        "dependencies effectively."
    ),
    "creative_fiction": (
        "The old lighthouse keeper climbed the winding stairs one last time, "
        "his weathered hands gripping the iron railing as the storm outside "
        "howled with a fury he had never witnessed in forty years at the cape."
    ),
    "dialogue": (
        '"What do you think about the future of AI?" asked Sarah. '
        '"I think it will change everything," replied Marcus, '
        '"but not in the way most people expect."'
    ),
}

POLICIES = [
    {"name": "full", "type": "full"},
    {"name": "sliding_64", "type": "sliding", "budget": 64},
    {"name": "sliding_128", "type": "sliding", "budget": 128},
    {"name": "sink4_window60", "type": "sink_window", "sink": 4, "window": 60},
    {"name": "sink8_window56", "type": "sink_window", "sink": 8, "window": 56},
    {"name": "random_64", "type": "random", "budget": 64, "seed": 123},
    {"name": "attention_64", "type": "attention", "budget": 64},
]

PREFIX_LEN = 512
EVAL_LEN = 128   # we will score EVAL_LEN-1 tokens under eviction
DTYPE = torch.float16


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    # eager attention so output_attentions works reliably for attention policy
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=DTYPE,
            attn_implementation="eager",
        )
    except TypeError:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=DTYPE,
                attn_implementation="eager",
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=DTYPE,
            )
            if hasattr(model.config, "_attn_implementation"):
                model.config._attn_implementation = "eager"

    model.eval().to(DEVICE)
    return tokenizer, model


def build_long_ids(tokenizer, base_text, total_len):
    chunk = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    parts = []
    total = 0
    while total < total_len:
        parts.append(chunk)
        total += chunk.numel()
    ids = torch.cat(parts)[:total_len]
    return ids.unsqueeze(0).to(DEVICE)


def cache_memory_mb(cache):
    total_bytes = 0
    for layer in cache.layers:
        total_bytes += layer.keys.numel() * layer.keys.element_size()
        total_bytes += layer.values.numel() * layer.values.element_size()
    return total_bytes / (1024 ** 2)


def apply_keep_indices(cache, positions, scores, keep_indices):
    """
    Keep only selected sequence positions from the cache.
    keep_indices are indices into the current cache axis (0..len-1), sorted ascending.
    """
    keep_indices = sorted(set(int(i) for i in keep_indices))
    idx = torch.tensor(keep_indices, device=DEVICE, dtype=torch.long)

    for layer in cache.layers:
        layer.keys = layer.keys.index_select(2, idx)
        layer.values = layer.values.index_select(2, idx)

    positions = [positions[i] for i in keep_indices]
    scores = scores.index_select(0, idx)

    return cache, positions, scores


def apply_policy(cache, positions, scores, policy):
    n = len(positions)

    if policy["type"] == "full":
        return cache, positions, scores

    if policy["type"] == "sliding":
        budget = policy["budget"]
        if n <= budget:
            return cache, positions, scores
        keep = list(range(n - budget, n))
        return apply_keep_indices(cache, positions, scores, keep)

    if policy["type"] == "sink_window":
        sink = policy["sink"]
        window = policy["window"]
        budget = sink + window
        if n <= budget:
            return cache, positions, scores

        keep = []
        # keep sink tokens by original absolute positions 0..sink-1 if present
        keep.extend([i for i, pos in enumerate(positions) if pos < sink])

        # keep recent window by cache order
        keep.extend(list(range(max(0, n - window), n)))

        keep = sorted(set(keep))
        return apply_keep_indices(cache, positions, scores, keep)

    if policy["type"] == "random":
        budget = policy["budget"]
        if n <= budget:
            return cache, positions, scores

        rng = random.Random(policy.get("seed", 123) + n)

        # always keep the most recent token
        must_keep = [n - 1]
        candidates = list(range(n - 1))
        k = budget - len(must_keep)
        chosen = rng.sample(candidates, k) if k > 0 else []
        keep = sorted(chosen + must_keep)
        return apply_keep_indices(cache, positions, scores, keep)

    if policy["type"] == "attention":
        budget = policy["budget"]
        if n <= budget:
            return cache, positions, scores

        # always keep the most recent token
        must_keep = {n - 1}
        remaining_budget = budget - 1

        # choose top attention-score tokens among the rest
        score_vals = scores[:-1]
        topk = torch.topk(score_vals, k=remaining_budget, largest=True).indices.tolist()
        keep = sorted(set(topk) | must_keep)
        return apply_keep_indices(cache, positions, scores, keep)

    raise ValueError(f"Unknown policy: {policy}")


def evaluate_policy(model, full_ids, policy):
    """
    Teacher-forced decode under eviction policy.

    We prefill the first PREFIX_LEN tokens, then evaluate the next EVAL_LEN-1 predictions.
    We use explicit absolute position_ids so GPT-2 sees the correct original positions
    even after cache eviction.
    """
    need_attn = (policy["type"] == "attention")

    prefix_ids = full_ids[:, :PREFIX_LEN]
    continuation = full_ids[:, PREFIX_LEN: PREFIX_LEN + EVAL_LEN]

    with torch.inference_mode():
        # Prefill full prefix
        out = model(
            input_ids=prefix_ids,
            use_cache=True,
            return_dict=True,
            output_attentions=need_attn,
        )

    cache = out.past_key_values
    positions = list(range(PREFIX_LEN))
    scores = torch.zeros(PREFIX_LEN, device=DEVICE)

    # Optional: initialize attention scores from last prefill token
    if need_attn and out.attentions is not None:
        try:
            stacked = torch.stack([a[0, :, -1, :] for a in out.attentions], dim=0)  # [layers, heads, seq]
            mean_attn = stacked.mean(dim=(0, 1))
            scores[:mean_attn.shape[0]] += mean_attn.to(scores.device)
        except Exception:
            pass

    # Apply policy immediately after prefill
    cache, positions, scores = apply_policy(cache, positions, scores, policy)

    losses = []
    step_times = []
    cache_sizes = []
    cache_mbs = []

    # We evaluate EVAL_LEN-1 predictions:
    # feed continuation[t], score continuation[t+1]
    for t in range(EVAL_LEN - 1):
        input_tok = continuation[:, t:t+1]
        target_tok = continuation[:, t+1:t+2]

        abs_pos = PREFIX_LEN + t
        position_ids = torch.tensor([[abs_pos]], device=DEVICE, dtype=torch.long)

        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(
                input_ids=input_tok,
                past_key_values=cache,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
                output_attentions=need_attn,
            )
        sync()
        step_ms = (time.perf_counter() - t0) * 1000.0
        step_times.append(step_ms)

        logits = out.logits[:, -1, :].float()
        loss = F.cross_entropy(logits, target_tok.squeeze(1))
        losses.append(loss.item())

        cache = out.past_key_values

        # update state with the just-fed token
        positions.append(abs_pos)
        scores = torch.cat([scores, torch.zeros(1, device=DEVICE)], dim=0)

        # attention accumulation for attention-based eviction
        if need_attn and out.attentions is not None:
            try:
                stacked = torch.stack([a[0, :, -1, :] for a in out.attentions], dim=0)  # [layers, heads, seq]
                mean_attn = stacked.mean(dim=(0, 1))  # [seq]
                m = min(mean_attn.shape[0], scores.shape[0])
                scores[:m] += mean_attn[:m].to(scores.device)
            except Exception:
                pass

        cache, positions, scores = apply_policy(cache, positions, scores, policy)

        cache_sizes.append(len(positions))
        cache_mbs.append(cache_memory_mb(cache))

    mean_loss = sum(losses) / len(losses)
    ppl = float(torch.exp(torch.tensor(mean_loss)).item())
    mean_step_ms = sum(step_times) / len(step_times)
    throughput = 1000.0 / mean_step_ms

    return {
        "ppl": ppl,
        "mean_loss": mean_loss,
        "mean_step_ms": mean_step_ms,
        "throughput_tok_s": throughput,
        "mean_cache_tokens": sum(cache_sizes) / len(cache_sizes),
        "max_cache_tokens": max(cache_sizes),
        "mean_cache_mb": sum(cache_mbs) / len(cache_mbs),
        "max_cache_mb": max(cache_mbs),
        "scored_tokens": len(losses),
    }


def main():
    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model": MODEL_NAME,
        "prefix_len": PREFIX_LEN,
        "eval_len": EVAL_LEN,
        "policies": [p["name"] for p in POLICIES],
        "prompts": list(PROMPTS.keys()),
    }

    print(json.dumps(metadata, indent=2))

    tokenizer, model = load_model()

    rows = []

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt_name}")
        print(f"{'='*60}")

        full_ids = build_long_ids(tokenizer, prompt_text, PREFIX_LEN + EVAL_LEN)

        baseline_row = None

        for policy in POLICIES:
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            print(f"[run] policy={policy['name']}")
            result = evaluate_policy(model, full_ids, policy)

            row = {
                "prompt": prompt_name,
                "policy": policy["name"],
                "ppl": result["ppl"],
                "mean_loss": result["mean_loss"],
                "mean_step_ms": result["mean_step_ms"],
                "throughput_tok_s": result["throughput_tok_s"],
                "mean_cache_tokens": result["mean_cache_tokens"],
                "max_cache_tokens": result["max_cache_tokens"],
                "mean_cache_mb": result["mean_cache_mb"],
                "max_cache_mb": result["max_cache_mb"],
                "scored_tokens": result["scored_tokens"],
            }

            if policy["name"] == "full":
                baseline_row = row
                row["ppl_delta_vs_full"] = 0.0
                row["slowdown_vs_full"] = 1.0
                row["cache_reduction_vs_full_pct"] = 0.0
            else:
                row["ppl_delta_vs_full"] = None
                row["slowdown_vs_full"] = None
                row["cache_reduction_vs_full_pct"] = None

            rows.append(row)

            print(
                f"  ppl={row['ppl']:.4f}  "
                f"step={row['mean_step_ms']:.2f} ms  "
                f"tput={row['throughput_tok_s']:.1f} tok/s  "
                f"cache={row['mean_cache_tokens']:.1f} tok"
            )

        # fill deltas vs full for this prompt
        if baseline_row is not None:
            for r in rows:
                if r["prompt"] != prompt_name or r["policy"] == "full":
                    continue
                r["ppl_delta_vs_full"] = r["ppl"] - baseline_row["ppl"]
                r["slowdown_vs_full"] = r["mean_step_ms"] / baseline_row["mean_step_ms"]
                r["cache_reduction_vs_full_pct"] = (
                    1.0 - (r["mean_cache_tokens"] / baseline_row["mean_cache_tokens"])
                ) * 100.0

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "kv_eviction_results.csv")
    out_json = os.path.join(RESULTS_DIR, "metadata.json")
    df.to_csv(out_csv, index=False)

    with open(out_json, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved: {out_csv}")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    summary = df.groupby("policy")[[
        "ppl",
        "ppl_delta_vs_full",
        "mean_step_ms",
        "throughput_tok_s",
        "mean_cache_tokens",
        "cache_reduction_vs_full_pct",
    ]].mean().round(4)

    print(summary.to_string())


if __name__ == "__main__":
    main()

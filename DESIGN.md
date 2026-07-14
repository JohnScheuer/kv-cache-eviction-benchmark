# Design — kv-cache-eviction-benchmark

For findings and usage, see [README.md](README.md).

---

## Objective

Measure how different KV-cache eviction policies trade off:

- quality
- cache size
- latency
- throughput

The benchmark answers:

> Which tokens should a serving engine keep when it cannot retain the full KV-cache?

---

## Core Idea

This benchmark evaluates decode under **real cache eviction**, not prompt truncation.

It keeps:
- full original token identities
- original absolute position IDs
- real `DynamicCache` objects from Transformers

Then it selectively removes KV entries according to a policy.

This makes it a much cleaner serving benchmark than naive input truncation.

---

## Architecture

    ┌──────────────────────────────────────────────┐
    │             Long input sequence              │
    │  prompt repeated until prefix+eval length    │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │             Full prefill phase               │
    │  First 512 tokens loaded into KV-cache       │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │          Apply eviction policy               │
    │  Crop / filter cache layers + positions      │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │       Teacher-forced continuation decode     │
    │  128 tokens scored under eviction policy     │
    │  absolute position_ids preserved             │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │            Metrics collection                │
    │  perplexity, ms/token, tok/s, cache size     │
    └──────────────────────────────────────────────┘

---

## Policies

### full
Keep the entire KV-cache.
Reference baseline.

### sliding
Keep only the most recent tokens.

### sink_window
Keep:
- first 8 sink tokens
- most recent window

### random
Keep a random subset of tokens at fixed budget.

### attention
Keep the highest-scoring tokens by accumulated attention mass.

---

## DynamicCache manipulation

Transformers 5.13 returns `DynamicCache`.

Each layer lives in:

- `cache.layers[i].keys`
- `cache.layers[i].values`

with shape:

- `[batch, heads, seq, head_dim]`

Two update patterns are used:

### crop(n)
Keeps the first `n` sequence positions.

### index_select(2, idx)
Keeps an arbitrary subset of sequence positions across all layers and heads.

This is how sink-preserving, random, and attention-based eviction are implemented.

---

## Why preserve absolute positions?

GPT-2 uses learned absolute positional embeddings.

If a token originally at position 500 is moved to position 60,
the benchmark would measure positional corruption, not cache eviction quality.

So the benchmark preserves:
- original token content
- original absolute position IDs
- only KV entries are removed

---

## Why teacher-forced decode?

Instead of sampling new tokens, the benchmark uses the known continuation:

- feed token `t`
- predict token `t+1`
- compute cross-entropy / perplexity

This isolates cache-eviction quality without generation randomness.

---

## Two Regimes Discovered

### Regime 1 — Extreme compression
At tiny cache budgets (e.g. 64 tokens):

- sink-preserving policies are best
- naive sliding is catastrophic
- attention-based eviction helps, but is not the best yet

### Regime 2 — Moderate / high budget
At larger cache budgets (128–384):

- attention-based eviction overtakes sink heuristics
- by budget 384, it becomes almost lossless

This is the main systems insight of the project.

---

## Main Empirical Pattern

- `sliding_64` → catastrophic degradation
- `sink8_window56` → best low-budget heuristic
- `attention_256` → near-full quality at ~50% cache size
- `attention_384` → almost identical to full cache at ~33% memory reduction

This shows that the “best eviction policy” depends strongly on available memory budget.

---

## File Structure

    kv-cache-eviction-benchmark/
    ├── kv_eviction_benchmark.py
    ├── budget_sweep.py
    ├── plot_eviction.py
    ├── plot_budget_sweep.py
    ├── README.md
    ├── DESIGN.md
    ├── LICENSE
    ├── requirements.txt
    ├── results/
    └── plots/

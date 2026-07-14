import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("results/budget_sweep_results.csv")

# ──────────────────────────────────────────────────────────────────────────
# Aggregate by policy type + budget
# ──────────────────────────────────────────────────────────────────────────
agg = (
    df.groupby(["policy_type", "target_budget"], as_index=False)
      .agg({
          "ppl": "mean",
          "mean_cache_tokens": "mean",
      })
)

full_ppl = (
    df[df["policy"] == "full"]["ppl"].mean()
)

# Save aggregated summary
agg.to_csv("results/budget_sweep_summary.csv", index=False)

# ──────────────────────────────────────────────────────────────────────────
# Best policy by exact budget (excluding full)
# ──────────────────────────────────────────────────────────────────────────
non_full = df[df["policy"] != "full"].copy()

best_rows = []
for budget in sorted(non_full["target_budget"].unique()):
    sub = non_full[non_full["target_budget"] == budget].copy()

    # mean across prompts per exact policy
    policy_means = (
        sub.groupby(["policy", "policy_type"], as_index=False)
           .agg({
               "ppl": "mean",
               "mean_cache_tokens": "mean",
           })
           .sort_values("ppl")
    )

    best = policy_means.iloc[0]
    best_rows.append({
        "target_budget": int(budget),
        "best_policy": best["policy"],
        "best_policy_type": best["policy_type"],
        "best_mean_ppl": best["ppl"],
        "best_mean_cache_tokens": best["mean_cache_tokens"],
        "baseline_full_ppl": full_ppl,
        "ppl_ratio_vs_full": best["ppl"] / full_ppl,
    })

best_df = pd.DataFrame(best_rows)
best_df.to_csv("results/best_policy_by_budget.csv", index=False)

print("=== Best policy by budget ===")
print(best_df.to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────
# Plot 1 — Mean PPL vs budget by policy type
# ──────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

colors = {
    "sliding": "#E74C3C",
    "sink_window": "#27AE60",
    "attention": "#F1C40F",
}

labels = {
    "sliding": "Sliding Window",
    "sink_window": "Sink (8) + Window",
    "attention": "Attention-based",
}

for ptype in ["sliding", "sink_window", "attention"]:
    sub = agg[agg["policy_type"] == ptype].sort_values("target_budget")
    ax.plot(
        sub["target_budget"],
        sub["ppl"],
        marker="o",
        linewidth=2,
        markersize=8,
        color=colors[ptype],
        label=labels[ptype],
    )

ax.axhline(full_ppl, color="#4C9BE8", linestyle="--", linewidth=2,
           label=f"Full Cache Baseline (PPL={full_ppl:.2f})")

ax.set_yscale("log")
ax.set_xlabel("KV-Cache Budget (Tokens)", fontsize=12)
ax.set_ylabel("Mean Perplexity (Log Scale)", fontsize=12)
ax.set_title("Perplexity vs KV-Cache Budget", fontsize=14)
ax.grid(True, alpha=0.3, which="both")
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("plots/budget_sweep_ppl.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/budget_sweep_ppl.png")

# ──────────────────────────────────────────────────────────────────────────
# Plot 2 — Best policy by budget
# ──────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

bar_colors = {
    "sliding": "#E74C3C",
    "sink_window": "#27AE60",
    "attention": "#F1C40F",
}

x_labels = [str(int(x)) for x in best_df["target_budget"]]
y_vals = best_df["best_mean_ppl"].values
c_vals = [bar_colors[t] for t in best_df["best_policy_type"]]

bars = ax.bar(x_labels, y_vals, color=c_vals)

for i, row in best_df.iterrows():
    ax.text(
        i,
        row["best_mean_ppl"] * 1.08,
        row["best_policy"].replace("_", "\n"),
        ha="center",
        va="bottom",
        fontsize=8,
        rotation=0,
    )

ax.axhline(full_ppl, color="#4C9BE8", linestyle="--", linewidth=2,
           label=f"Full baseline ({full_ppl:.2f})")

ax.set_yscale("log")
ax.set_xlabel("KV-Cache Budget (Tokens)", fontsize=12)
ax.set_ylabel("Best Mean Perplexity (Log Scale)", fontsize=12)
ax.set_title("Best Eviction Policy at Each Cache Budget", fontsize=14)
ax.grid(True, alpha=0.3, which="both", axis="y")

legend_handles = [
    mpatches.Patch(color="#27AE60", label="Sink + Window"),
    mpatches.Patch(color="#F1C40F", label="Attention-based"),
    mpatches.Patch(color="#E74C3C", label="Sliding"),
]
ax.legend(handles=legend_handles + [plt.Line2D([0], [0], color="#4C9BE8", linestyle="--", label="Full baseline")])

plt.tight_layout()
plt.savefig("plots/best_policy_by_budget.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/best_policy_by_budget.png")

# ──────────────────────────────────────────────────────────────────────────
# Plot 3 — Relative quality loss vs budget
# ──────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

for ptype in ["sliding", "sink_window", "attention"]:
    sub = agg[agg["policy_type"] == ptype].sort_values("target_budget").copy()
    sub["ppl_ratio_vs_full"] = sub["ppl"] / full_ppl
    ax.plot(
        sub["target_budget"],
        sub["ppl_ratio_vs_full"],
        marker="o",
        linewidth=2,
        markersize=8,
        color=colors[ptype],
        label=labels[ptype],
    )

ax.axhline(1.0, color="#4C9BE8", linestyle="--", linewidth=2, label="Full baseline")
ax.set_yscale("log")
ax.set_xlabel("KV-Cache Budget (Tokens)", fontsize=12)
ax.set_ylabel("PPL / Full-cache PPL (Log Scale)", fontsize=12)
ax.set_title("Relative Quality Loss vs Cache Budget", fontsize=14)
ax.grid(True, alpha=0.3, which="both")
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("plots/budget_sweep_relative_loss.png", dpi=180, bbox_inches="tight")
plt.close()
print("plot: plots/budget_sweep_relative_loss.png")

# ──────────────────────────────────────────────────────────────────────────
# Nice terminal summary
# ──────────────────────────────────────────────────────────────────────────
print("\n=== Mean PPL at 50% Compression (Budget = 256) ===")
b256 = agg[agg["target_budget"] == 256].sort_values("ppl")
print(b256[["policy_type", "ppl"]].to_string(index=False))

print(f"\nBaseline (Full): {full_ppl:.4f}")

print("\n=== Final takeaway ===")
for _, row in best_df.iterrows():
    print(
        f"Budget {int(row['target_budget']):>3d}: "
        f"{row['best_policy']:<18s}  "
        f"PPL={row['best_mean_ppl']:.4f}  "
        f"({row['ppl_ratio_vs_full']:.1f}× full)"
    )

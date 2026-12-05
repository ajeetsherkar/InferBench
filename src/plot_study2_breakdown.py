import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

INPUT = Path("results/study2.csv")
OUTPUT_CSV = Path("results/study2_breakdown.csv")
OUTPUT_PNG = Path("results/study2_breakdown.png")

groups = defaultdict(list)

with INPUT.open(newline="") as f:
    reader = csv.DictReader(f)

    required = {
        "status",
        "quantization",
        "target_prompt_tokens",
        "server_prompt_ms",
        "server_generation_ms",
    }

    missing = required - set(reader.fieldnames or [])
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    for row in reader:
        if row["status"] != "success":
            continue

        quant = row["quantization"]
        prompt = int(row["target_prompt_tokens"])

        groups[(quant, prompt)].append((
            float(row["server_prompt_ms"]),
            float(row["server_generation_ms"]),
        ))

quantizations = ["Q4_K_M", "Q8_0"]
rows = []

for quant in quantizations:
    available = sorted(
        prompt for q, prompt in groups if q == quant
    )

    if not available:
        raise SystemExit(f"No successful data for {quant}")

    for prompt in [available[0], available[-1]]:
        samples = groups[(quant, prompt)]

        if len(samples) != 5:
            raise SystemExit(
                f"Expected 5 samples for {quant}, {prompt}; "
                f"found {len(samples)}"
            )

        prefill = sum(x[0] for x in samples) / len(samples)
        decode = sum(x[1] for x in samples) / len(samples)
        total = prefill + decode

        rows.append({
            "quantization": quant,
            "prompt_tokens": prompt,
            "sample_count": len(samples),
            "mean_prefill_ms": round(prefill, 3),
            "mean_decode_ms": round(decode, 3),
            "combined_server_time_ms": round(total, 3),
            "prefill_share_percent": round(prefill / total * 100, 2),
            "decode_share_percent": round(decode / total * 100, 2),
        })

with OUTPUT_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

labels = [
    f"{r['quantization']}\n{r['prompt_tokens']} tokens"
    for r in rows
]

prefill_shares = [r["prefill_share_percent"] for r in rows]
decode_shares = [r["decode_share_percent"] for r in rows]

x = list(range(len(rows)))

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(x, prefill_shares, label="Prefill")
ax.bar(
    x,
    decode_shares,
    bottom=prefill_shares,
    label="Decode",
)

for i, (p, d) in enumerate(zip(prefill_shares, decode_shares)):
    ax.text(i, p / 2, f"{p:.1f}%", ha="center", va="center")
    ax.text(i, p + d / 2, f"{d:.1f}%", ha="center", va="center")

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of combined server time (%)")
ax.set_title("Study 2: Prefill vs Decode Time Breakdown")
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight")
plt.close(fig)

print("========== BREAKDOWN TABLE ==========")
for row in rows:
    print(row)

print("\nPASS: Breakdown CSV created:", OUTPUT_CSV)
print("PASS: Stacked-bar figure created:", OUTPUT_PNG)

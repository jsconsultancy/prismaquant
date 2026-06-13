"""Render the p506mix conc-16 TPS chart for the bench report.

Reads results/bench_c16-tier3.json and results/bench_c16-tier2.json
(concurrency ladder 1,2,4,8,16) plus the fixed PQ-5.06-native reference
points (1/4/8, measured 2026-06-12 on the same harness), renders a PNG.

Run in the eugr container:
  docker run --rm -v /home/jason/bench:/bench -w /bench <img> \
    bash -c "pip install -q matplotlib && python3 render_conc16_chart.py"
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(label):
    d = json.load(open(f"results/bench_{label}.json"))
    xs = [r["concurrency"] for r in d["runs"]]
    ys = [r["agg_tok_s"] for r in d["runs"]]
    return xs, ys, d.get("mtp_acceptance_pct")


x2, y2, acc2 = load("c16-tier2")    # codes8 Tier-2 (production)
x3, y3, acc3 = load("c16-tier3")    # Tier-3 (prefill path)

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
ax.plot(x2, y2, "o-", lw=2.4, ms=7, color="#2ca02c",
        label=f"p506mix — Tier-2 codes8 (production)  [MTP {acc2}%]")
ax.plot(x3, y3, "s-", lw=2, ms=6, color="#d62728",
        label=f"p506mix — Tier-3 native W6A8 prefill  [MTP {acc3}%]")
ax.plot([1, 2, 4, 8, 16], [58, 87, 133, 204, 309], "D:", lw=1.3, ms=5,
        color="#1f77b4", alpha=0.7,
        label="p506mix — Tier-2 packed gather (pre-codes8)")
ax.plot([1, 4, 8], [65.0, 152.3, 251.2], "^--", lw=1.5, ms=7,
        color="#7f7f7f", alpha=0.8,
        label="PQ-5.06 native fp8-escalation (reference)")

for xs, ys, c in ((x2, y2, "#2ca02c"), (x3, y3, "#d62728")):
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=c)

ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16])
ax.set_xticklabels(["1", "2", "4", "8", "16"])
ax.set_xlabel("Concurrent requests")
ax.set_ylabel("Aggregate decode throughput (tok/s)")
ax.set_title(
    "Qwopus3.6-35B p506mix (NVFP4 + MXFP6 4/6/8/16 mix, 4.981 bpp)\n"
    "DGX Spark GB10 — kv fp8, MTP k=3, 512-tok completions (2026-06-13)"
)
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig("results/p506mix_conc16_tps.png")
print("CHART_OK results/p506mix_conc16_tps.png")

"""Generate scientific figures directly from recorded JSON experiment results."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    pilot = json.loads(Path("results/benchmark_pilot.json").read_text(encoding="utf-8"))
    demo = json.loads(Path("results/demo_12_stage.json").read_text(encoding="utf-8"))

    # Figure 1: Pilot Experiment Paired Mean Differences with 95% Bootstrap CIs
    exp_ids = list(pilot.keys())
    diffs = [pilot[k]["statistics"]["mean_diff"] for k in exp_ids]
    lows = [diffs[i] - pilot[k]["statistics"]["ci95_low"] for i, k in enumerate(exp_ids)]
    highs = [pilot[k]["statistics"]["ci95_high"] - diffs[i] for i, k in enumerate(exp_ids)]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
    ax.errorbar(exp_ids, diffs, yerr=[lows, highs], fmt="o", capsize=5, color="#0284c7", ecolor="#38bdf8", linewidth=2)
    ax.set_title("SYNAPSE-X Pilot Experiments: Paired Mean Difference (Treatment - Baseline)")
    ax.set_ylabel("Fitness Difference (95% Bootstrap CI)")
    ax.set_xlabel("Experiment ID")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_pilot_experiments.png", dpi=180)
    plt.close(fig)

    # Figure 2: 12-Stage Demonstration Distance & Stability Progression
    stage_names = []
    dists = []
    stabs = []
    for st in demo["stages"]:
        if "metrics" in st:
            stage_names.append(f"S{st['stage']}")
            dists.append(st["metrics"]["distance_x"])
            stabs.append(st["metrics"]["stability"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax1.bar(stage_names, dists, color=["#94a3b8", "#94a3b8", "#10b981", "#38bdf8", "#f59e0b"][:len(stage_names)])
    ax1.axhline(0.0, color="#475569", linewidth=0.8)
    ax1.set_title("Distance Travelled Across Demo Stages")
    ax1.set_ylabel("Distance X (m)")
    ax2.bar(stage_names, stabs, color="#6366f1")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Postural Stability Across Demo Stages")
    ax2.set_ylabel("Stability [0, 1]")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_12stage_demo.png", dpi=180)
    plt.close(fig)

    # Figure 3: Stage 12 Matched Baseline Comparison
    s12 = [s for s in demo["stages"] if s["stage"] == 12][0]
    labels = ["PID Baseline", "CPG Baseline", "SYNAPSE-X Co-Evolved"]
    d_vals = [s12["pid"]["distance_x"], s12["cpg"]["distance_x"], s12["synapse_x"]["distance_x"]]
    f_vals = [s12["pid"]["fitness"], s12["cpg"]["fitness"], s12["synapse_x"]["fitness"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.8))
    ax1.bar(labels, d_vals, color=["#64748b", "#94a3b8", "#10b981"])
    ax1.axhline(0.0, color="#334155", linewidth=0.8)
    ax1.set_title("Distance Travelled (Uneven Terrain)")
    ax1.set_ylabel("Distance X (m)")
    ax2.bar(labels, f_vals, color=["#64748b", "#94a3b8", "#0284c7"])
    ax2.set_title("Multi-Objective Fitness")
    ax2.set_ylabel("Fitness J")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_baseline_comparison.png", dpi=180)
    plt.close(fig)
    print("Generated 3 figures in results/figures/")


if __name__ == "__main__":
    main()

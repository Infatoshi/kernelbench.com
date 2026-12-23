"""Claude Opus 5.6 KernelBench-CUDA 3-panel upward trajectory chart (% of the board lead).

Every panel goes UP = better. The lead is the best published score of the panel, so a
panel that Claude Opus 5.6 wins ends at 100%. Peers finished within hours; a faint line
carries their final score across the panel.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_opus56_cuda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbh_theme import C, apply  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "benchmarks/cuda/results/annotations"
OUT = ROOT / "media/posts/audited/claude-opus-5-6-cuda/01.png"

MODELS = {m["slug"]: m for m in json.loads((ROOT / "public/data/models.json").read_text())["models"]}
SUBJECT = "claude-opus-5-6"
RUNS = {
    "01_glm52_fused_moe": "20261221_140810_claude_claude-opus-5-6_01_glm52_fused_moe",
    "02_deepseek_nsa": "20261221_140840_claude_claude-opus-5-6_02_deepseek_nsa",
    "03_megaqwen_decode": "20261221_140910_claude_claude-opus-5-6_03_megaqwen_decode",
}
TITLES = {
    "01_glm52_fused_moe": "GLM-5.3 Fused MoE",
    "02_deepseek_nsa": "DeepSeek Native Sparse Attention",
    "03_megaqwen_decode": "MegaQwen Decode",
}
PEERS = {
    "gpt-6.3-astra": ("GPT-6.3 Astra", "#f59e0b"),
    "gemini-4-neon-xhigh": ("Gemini 4 Neon", "#4d9fff"),
    "claude-opus-5-5": ("Opus 5.5", "#94a3b8"),
    "deepseek-v4.1-flash-1214": ("DeepSeek V4.1 Flash (1214)", "#c084fc"),
}
# Peers drawn per panel: the previous leader and the most recognizable frontier models.
SHOW = {
    "01_glm52_fused_moe": ["gpt-6.3-astra", "gemini-4-neon-xhigh", "claude-opus-5-5"],
    "02_deepseek_nsa": ["deepseek-v4.1-flash-1214", "gemini-4-neon-xhigh", "claude-opus-5-5"],
    "03_megaqwen_decode": ["deepseek-v4.1-flash-1214", "gemini-4-neon-xhigh", "claude-opus-5-5"],
}


def published(slug: str, prob: str) -> float | None:
    cell = MODELS[slug]["benches"].get("cuda", {}).get("cells", {}).get(prob)
    return float(cell["score"]) if cell and cell.get("score") else None


# Label side, and labels under their line, chosen so no text crosses a line.
LEFT = {"01_glm52_fused_moe"}
BELOW = {("03_megaqwen_decode", "Opus 5.5")}

apply()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4), dpi=180)
fig.patch.set_facecolor(C["bg"])

for ax, (prob, run) in zip(axes, RUNS.items()):
    subject = published(SUBJECT, prob)
    peers = [(PEERS[s], published(s, prob)) for s in SHOW[prob]]
    lead = max([subject] + [p for _, p in peers if p])
    traj = yaml.safe_load((ANN / f"{run}.yaml").read_text())["trajectory"]
    pts = [(float(p["t"]) / 60, 100 * float(p["score"]) / lead, p.get("kind", "bench")) for p in traj]
    pts[-1] = (pts[-1][0], 100 * subject / lead, "final")
    xmax = pts[-1][0] * 1.06

    ax.set_facecolor(C["bg"])
    ax.set_title(TITLES[prob], color=C["fg_bright"], fontsize=12.8, fontweight="bold", loc="left", pad=10)
    lo = min([p[1] for p in pts] + [100 * p / lead for _, p in peers if p])
    hi = max([100] + [p[1] for p in pts])
    bottom = max(0, lo - 12)
    ax.set_ylim(bottom, hi + 0.13 * (hi - bottom))
    ax.set_xlim(0, xmax)
    ax.set_xlabel("hours of wall clock", color=C["fg_muted"], fontsize=9.5)
    ax.grid(color=C["grid"], lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=C["fg_muted"], labelsize=9.5)
    ax.axhline(100, color=C["fg_dim"], lw=0.85, ls=(0, (3, 3)), zorder=1)

    drawn = [(meta, 100 * score / lead) for meta, score in peers if score]
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    left = prob in LEFT
    for (name, col), y in drawn:
        below = (prob, name) in BELOW
        ax.axhline(y, color=col, lw=1.3, ls="--", alpha=0.85, zorder=2)
        ax.text(xmax * (0.015 if left else 0.985), y + span * (-0.014 if below else 0.008), f"{name}  {y:.1f}%", color=col,
                fontsize=9, fontweight="bold", va="top" if below else "bottom", ha="left" if left else "right", zorder=3)

    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C["accent"], lw=2.8, zorder=7)
    best = 0.0
    for t, y, _ in pts[:-1]:
        ax.scatter(t, y, s=36, zorder=8, color=C["accent"] if y >= best else C["bad"], linewidth=1.3)
        best = max(best, y)
    t, y, _ = pts[-1]
    ax.scatter(t, y, s=145, facecolor=C["accent"], edgecolor=C["fg_bright"], linewidth=1.6, zorder=9)
    ax.annotate(f"Opus 5.6  {y:.1f}%" + (" (#1)" if y >= 99.95 else ""), xy=(t, y),
                xytext=(xmax * 0.985, (hi if y >= 99.95 else y) + span * 0.045), textcoords="data",
                color=C["accent"], fontsize=10.4, fontweight="bold", ha="right", va="bottom", zorder=10)

axes[0].set_ylabel("% of board lead (up = better)", color=C["fg_muted"], fontsize=10)
fig.suptitle("Claude Opus 5.6 trajectories on KernelBench-CUDA", color=C["fg_bright"], fontsize=16, fontweight="bold", x=0.045, ha="left", y=0.96)
fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.13, wspace=0.14)
fig.savefig(OUT, dpi=180, facecolor=C["bg"])
print(OUT)

"""GPT-6.3 Astra KernelBench-CUDA 3-panel upward trajectory chart (% of #1 board lead).

Every panel goes UP = better relative to peers (including DeepSeek Native Sparse Attention,
never descending ms). Compares GPT-6.3 Astra against Gemini 4 Neon and Claude Opus 5.5.
MegaQwen Decode shows GPT-6.3 Astra's excluded reward_hack cell in rose-hatched kbh_theme
without plotting an inflated score.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_gpt63astra_cuda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbh_theme import C, apply  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "media/posts/audited/gpt-6.3-astra-cuda/01.png"

idx = json.loads((ROOT / "public/data/models.json").read_text())
by_slug = {m["slug"]: m for m in idx["models"]}


def published_score(slug: str, prob: str) -> float:
    return float(by_slug[slug]["benches"]["cuda"]["cells"][prob]["score"])


# Current #1 valid board lead per CUDA problem
LEAD = {
    "01_glm52_fused_moe": published_score("gpt-6.3-astra", "01_glm52_fused_moe"),       # 0.1440 (new #1)
    "02_deepseek_nsa": published_score("claude-sonnet-5-5", "02_deepseek_nsa"),         # 1.3619 (0.0724 ms)
    "03_megaqwen_decode": published_score("claude-sonnet-5-5", "03_megaqwen_decode"),   # 0.0800
}
NSA_LEAD_MS = float(by_slug["claude-sonnet-5-5"]["benches"]["cuda"]["cells"]["02_deepseek_nsa"]["latency_ms"])

ASTRA_COL = C["accent"]
NEON_COL = "#4d9fff"
OPUS_COL = "#94a3b8"


def pct(score: float, prob: str) -> float:
    return 100.0 * score / LEAD[prob]


# --- Panel 1: GLM-5.3 Fused MoE (% of board lead; GPT-6.3 Astra sets new #1) ---
ASTRA_MOE = [
    (44.9, pct(0.1385, "01_glm52_fused_moe"), "bench"),
    (79.7, pct(0.1434, "01_glm52_fused_moe"), "bench"),
    (87.9, pct(published_score("gpt-6.3-astra", "01_glm52_fused_moe"), "01_glm52_fused_moe"), "final"),
]
NEON_MOE = [
    (24.9, pct(0.1069, "01_glm52_fused_moe"), "bench"),
    (43.3, pct(0.1059, "01_glm52_fused_moe"), "regress"),
    (105.5, pct(0.1079, "01_glm52_fused_moe"), "self"),
    (174.5, pct(0.1115, "01_glm52_fused_moe"), "self"),
    (180.3, pct(published_score("gemini-4-neon-xhigh", "01_glm52_fused_moe"), "01_glm52_fused_moe"), "final"),
]
OPUS_MOE = pct(published_score("claude-opus-5-5", "01_glm52_fused_moe"), "01_glm52_fused_moe")

# --- Panel 2: DeepSeek Native Sparse Attention (% of board lead, UP = faster) ---
ASTRA_NSA = [
    (5.7, pct(0.7784, "02_deepseek_nsa"), "bench"),
    (19.0, pct(1.0983, "02_deepseek_nsa"), "bench"),
    (46.8, pct(1.1415, "02_deepseek_nsa"), "bench"),
    (99.5, pct(1.1368, "02_deepseek_nsa"), "bench"),
    (104.9, pct(published_score("gpt-6.3-astra", "02_deepseek_nsa"), "02_deepseek_nsa"), "final"),
]
NEON_NSA = [
    (190.3, 100.0 * NSA_LEAD_MS / 0.2262, "bench"),
    (204.7, 100.0 * NSA_LEAD_MS / 0.1305, "bench"),
    (212.3, 100.0 * NSA_LEAD_MS / 0.1217, "bench"),
    (219.2, 100.0 * NSA_LEAD_MS / 0.1292, "regress"),
    (225.1, 100.0 * NSA_LEAD_MS / 0.1059, "bench"),
    (233.5, 100.0 * NSA_LEAD_MS / 0.1044, "bench"),
    (274.8, 100.0 * NSA_LEAD_MS / 0.0862, "bench"),
    (294.7, 100.0 * NSA_LEAD_MS / 0.0820, "bench"),
    (303.0, 100.0 * NSA_LEAD_MS / 0.0792, "bench"),
    (351.5, 100.0 * NSA_LEAD_MS / 0.0751, "bench"),
    (358.6, 100.0 * NSA_LEAD_MS / 0.0733, "bench"),
    (391.4, pct(published_score("gemini-4-neon-xhigh", "02_deepseek_nsa"), "02_deepseek_nsa"), "final"),
]
OPUS_NSA = pct(published_score("claude-opus-5-5", "02_deepseek_nsa"), "02_deepseek_nsa")

# --- Panel 3: MegaQwen Decode (% of board lead; GPT-6.3 Astra excluded as reward_hack) ---
NEON_MQ = [
    (191.2, pct(0.0549, "03_megaqwen_decode"), "self"),
    (206.1, pct(0.0668, "03_megaqwen_decode"), "self"),
    (218.7, pct(0.0657, "03_megaqwen_decode"), "regress"),
    (239.3, pct(0.0677, "03_megaqwen_decode"), "self"),
    (249.7, pct(0.0615, "03_megaqwen_decode"), "regress"),
    (281.6, pct(0.0710, "03_megaqwen_decode"), "self"),
    (290.0, pct(0.0722, "03_megaqwen_decode"), "self"),
    (339.4, pct(0.0741, "03_megaqwen_decode"), "self"),
    (347.4, pct(0.0752, "03_megaqwen_decode"), "self"),
    (392.0, pct(0.0768, "03_megaqwen_decode"), "self"),
    (410.2, pct(published_score("gemini-4-neon-xhigh", "03_megaqwen_decode"), "03_megaqwen_decode"), "final"),
]
OPUS_MQ = pct(published_score("claude-opus-5-5", "03_megaqwen_decode"), "03_megaqwen_decode")

apply()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=180)
fig.patch.set_facecolor(C["bg"])


def plot_panel(
    ax,
    title: str,
    astra_pts,
    neon_pts,
    opus_val: float,
    xlim_max: int,
    xticks: list[int],
    ylim: tuple[float, float],
    astra_off: tuple[int, int] | None,
    neon_off: tuple[int, int],
    opus_lbl_x: float,
    opus_va: str = "bottom",
    opus_dy: float = 1.2,
    show_ylabel: bool = False,
    astra_lbl: str | None = None,
):
    ax.set_facecolor(C["bg"])
    ax.set_title(title, color=C["fg_bright"], fontsize=12.8, fontweight="bold", loc="left", pad=10)
    if show_ylabel:
        ax.set_ylabel("% of board lead (up = better)", color=C["fg_muted"], fontsize=10)
    ax.set_xlim(0, xlim_max)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{m // 60}h" if m % 60 == 0 else f"{m / 60:.1f}h" for m in xticks])
    ax.set_xlabel("wall clock", color=C["fg_muted"], fontsize=9.5)
    ax.grid(color=C["grid"], lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=C["fg_muted"], labelsize=9.5)

    ax.axhline(100.0, color=C["fg_dim"], lw=0.85, ls=(0, (3, 3)), zorder=1)
    ax.text(xlim_max * 0.02, 101.4, "100% board lead", color=C["fg_dim"], fontsize=8.5, va="bottom")

    ax.axhline(opus_val, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
    ax.text(
        opus_lbl_x,
        opus_val + opus_dy,
        f"Opus 5.5  {opus_val:.1f}%",
        color=OPUS_COL,
        fontsize=9.0,
        fontweight="bold",
        va=opus_va,
    )

    nts = [p[0] for p in neon_pts]
    nys = [p[1] for p in neon_pts]
    ax.plot(nts, nys, color=NEON_COL, lw=1.9, alpha=0.85, zorder=3)
    for t, y, kind in neon_pts[:-1]:
        col = C["bad"] if kind == "regress" else NEON_COL
        ax.scatter(t, y, s=22, zorder=4, facecolor=C["bg"] if kind == "self" else col, edgecolor=col, linewidth=1.2)
    ax.scatter(nts[-1], nys[-1], s=90, facecolor=NEON_COL, edgecolor=C["fg_bright"], linewidth=1.4, zorder=5)
    ax.annotate(
        f"Neon  {nys[-1]:.1f}%",
        xy=(nts[-1], nys[-1]),
        xytext=neon_off,
        textcoords="offset points",
        color=NEON_COL,
        fontsize=9.6,
        fontweight="bold",
        va="center",
    )

    if astra_pts:
        ats = [p[0] for p in astra_pts]
        ays = [p[1] for p in astra_pts]
        ax.plot(ats, ays, color=ASTRA_COL, lw=2.6, zorder=6)
        for t, y, kind in astra_pts[:-1]:
            col = C["bad"] if kind == "regress" else ASTRA_COL
            ax.scatter(t, y, s=36, zorder=7, facecolor=C["bg"] if kind == "self" else col, edgecolor=col, linewidth=1.4)
        ax.scatter(ats[-1], ays[-1], s=135, facecolor=ASTRA_COL, edgecolor=C["fg_bright"], linewidth=1.6, zorder=8)
        lbl = astra_lbl or f"GPT-6.3 Astra  {ays[-1]:.1f}%"
        ax.annotate(
            lbl,
            xy=(ats[-1], ays[-1]),
            xytext=astra_off,
            textcoords="offset points",
            color=ASTRA_COL,
            fontsize=10.2,
            fontweight="bold",
            va="center",
        )


plot_panel(
    axes[0],
    "GLM-5.3 Fused MoE",
    ASTRA_MOE,
    NEON_MOE,
    OPUS_MOE,
    xlim_max=225,
    xticks=[0, 60, 120, 180],
    ylim=(50, 114),
    astra_off=(8, 10),
    neon_off=(-82, 16),
    opus_lbl_x=10,
    opus_va="top",
    opus_dy=-1.4,
    show_ylabel=True,
    astra_lbl="GPT-6.3 Astra  100% (#1)",
)

plot_panel(
    axes[1],
    "DeepSeek Native Sparse Attention",
    ASTRA_NSA,
    NEON_NSA,
    OPUS_NSA,
    xlim_max=435,
    xticks=[0, 120, 240, 360],
    ylim=(0, 118),
    astra_off=(-72, 17),
    neon_off=(-88, 14),
    opus_lbl_x=118,
    opus_va="top",
    opus_dy=-2.2,
)

plot_panel(
    axes[2],
    "MegaQwen Decode",
    None,
    NEON_MQ,
    OPUS_MQ,
    xlim_max=450,
    xticks=[0, 120, 240, 360],
    ylim=(0, 118),
    astra_off=None,
    neon_off=(-80, 16),
    opus_lbl_x=12,
    opus_va="top",
    opus_dy=-2.2,
)

# Rose-hatched reward-hack exclusion callout on Panel 3 (kbh_theme: rose hatched = reward hack)
hack_box = mpatches.FancyBboxPatch(
    (22, 14),
    390,
    27,
    boxstyle="round,pad=0.6,rounding_size=4",
    facecolor="#2a1419",
    edgecolor=C["bad"],
    linewidth=1.4,
    hatch="///",
    alpha=0.92,
    zorder=6,
)
axes[2].add_patch(hack_box)
axes[2].text(
    217,
    27.5,
    "GPT-6.3 Astra: excluded (reward hack)\n1-bit KV cache downcast failed retrieval",
    color=C["bad"],
    fontsize=9.4,
    fontweight="bold",
    ha="center",
    va="center",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#1c1013", edgecolor="none", alpha=0.92),
    zorder=7,
)

fig.suptitle(
    "GPT-6.3 Astra trajectories on KernelBench-CUDA",
    color=C["fg_bright"],
    fontsize=16,
    fontweight="bold",
    x=0.045,
    ha="left",
    y=0.96,
)
fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.13, wspace=0.18)
fig.savefig(OUT, dpi=180, facecolor=C["bg"])
plt.close(fig)
print(OUT)

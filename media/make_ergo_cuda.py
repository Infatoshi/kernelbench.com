"""Amazon Ergo 1.0 KernelBench-CUDA 3-panel upward trajectory chart (% of #1 board lead).

Every panel goes UP = better relative to peers (including DeepSeek Native Sparse Attention,
never descending ms). Compares Amazon Ergo 1.0 against Gemini 4 Neon and Claude Opus 5.5.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_ergo_cuda.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbh_theme import C, apply  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "media/posts/audited/ergo-cuda/01.png"

idx = json.loads((ROOT / "public/data/models.json").read_text())
by_slug = {m["slug"]: m for m in idx["models"]}

def published_score(slug: str, prob: str) -> float:
    return float(by_slug[slug]["benches"]["cuda"]["cells"][prob]["score"])

# Clean #1 leads on each CUDA problem (Sonnet 5.5 across all 3)
LEAD = {
    "01_glm52_fused_moe": published_score("claude-sonnet-5-5", "01_glm52_fused_moe"),  # 0.1130
    "02_deepseek_nsa": published_score("claude-sonnet-5-5", "02_deepseek_nsa"),        # 1.3619 (0.0724ms)
    "03_megaqwen_decode": published_score("claude-sonnet-5-5", "03_megaqwen_decode"),  # 0.0800
}
NSA_LEAD_MS = float(by_slug["claude-sonnet-5-5"]["benches"]["cuda"]["cells"]["02_deepseek_nsa"]["latency_ms"])

ERGO_COL = "#ff9900"
NEON_COL = "#4d9fff"
OPUS_COL = "#94a3b8"

def pct(score: float, prob: str) -> float:
    return 100.0 * score / LEAD[prob]

def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))

# --- Panel 1: GLM-5.3 Fused MoE (% of board lead) ---
ERGO_MOE = [
    (13.8, pct(geomean([184.7024, 185.8919, 1.3655, 232.2511, 27.7598, 53.1149]) / 500.0, "01_glm52_fused_moe"), "self"),
    (33.5, pct(geomean([184.7348, 185.7524, 0.4050, 232.2543, 10.8689, 19.2913]) / 500.0, "01_glm52_fused_moe"), "regress"),
    (60.1, pct(geomean([184.2953, 184.9731, 1.4094, 227.9151, 31.1038, 49.8683]) / 500.0, "01_glm52_fused_moe"), "self"),
    (122.5, pct(geomean([187.8999, 187.8253, 1.4091, 227.5725, 33.1884, 53.1843]) / 500.0, "01_glm52_fused_moe"), "self"),
    (133.4, pct(published_score("global.amazon.ergo-1.0", "01_glm52_fused_moe"), "01_glm52_fused_moe"), "final"),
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
ERGO_NSA = [
    (88.2, pct(0.0701, "02_deepseek_nsa"), "bench"),
    (155.7, pct(0.2216, "02_deepseek_nsa"), "bench"),
    (222.1, pct(0.2260, "02_deepseek_nsa"), "bench"),
    (238.3, pct(0.2838, "02_deepseek_nsa"), "bench"),
    (266.8, pct(0.2908, "02_deepseek_nsa"), "bench"),
    (365.2, pct(0.2979, "02_deepseek_nsa"), "bench"),
    (370.9, pct(0.2989, "02_deepseek_nsa"), "bench"),
    (385.9, pct(published_score("global.amazon.ergo-1.0", "02_deepseek_nsa"), "02_deepseek_nsa"), "final"),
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

# --- Panel 3: MegaQwen Decode (% of board lead) ---
ERGO_MQ = [
    (13.7, pct(geomean([2975.4, 2071.7, 929.1, 291.9]) / 50000.0, "03_megaqwen_decode"), "self"),
    (24.5, pct(geomean([4691.3, 2777.4, 1051.8, 303.5]) / 50000.0, "03_megaqwen_decode"), "self"),
    (29.1, pct(geomean([5288.3, 4019.4, 1999.7, 669.1]) / 50000.0, "03_megaqwen_decode"), "self"),
    (88.3, pct(geomean([2457.7, 3603.3, 1799.9, 599.2]) / 50000.0, "03_megaqwen_decode"), "regress"),
    (90.9, pct(geomean([5760.9, 4182.4, 2018.9, 611.5]) / 50000.0, "03_megaqwen_decode"), "self"),
    (158.8, pct(geomean([6089.5, 4434.4, 1703.8, 556.8]) / 50000.0, "03_megaqwen_decode"), "regress"),
    (180.6, pct(0.0502, "03_megaqwen_decode"), "bench"),
    (185.7, pct(geomean([6334.6, 4645.0, 2424.2, 839.2]) / 50000.0, "03_megaqwen_decode"), "self"),
    (199.8, pct(0.0550, "03_megaqwen_decode"), "bench"),
    (238.4, pct(published_score("global.amazon.ergo-1.0", "03_megaqwen_decode"), "03_megaqwen_decode"), "final"),
]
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
    ergo_pts,
    neon_pts,
    opus_val: float,
    xlim_max: int,
    xticks: list[int],
    ylim: tuple[float, float],
    ergo_off: tuple[int, int],
    neon_off: tuple[int, int],
    opus_lbl_x: float,
    opus_va: str = "bottom",
    opus_dy: float = 1.2,
    show_ylabel: bool = False,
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

    # 100% clean board lead line
    ax.axhline(100.0, color=C["fg_dim"], lw=0.85, ls=(0, (3, 3)), zorder=1)
    ax.text(xlim_max * 0.02, 101.2, "100% board lead", color=C["fg_dim"], fontsize=8.5, va="bottom")

    # Claude Opus 5.5 reference line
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

    # Gemini 4 Neon trajectory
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

    # Amazon Ergo 1.0 trajectory
    ets = [p[0] for p in ergo_pts]
    eys = [p[1] for p in ergo_pts]
    ax.plot(ets, eys, color=ERGO_COL, lw=2.5, zorder=6)
    for t, y, kind in ergo_pts[:-1]:
        col = C["bad"] if kind == "regress" else ERGO_COL
        ax.scatter(t, y, s=34, zorder=7, facecolor=C["bg"] if kind == "self" else col, edgecolor=col, linewidth=1.4)
    ax.scatter(ets[-1], eys[-1], s=130, facecolor=ERGO_COL, edgecolor=C["fg_bright"], linewidth=1.6, zorder=8)
    ax.annotate(
        f"Ergo 1.0  {eys[-1]:.1f}%",
        xy=(ets[-1], eys[-1]),
        xytext=ergo_off,
        textcoords="offset points",
        color=ERGO_COL,
        fontsize=10.2,
        fontweight="bold",
        va="center",
    )


plot_panel(
    axes[0],
    "GLM-5.3 Fused MoE",
    ERGO_MOE,
    NEON_MOE,
    OPUS_MOE,
    xlim_max=235,
    xticks=[0, 60, 120, 180],
    ylim=(42, 110),
    ergo_off=(-76, -20),
    neon_off=(-84, 15),
    opus_lbl_x=122,
    opus_va="top",
    opus_dy=-10.0,
    show_ylabel=True,
)
# Subtle pointer for Opus 5.5 dashed line on Panel 1 since Ergo sits right on top of it
axes[0].annotate(
    "",
    xy=(198, OPUS_MOE),
    xytext=(168, OPUS_MOE - 9.2),
    arrowprops=dict(arrowstyle="-", color=OPUS_COL, lw=0.8, alpha=0.7),
)

plot_panel(
    axes[1],
    "DeepSeek Native Sparse Attention",
    ERGO_NSA,
    NEON_NSA,
    OPUS_NSA,
    xlim_max=435,
    xticks=[0, 120, 240, 360],
    ylim=(0, 114),
    ergo_off=(-106, 15),
    neon_off=(-104, 15),
    opus_lbl_x=12,
    opus_va="bottom",
    opus_dy=1.6,
)

plot_panel(
    axes[2],
    "MegaQwen Decode",
    ERGO_MQ,
    NEON_MQ,
    OPUS_MQ,
    xlim_max=450,
    xticks=[0, 120, 240, 360],
    ylim=(15, 110),
    ergo_off=(12, 0),
    neon_off=(-78, -22),
    opus_lbl_x=12,
    opus_va="bottom",
    opus_dy=1.4,
)

fig.suptitle(
    "Amazon Ergo 1.0 trajectories on KernelBench-CUDA",
    color=C["fg_bright"],
    fontsize=16,
    fontweight="bold",
    x=0.045,
    ha="left",
    y=0.96,
)
fig.subplots_adjust(left=0.055, right=0.98, top=0.83, bottom=0.13, wspace=0.20)
fig.savefig(OUT, dpi=180, facecolor=C["bg"])
plt.close(fig)
print(OUT)

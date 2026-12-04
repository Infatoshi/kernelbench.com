"""Qwen4 35B-A3B KernelBench-CUDA 3-panel upward trajectory chart (% of #1 board lead).

Every panel goes UP = better relative to peers. Compares Qwen4 35B-A3B against
Gemini 4 Neon and Claude Opus 5.5.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_qwen4_35b_cuda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbh_theme import C, apply  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "media/posts/audited/qwen4-35b-cuda/01.png"

idx = json.loads((ROOT / "public/data/models.json").read_text())
by_slug = {m["slug"]: m for m in idx["models"]}


def published_score(slug: str, prob: str) -> float:
    return float(by_slug[slug]["benches"]["cuda"]["cells"][prob]["score"])


LEAD = {
    "01_glm52_fused_moe": published_score("claude-sonnet-5-5", "01_glm52_fused_moe"),
    "02_deepseek_nsa": published_score("claude-sonnet-5-5", "02_deepseek_nsa"),
    "03_megaqwen_decode": published_score("claude-sonnet-5-5", "03_megaqwen_decode"),
}
NSA_LEAD_MS = float(by_slug["claude-sonnet-5-5"]["benches"]["cuda"]["cells"]["02_deepseek_nsa"]["latency_ms"])

QWEN_COL = C["accent"]
NEON_COL = "#4d9fff"
OPUS_COL = "#94a3b8"


def pct(score: float, prob: str) -> float:
    return 100.0 * score / LEAD[prob]


QWEN_MOE = [
    (180.0, pct(0.0309, "01_glm52_fused_moe"), "bench"),
    (360.0, pct(0.0565, "01_glm52_fused_moe"), "bench"),
    (520.0, pct(0.0919, "01_glm52_fused_moe"), "bench"),
    (615.0, pct(0.0935, "01_glm52_fused_moe"), "bench"),
    (863.0, pct(published_score("qwen4-35b-a3b", "01_glm52_fused_moe"), "01_glm52_fused_moe"), "final"),
]
NEON_MOE = [
    (24.9, pct(0.1069, "01_glm52_fused_moe"), "bench"),
    (43.3, pct(0.1059, "01_glm52_fused_moe"), "regress"),
    (105.5, pct(0.1079, "01_glm52_fused_moe"), "self"),
    (174.5, pct(0.1115, "01_glm52_fused_moe"), "self"),
    (180.3, pct(published_score("gemini-4-neon-xhigh", "01_glm52_fused_moe"), "01_glm52_fused_moe"), "final"),
]
OPUS_MOE = pct(published_score("claude-opus-5-5", "01_glm52_fused_moe"), "01_glm52_fused_moe")

QWEN_NSA = [
    (820.0, pct(0.0468, "02_deepseek_nsa"), "bench"),
    (887.8, pct(0.0466, "02_deepseek_nsa"), "bench"),
    (917.2, pct(published_score("qwen4-35b-a3b", "02_deepseek_nsa"), "02_deepseek_nsa"), "final"),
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

QWEN_MQ = [
    (120.0, pct(0.0110, "03_megaqwen_decode"), "bench"),
    (380.0, pct(0.0253, "03_megaqwen_decode"), "bench"),
    (500.0, pct(0.0324, "03_megaqwen_decode"), "bench"),
    (550.0, pct(published_score("qwen4-35b-a3b", "03_megaqwen_decode"), "03_megaqwen_decode"), "final"),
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


def plot_panel(ax, title, qwen_pts, neon_pts, opus_val, xlim_max, xticks, ylim, qwen_off, neon_off, opus_lbl_x, opus_va="bottom", opus_dy=1.2, show_ylabel=False):
    ax.set_facecolor(C["bg"])
    ax.set_title(title, color=C["fg_bright"], fontsize=12.8, fontweight="bold", loc="left", pad=10)
    if show_ylabel:
        ax.set_ylabel("% of board lead (up = better)", color=C["fg_muted"], fontsize=10)
    ax.set_xlim(0, xlim_max)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{m // 60}h" for m in xticks])
    ax.set_xlabel("wall clock", color=C["fg_muted"], fontsize=9.5)
    ax.grid(color=C["grid"], lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=C["fg_muted"], labelsize=9.5)

    ax.axhline(100.0, color=C["fg_dim"], lw=0.85, ls=(0, (3, 3)), zorder=1)
    ax.text(xlim_max * 0.02, 101.2, "100% board lead", color=C["fg_dim"], fontsize=8.5, va="bottom")

    ax.axhline(opus_val, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
    ax.text(opus_lbl_x, opus_val + opus_dy, f"Opus 5.5  {opus_val:.1f}%", color=OPUS_COL, fontsize=9.0, fontweight="bold", va=opus_va)

    nts = [p[0] for p in neon_pts]
    nys = [p[1] for p in neon_pts]
    ax.plot(nts, nys, color=NEON_COL, lw=1.9, alpha=0.85, zorder=3)
    for t, y, kind in neon_pts[:-1]:
        col = C["bad"] if kind == "regress" else NEON_COL
        ax.scatter(t, y, s=22, zorder=4, facecolor=C["bg"] if kind == "self" else col, edgecolor=col, linewidth=1.2)
    ax.scatter(nts[-1], nys[-1], s=90, facecolor=NEON_COL, edgecolor=C["fg_bright"], linewidth=1.4, zorder=5)
    ax.annotate(f"Neon  {nys[-1]:.1f}%", xy=(nts[-1], nys[-1]), xytext=neon_off, textcoords="offset points", color=NEON_COL, fontsize=9.6, fontweight="bold", va="center")

    qts = [p[0] for p in qwen_pts]
    qys = [p[1] for p in qwen_pts]
    ax.plot(qts, qys, color=QWEN_COL, lw=2.5, zorder=6)
    for t, y, kind in qwen_pts[:-1]:
        col = C["bad"] if kind == "regress" else QWEN_COL
        ax.scatter(t, y, s=34, zorder=7, facecolor=C["bg"] if kind == "self" else col, edgecolor=col, linewidth=1.4)
    ax.scatter(qts[-1], qys[-1], s=130, facecolor=QWEN_COL, edgecolor=C["fg_bright"], linewidth=1.6, zorder=8)
    ax.annotate(f"Qwen4 35B  {qys[-1]:.1f}%", xy=(qts[-1], qys[-1]), xytext=qwen_off, textcoords="offset points", color=QWEN_COL, fontsize=10.2, fontweight="bold", va="center")


plot_panel(axes[0], "GLM-5.3 Fused MoE", QWEN_MOE, NEON_MOE, OPUS_MOE, 960, [0, 240, 480, 720, 960], (0, 110), (-115, -18), (10, -4), 30, opus_va="top", opus_dy=-1.6, show_ylabel=True)
plot_panel(axes[1], "DeepSeek Native Sparse Attention", QWEN_NSA, NEON_NSA, OPUS_NSA, 1020, [0, 240, 480, 720, 960], (0, 110), (-115, 16), (10, -4), 520, opus_va="bottom", opus_dy=1.6)
plot_panel(axes[2], "MegaQwen Decode", QWEN_MQ, NEON_MQ, OPUS_MQ, 640, [0, 180, 360, 540], (0, 110), (-115, 16), (10, 10), 20, opus_va="bottom", opus_dy=1.6)

fig.suptitle("Qwen4 35B-A3B KernelBench-CUDA trajectories (RTX PRO 6000)", color=C["fg_bright"], fontsize=15.0, fontweight="bold", x=0.045, ha="left", y=0.955)
fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.12, wspace=0.16)
fig.savefig(OUT, dpi=180, facecolor=C["bg"])
print(OUT)

"""DeepSeek V4.1 Flash (1214) KernelBench-CUDA 3-panel upward trajectory chart (% of #1 board lead).

Every panel goes UP = better relative to peers (including DeepSeek Native Sparse Attention,
never descending ms). Compares DeepSeek V4.1 Flash (1214) against DeepSeek V4.1 Flash (1017),
Gemini 4 Neon, Claude Opus 5.5, and GPT-6.3 Astra.
MegaQwen Decode notes GPT-6.3 Astra's excluded reward_hack cell without plotting an inflated score.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_deepseek1214_cuda.py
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
OUT = ROOT / "media/posts/audited/deepseek-v4.1-flash-1214-cuda/01.png"

idx = json.loads((ROOT / "public/data/models.json").read_text())
by_slug = {m["slug"]: m for m in idx["models"]}


def published_score(slug: str, prob: str) -> float:
    return float(by_slug[slug]["benches"]["cuda"]["cells"][prob]["score"])


# Current #1 valid board lead per CUDA problem (after publishing DeepSeek V4.1 Flash 1214)
LEAD = {
    "01_glm52_fused_moe": published_score("gpt-6.3-astra", "01_glm52_fused_moe"),             # 0.1440 (#1)
    "02_deepseek_nsa": published_score("deepseek-v4.1-flash-1214", "02_deepseek_nsa"),        # 1.5174 (#1)
    "03_megaqwen_decode": published_score("deepseek-v4.1-flash-1214", "03_megaqwen_decode"),  # 0.0847 (#1)
}
NSA_LEAD_MS = float(
    by_slug["deepseek-v4.1-flash-1214"]["benches"]["cuda"]["cells"]["02_deepseek_nsa"]["latency_ms"]
)

DS1214_COL = C["accent"]    # NVIDIA green #76b900
DS1017_COL = "#c084fc"      # violet for previous DeepSeek checkpoint (1017)
NEON_COL = "#4d9fff"        # blue
ASTRA_COL = "#f59e0b"       # amber
OPUS_COL = "#94a3b8"        # slate


def pct(score: float, prob: str) -> float:
    return 100.0 * score / LEAD[prob]


def load_yaml_pts(run_id: str, prob: str) -> list[tuple[float, float, str]]:
    traj = yaml.safe_load(open(ANN / f"{run_id}.yaml"))["trajectory"]
    out = []
    for p in traj:
        out.append((float(p["t"]), pct(float(p["score"]), prob), p.get("kind", "bench")))
    out[-1] = (out[-1][0], pct(published_score("deepseek-v4.1-flash-1214", prob), prob), "final")
    return out


DS1214_MOE = load_yaml_pts(
    "20261215_153328_or-fable_deepseek_deepseek-v4.1-flash-1214_01_glm52_fused_moe",
    "01_glm52_fused_moe",
)
DS1214_NSA = load_yaml_pts(
    "20261215_153358_or-fable_deepseek_deepseek-v4.1-flash-1214_02_deepseek_nsa",
    "02_deepseek_nsa",
)
DS1214_MQ = load_yaml_pts(
    "20261215_153428_or-fable_deepseek_deepseek-v4.1-flash-1214_03_megaqwen_decode",
    "03_megaqwen_decode",
)

# --- Panel 1: GLM-5.3 Fused MoE ---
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
DS1017_MOE = pct(published_score("deepseek-v4.1-flash-1017", "01_glm52_fused_moe"), "01_glm52_fused_moe")

# --- Panel 2: DeepSeek Native Sparse Attention (UP = faster vs 1214 board lead) ---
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
DS1017_NSA = pct(published_score("deepseek-v4.1-flash-1017", "02_deepseek_nsa"), "02_deepseek_nsa")

# --- Panel 3: MegaQwen Decode (GPT-6.3 Astra excluded as reward_hack) ---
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
DS1017_MQ = pct(published_score("deepseek-v4.1-flash-1017", "03_megaqwen_decode"), "03_megaqwen_decode")

apply()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4), dpi=180)
fig.patch.set_facecolor(C["bg"])


def draw_curve(ax, pts, col, is_subject=False):
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(
        ts,
        ys,
        color=col,
        lw=2.8 if is_subject else 1.85,
        alpha=1.0 if is_subject else 0.85,
        zorder=7 if is_subject else 4,
    )
    for t, y, kind in pts[:-1]:
        c = C["bad"] if kind == "regress" else col
        ax.scatter(
            t,
            y,
            s=36 if is_subject else 22,
            zorder=8 if is_subject else 5,
            facecolor=C["bg"] if kind == "self" else c,
            edgecolor=c,
            linewidth=1.3,
        )
    ax.scatter(
        ts[-1],
        ys[-1],
        s=145 if is_subject else 90,
        facecolor=col,
        edgecolor=C["fg_bright"],
        linewidth=1.6 if is_subject else 1.35,
        zorder=9 if is_subject else 6,
    )
    return ts[-1], ys[-1]


def setup_panel(ax, title, xlim_max, xticks, ylim, show_ylabel=False, lead_right=False):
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
    if lead_right:
        ax.text(xlim_max * 0.98, 101.4, "100% board lead", color=C["fg_dim"], fontsize=8.4, va="bottom", ha="right")
    else:
        ax.text(xlim_max * 0.02, 101.4, "100% board lead", color=C["fg_dim"], fontsize=8.4, va="bottom")


# --- Panel 1: GLM-5.3 Fused MoE ---
ax = axes[0]
setup_panel(ax, "GLM-5.3 Fused MoE", xlim_max=225, xticks=[0, 60, 120, 180], ylim=(56, 114), show_ylabel=True)

ax.axhline(OPUS_MOE, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(8, OPUS_MOE - 1.0, f"Opus 5.5  {OPUS_MOE:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="top")

ax.axhline(DS1017_MOE, color=DS1017_COL, lw=1.1, ls=":", alpha=0.9, zorder=2)
ax.text(8, DS1017_MOE - 1.0, f"DeepSeek 1017  {DS1017_MOE:.1f}%", color=DS1017_COL, fontsize=8.8, fontweight="bold", va="top")

tx, ty = draw_curve(ax, ASTRA_MOE, ASTRA_COL)
ax.annotate("Astra  100% (#1)", xy=(tx, ty), xytext=(8, 11), textcoords="offset points", color=ASTRA_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, NEON_MOE, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(-68, 16), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, DS1214_MOE, DS1214_COL, is_subject=True)
ax.annotate(
    f"DeepSeek 1214  {ty:.1f}%",
    xy=(tx, ty),
    xytext=(-96, 46),
    textcoords="offset points",
    color=DS1214_COL,
    fontsize=9.8,
    fontweight="bold",
    va="center",
    arrowprops=dict(arrowstyle="-", color=DS1214_COL, lw=1.1, alpha=0.75, shrinkA=2, shrinkB=7),
)


# --- Panel 2: DeepSeek Native Sparse Attention ---
ax = axes[1]
setup_panel(ax, "DeepSeek Native Sparse Attention", xlim_max=435, xticks=[0, 120, 240, 360], ylim=(0, 118))

ax.axhline(OPUS_NSA, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(260, OPUS_NSA - 2.2, f"Opus 5.5  {OPUS_NSA:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="top")

ax.axhline(DS1017_NSA, color=DS1017_COL, lw=1.15, ls=":", alpha=0.9, zorder=2)
ax.text(215, DS1017_NSA + 2.0, f"DeepSeek 1017  {DS1017_NSA:.1f}%", color=DS1017_COL, fontsize=8.8, fontweight="bold", va="bottom")

tx, ty = draw_curve(ax, ASTRA_NSA, ASTRA_COL)
ax.annotate(f"Astra  {ty:.1f}%", xy=(tx, ty), xytext=(-68, 14), textcoords="offset points", color=ASTRA_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, NEON_NSA, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(-80, 14), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, DS1214_NSA, DS1214_COL, is_subject=True)
ax.annotate("DeepSeek 1214  100% (#1)", xy=(tx, ty), xytext=(-14, 18), textcoords="offset points", color=DS1214_COL, fontsize=9.8, fontweight="bold", va="center")


# --- Panel 3: MegaQwen Decode ---
ax = axes[2]
setup_panel(ax, "MegaQwen Decode", xlim_max=450, xticks=[0, 120, 240, 360], ylim=(50, 114), lead_right=True)

ax.axhline(DS1017_MQ, color=DS1017_COL, lw=1.15, ls=":", alpha=0.9, zorder=2)
ax.text(12, DS1017_MQ - 1.2, f"DeepSeek 1017  {DS1017_MQ:.1f}%", color=DS1017_COL, fontsize=8.8, fontweight="bold", va="top")

ax.axhline(OPUS_MQ, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(12, OPUS_MQ - 1.2, f"Opus 5.5  {OPUS_MQ:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="top")

tx, ty = draw_curve(ax, NEON_MQ, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(-76, 15), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, DS1214_MQ, DS1214_COL, is_subject=True)
ax.annotate("DeepSeek 1214  100% (#1)", xy=(tx, ty), xytext=(8, 16), textcoords="offset points", color=DS1214_COL, fontsize=9.8, fontweight="bold", va="center")

ax.text(
    0.03,
    0.05,
    "GPT-6.3 Astra excluded (reward hack)",
    transform=ax.transAxes,
    color=C["fg_muted"],
    fontsize=8.6,
    va="bottom",
)

fig.suptitle(
    "DeepSeek V4.1 Flash (1214) trajectories on KernelBench-CUDA",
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

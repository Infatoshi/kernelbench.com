"""Claude Sonnet 5.6 KernelBench-CUDA 3-panel upward trajectory chart (% of #1 board lead).

Every panel goes UP = better relative to peers (including DeepSeek Native Sparse Attention,
never descending ms). Compares Claude Sonnet 5.6 against Claude Sonnet 5.5, Claude Opus 5.5,
Gemini 4 Neon, and GPT-6.3 Astra / DeepSeek V4.1 Flash (1214).

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_sonnet56_cuda.py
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
OUT = ROOT / "media/posts/audited/claude-sonnet-5-6-cuda/01.png"

idx = json.loads((ROOT / "public/data/models.json").read_text())
by_slug = {m["slug"]: m for m in idx["models"]}


def published_score(slug: str, prob: str) -> float:
    return float(by_slug[slug]["benches"]["cuda"]["cells"][prob]["score"])


LEAD = {
    "01_glm52_fused_moe": published_score("gpt-6.3-astra", "01_glm52_fused_moe"),             # 0.1440 (#1)
    "02_deepseek_nsa": published_score("deepseek-v4.1-flash-1214", "02_deepseek_nsa"),        # 1.5174 (#1)
    "03_megaqwen_decode": published_score("deepseek-v4.1-flash-1214", "03_megaqwen_decode"),  # 0.0847 (#1)
}
NSA_LEAD_MS = float(
    by_slug["deepseek-v4.1-flash-1214"]["benches"]["cuda"]["cells"]["02_deepseek_nsa"]["latency_ms"]
)

S56_COL = C["accent"]       # NVIDIA green #76b900
S55_COL = "#c084fc"         # violet for Sonnet 5.5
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
    out[-1] = (out[-1][0], pct(published_score("claude-sonnet-5-6", prob), prob), "final")
    return out


S56_MOE = load_yaml_pts(
    "20261221_140810_claude_claude-sonnet-5-6_01_glm52_fused_moe",
    "01_glm52_fused_moe",
)
S56_NSA = load_yaml_pts(
    "20261221_140840_claude_claude-sonnet-5-6_02_deepseek_nsa",
    "02_deepseek_nsa",
)
S56_MQ = load_yaml_pts(
    "20261221_140910_claude_claude-sonnet-5-6_03_megaqwen_decode",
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
S55_MOE = pct(published_score("claude-sonnet-5-5", "01_glm52_fused_moe"), "01_glm52_fused_moe")

# --- Panel 2: DeepSeek Native Sparse Attention ---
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
S55_NSA = pct(published_score("claude-sonnet-5-5", "02_deepseek_nsa"), "02_deepseek_nsa")

# --- Panel 3: MegaQwen Decode ---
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
S55_MQ = pct(published_score("claude-sonnet-5-5", "03_megaqwen_decode"), "03_megaqwen_decode")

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
    ax.set_xticklabels([f"{m // 60}h" for m in xticks])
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
setup_panel(ax, "GLM-5.3 Fused MoE", xlim_max=560, xticks=[0, 120, 240, 360, 480], ylim=(58, 114), show_ylabel=True, lead_right=True)

ax.axhline(OPUS_MOE, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(548, OPUS_MOE - 1.2, f"Opus 5.5  {OPUS_MOE:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="top", ha="right")

ax.axhline(S55_MOE, color=S55_COL, lw=1.1, ls=":", alpha=0.9, zorder=2)
ax.text(548, S55_MOE + 1.2, f"Sonnet 5.5  {S55_MOE:.1f}%", color=S55_COL, fontsize=8.8, fontweight="bold", va="bottom", ha="right")

tx, ty = draw_curve(ax, ASTRA_MOE, ASTRA_COL)
ax.annotate("Astra  100% (#1)", xy=(tx, ty), xytext=(10, 6), textcoords="offset points", color=ASTRA_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, NEON_MOE, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(-22, 18), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, S56_MOE, S56_COL, is_subject=True)
ax.annotate(
    f"Sonnet 5.6  {ty:.1f}%",
    xy=(tx, ty),
    xytext=(-112, -26),
    textcoords="offset points",
    color=S56_COL,
    fontsize=9.8,
    fontweight="bold",
    va="center",
    bbox=dict(boxstyle="round,pad=0.16", facecolor=C["bg"], edgecolor="none", alpha=0.85),
)


# --- Panel 2: DeepSeek Native Sparse Attention ---
ax = axes[1]
setup_panel(ax, "DeepSeek Native Sparse Attention", xlim_max=550, xticks=[0, 120, 240, 360, 480], ylim=(0, 118))

ax.axhline(S55_NSA, color=S55_COL, lw=1.15, ls=":", alpha=0.9, zorder=2)
ax.text(540, S55_NSA + 2.0, f"Sonnet 5.5  {S55_NSA:.1f}%", color=S55_COL, fontsize=8.8, fontweight="bold", va="bottom", ha="right")

ax.axhline(OPUS_NSA, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(540, OPUS_NSA - 2.0, f"Opus 5.5  {OPUS_NSA:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="top", ha="right")

tx, ty = draw_curve(ax, ASTRA_NSA, ASTRA_COL)
ax.annotate(f"Astra  {ty:.1f}%", xy=(tx, ty), xytext=(8, 8), textcoords="offset points", color=ASTRA_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, NEON_NSA, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(-118, 16), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, S56_NSA, S56_COL, is_subject=True)
ax.annotate(
    f"Sonnet 5.6  {ty:.1f}%",
    xy=(tx, ty),
    xytext=(8, -52),
    textcoords="offset points",
    color=S56_COL,
    fontsize=9.8,
    fontweight="bold",
    va="center",
    ha="right",
    bbox=dict(boxstyle="round,pad=0.16", facecolor=C["bg"], edgecolor="none", alpha=0.85),
)


# --- Panel 3: MegaQwen Decode ---
ax = axes[2]
setup_panel(ax, "MegaQwen Decode", xlim_max=660, xticks=[0, 120, 240, 360, 480, 600], ylim=(52, 114), lead_right=True)

ax.axhline(S55_MQ, color=S55_COL, lw=1.15, ls=":", alpha=0.9, zorder=2)
ax.text(12, S55_MQ + 1.2, f"Sonnet 5.5  {S55_MQ:.1f}%", color=S55_COL, fontsize=8.8, fontweight="bold", va="bottom")

ax.axhline(OPUS_MQ, color=OPUS_COL, lw=1.1, ls="--", alpha=0.8, zorder=2)
ax.text(12, OPUS_MQ + 1.2, f"Opus 5.5  {OPUS_MQ:.1f}%", color=OPUS_COL, fontsize=8.8, fontweight="bold", va="bottom")

tx, ty = draw_curve(ax, NEON_MQ, NEON_COL)
ax.annotate(f"Neon  {ty:.1f}%", xy=(tx, ty), xytext=(12, 8), textcoords="offset points", color=NEON_COL, fontsize=9.4, fontweight="bold", va="center")

tx, ty = draw_curve(ax, S56_MQ, S56_COL, is_subject=True)
ax.annotate(
    f"Sonnet 5.6  {ty:.1f}%",
    xy=(tx, ty),
    xytext=(24, -88),
    textcoords="offset points",
    color=S56_COL,
    fontsize=9.8,
    fontweight="bold",
    va="center",
    ha="right",
    bbox=dict(boxstyle="round,pad=0.16", facecolor=C["bg"], edgecolor="none", alpha=0.85),
)

ax.text(
    0.03,
    0.04,
    "DeepSeek V4.1 Flash (1214) = 100% lead on NSA & MegaQwen",
    transform=ax.transAxes,
    color=C["fg_muted"],
    fontsize=8.2,
    va="bottom",
)

fig.suptitle(
    "Claude Sonnet 5.6 trajectories on KernelBench-CUDA",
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

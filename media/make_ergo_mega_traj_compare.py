"""Amazon Ergo 1.0 mega post, image 1: Amazon Ergo 1.0, Gemini 4 Neon, and Claude Opus 5.5
hill-climbs on Kimi-Linear Decode (upward = faster vs optimized PyTorch).

All curves end on their published scores read from public/data/mega/results.csv.
Ergo's in-session benchmark.py points come from codex_session.jsonl; Neon's from
make_neon_mega_traj_compare.py; Opus 5.5's from its annotation YAML.

  uv run --no-project --with matplotlib,numpy,pyyaml python media/make_ergo_mega_traj_compare.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kbh_theme import C, apply

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "benchmarks/mega/results/annotations"

OUT = ROOT / "media/posts/audited/ergo-mega/01.png"
ERGO_ID = "20261202_032911_ergo-codex_global.amazon.ergo-1.0_02_kimi_linear_decode"
NEON_ID = "20261118_150415_agy_gemini-4-neon-xhigh_02_kimi_linear_decode"
OPUS_ID = "20260922_121505_claude_claude-opus-5-5_02_kimi_linear_decode"

BOARD = {
    r["run_id"]: float(r["score"])
    for r in csv.DictReader(open(ROOT / "public/data/mega/results.csv"))
    if r["score"]
}
ERGO_FINAL = BOARD[ERGO_ID]  # 18.472
NEON_FINAL = BOARD[NEON_ID]  # 36.655
OPUS_FINAL = BOARD[OPUS_ID]  # 35.337

# Exact in-session benchmark.py wall-clock minutes & scores from codex_session.jsonl
ERGO_PTS = [
    {"t": 23.9, "score": 3.4298},
    {"t": 123.8, "score": 16.6258},
    {"t": 150.9, "score": 17.9118},
    {"t": 152.4, "score": 15.2207, "kind": "regress"},
    {"t": 153.3, "score": 18.2203},
    {"t": 156.4, "score": 18.5684},
    {"t": 160.1, "score": 18.7958},
    {"t": 164.6, "score": ERGO_FINAL, "kind": "final"},
]

NEON_PTS = [
    {"t": 13.1, "score": 14.1502},
    {"t": 179.1, "score": 21.1905},
    {"t": 224.5, "score": 30.1603},
    {"t": 233.7, "score": 29.7809, "kind": "regress"},
    {"t": 247.7, "score": 31.0328},
    {"t": 282.7, "score": 34.2154},
    {"t": 293.8, "score": 35.0882},
    {"t": 308.6, "score": 35.3104},
    {"t": 333.8, "score": 35.9231},
    {"t": 363.9, "score": 35.9983},
    {"t": 571.1, "score": NEON_FINAL, "kind": "final"},
]

apply()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(11.8, 5.8), dpi=180)
fig.patch.set_facecolor(C["bg"])
ax.set_facecolor(C["bg"])

RUNS = [
    ("Claude Opus 5.5", ANN / f"{OPUS_ID}.yaml", "#94a3b8", OPUS_FINAL, [],
     f"Claude Opus 5.5  {OPUS_FINAL:.1f}x", (-46, 18)),
    ("Gemini 4 Neon", None, "#4d9fff", NEON_FINAL, NEON_PTS,
     f"Gemini 4 Neon  {NEON_FINAL:.1f}x", (-150, 16)),
    ("Amazon Ergo 1.0", None, "#ff9900", ERGO_FINAL, ERGO_PTS,
     f"Amazon Ergo 1.0  {ERGO_FINAL:.1f}x", (12, -2)),
]

for name, f, col, final, extra, end_lbl, off in RUNS:
    if f is not None:
        pts = [p for p in yaml.safe_load(open(f))["trajectory"] if p.get("kind") != "baseline"] + extra
    else:
        pts = list(extra)
    pts.sort(key=lambda p: float(p["t"]))
    t = [0.0] + [float(p["t"]) for p in pts]
    s = [1.0] + [float(p["score"]) for p in pts]
    s[-1] = final
    is_subject = name == "Amazon Ergo 1.0"
    ax.plot(t, s, color=col, lw=2.6 if is_subject else 1.9, alpha=1.0 if is_subject else 0.85, zorder=5 if is_subject else 3)
    for p in pts[:-1]:
        reg = p.get("kind") == "regress"
        edge = C["bad"] if reg else col
        ax.scatter(
            float(p["t"]),
            float(p["score"]),
            s=36 if is_subject else 28,
            zorder=6 if is_subject else 4,
            facecolor=edge,
            edgecolor=edge,
            linewidth=1.3,
        )
    ax.scatter(t[-1], s[-1], s=145 if is_subject else 110, facecolor=col, edgecolor=C["fg_bright"], linewidth=1.6, zorder=7 if is_subject else 5)
    ax.annotate(
        end_lbl,
        xy=(t[-1], s[-1]),
        xytext=off,
        textcoords="offset points",
        color=col,
        fontsize=11.5 if is_subject else 10.5,
        va="center",
        fontweight="bold",
    )

ax.axhline(1, color=C["fg_dim"], lw=0.8, ls="--")
ax.text(360, 1.9, "PyTorch baseline (1x)", color=C["fg_dim"], fontsize=9)
ax.set_xlim(0, 605)
ax.set_ylim(0, 42)
ax.set_xticks(range(0, 601, 120))
ax.set_xticklabels([f"{h}h" for h in range(0, 11, 2)])
ax.set_xlabel("wall clock", color=C["fg_muted"], fontsize=10.5)
ax.set_ylabel("speedup over PyTorch (up = faster)", color=C["fg_muted"], fontsize=10.5)
ax.grid(color=C["grid"], lw=0.6)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(colors=C["fg_muted"], labelsize=10)
fig.suptitle(
    "Kimi-Linear Decode megakernel trajectories",
    color=C["fg_bright"],
    fontsize=15.5,
    fontweight="bold",
    x=0.06,
    ha="left",
    y=0.95,
)
fig.subplots_adjust(left=0.065, right=0.97, top=0.86, bottom=0.11)
fig.savefig(OUT, dpi=180, facecolor=C["bg"])
print(OUT)

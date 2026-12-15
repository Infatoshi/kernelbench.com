#!/usr/bin/env bash
# Sequential isolated re-benchmark (standing rule, 2026-07-19).
#
# When a wave ran with many agents concurrent, in-run harness timings are
# time-contaminated even with the path-wrapper GPU lock (per-bench lock dirs,
# absolute-path bypasses, overlapping compile/check). Published peak_fraction /
# ms must come from a re-grade where this process is the ONLY GPU owner.
#
# This replays the exact graded path run_hard.sh uses -- check.py then
# benchmark.py, from the run's own archive workspace, with the run's own
# isolated caches -- one run at a time, refusing to start while another CUDA
# process holds the GPU. When KBH_REGRADE_DECK is set, the canonical deck,
# src/, and locked project environment replace their archived counterparts as
# one indivisible grading surface.
#
# Usage:
#   scripts/regrade_sequential.sh outputs/runs/<run_id> [<run_id> ...]
#   scripts/regrade_sequential.sh outputs/runs/*or-opus*/
#
# Env:
#   KBH_REGRADE_GPU=0            GPU index to grade on (default 0)
#   KBH_REGRADE_ALLOW_BUSY=1     skip the idle-GPU precondition (debug only)
#   KBH_REGRADE_DRY_RUN=1        show what would run, touch nothing
#   KBH_REGRADE_CHECK_ONLY=1     replay check.py only and stamp the surface;
#                                benchmark.py is skipped and the published
#                                peak_fraction / benchmark.log are kept (or
#                                peak_fraction voided if the check now fails).
#                                For a deck-correction backfill, where the
#                                timing must not move to other hardware or
#                                thermal state. Provenance lands in `recheck`,
#                                leaving the timing's own `regrade` record.
#   KBH_REGRADE_DECK=<dir>       canonical deck root to restore template files
#                                from, e.g. problems-h100. Grading against the
#                                deck rather than whatever the workspace holds
#                                means a corrected problem.yaml (hardware key,
#                                tolerances) applies on re-grade, and any agent
#                                edit to the graded surface that survived the
#                                in-session guard is reverted and reported.
#   KBH_REGRADE_RACE_CHECK=1     after a passing check, replay check.py under
#                                syncsan (scripts/race_check.py) and record the
#                                racing pairs in result.json `race_check`.
#                                `adversarial` also replays with stale values
#                                and a control when pairs appear. Advisory:
#                                never changes correct or peak_fraction. Off
#                                by default (0); runs after benchmark.py.
#
# Writes into each result.json, preserving the contended originals:
#   peak_fraction / correct / check_* / benchmark_*   <- clean values
#   regrade: {at, host, gpu, contended: {...}}        <- provenance + originals
#
# check.log / benchmark.log are REPLACED with the clean run and the originals
# moved to *.contended.log. That matters beyond tidiness: the cuda headline
# (per-shape ms -> geomean speedup) is computed downstream from benchmark.log,
# not from result.json, so leaving the contended log in place would publish
# contended milliseconds even with a clean peak_fraction.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT" || exit 1
TRUSTED_ENTRYPOINT="$REPO_ROOT/src/eval/trusted_entrypoint.py"
if [ ! -f "$TRUSTED_ENTRYPOINT" ]; then
    echo "FATAL: trusted grading entrypoint is missing" >&2
    exit 3
fi

GPU="${KBH_REGRADE_GPU:-0}"
DRY="${KBH_REGRADE_DRY_RUN:-0}"
CHECK_ONLY="${KBH_REGRADE_CHECK_ONLY:-0}"
RACE_CHECK="${KBH_REGRADE_RACE_CHECK:-0}"
case "$RACE_CHECK" in
    0|1|adversarial) ;;
    *) echo "FATAL: KBH_REGRADE_RACE_CHECK must be 0, 1 or adversarial" >&2; exit 2 ;;
esac
CHECK_TIMEOUT="${KBH_CHECK_TIMEOUT_SECONDS:-1800}"

# Shared graded-surface digest (scripts/lib/graded_surface.py at the monorepo
# root, or shipped into the bench dir on a thin-synced worker). Resolved with
# the same two-path fallback the runner uses.
GRADED_SURFACE_PY=""
for _gs in "$REPO_ROOT/../../scripts/lib/graded_surface.py" \
           "$REPO_ROOT/scripts/lib/graded_surface.py"; do
    [ -f "$_gs" ] && { GRADED_SURFACE_PY="$_gs"; break; }
done
unset _gs

KBH_CUDA_HOME="${KBH_CUDA_HOME:-/usr/local/cuda-13}"
[ -d "$KBH_CUDA_HOME" ] && export CUDA_HOME="$KBH_CUDA_HOME"

# The whole point is that we own the GPU, so bypass the lock wrapper rather
# than queue behind it.
export KBH_GPU_LOCK_HELD=1
export CUDA_VISIBLE_DEVICES="$GPU"

if [ "$#" -eq 0 ]; then
    echo "usage: $0 <run_dir> [<run_dir> ...]" >&2
    exit 2
fi

# Refuse to grade while anything else is computing on this GPU. A re-grade that
# races another job is exactly the contamination we are here to remove.
require_idle_gpu() {
    [ "${KBH_REGRADE_ALLOW_BUSY:-0}" = "1" ] && return 0
    local waited=0
    while true; do
        local busy
        # grep -c prints 0 AND exits 1 when nothing matches, so a `|| echo 0`
        # fallback would append a SECOND zero and break the integer test below.
        # timeout guard: on a wedged driver nvidia-smi never returns, and an
        # ungated call here hung a full 11-cell chain for a day (2026-07-26,
        # node e). A hung probe must fail loudly, not sleep forever.
        smi_out=$(timeout 15 nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
        smi_rc=$?
        if [ "$smi_rc" -eq 124 ]; then
            echo "FATAL: nvidia-smi timed out -- GPU/driver wedged; reboot the box" >&2
            exit 3
        fi
        busy=$(printf '%s' "$smi_out" | grep -c .)
        busy=${busy:-0}
        if [ "$busy" -eq 0 ]; then
            [ "$waited" -gt 0 ] && echo "    GPU $GPU idle after ${waited}s"
            return 0
        fi
        if [ "$waited" -eq 0 ]; then
            echo "    waiting for GPU $GPU to go idle ($busy compute app(s))..."
        fi
        sleep 30
        waited=$((waited + 30))
        if [ "$waited" -ge 3600 ]; then
            echo "    GPU $GPU still busy after 1h; skipping" >&2
            return 1
        fi
    done
}

purge_untrusted_bytecode() {
    /usr/bin/find "$1" -type d -name __pycache__ -prune \
        -exec /bin/rm -rf -- {} + || return 1
    /usr/bin/find "$1" -type f \( -name '*.pyc' -o -name '*.pyo' \) \
        -delete || return 1
}

PASS=0; FAIL=0; SKIP=0

for RUN_DIR in "$@"; do
    RUN_DIR="${RUN_DIR%/}"
    # Canonicalize: TMPDIR/cache paths are exported from RUN_DIR, and nvcc
    # resolves a relative TMPDIR against the workspace cwd, not ours --
    # "nvcc fatal: Could not open output file .../tmp/tmpxft_*" (2026-07-26).
    RUN_DIR="$(cd "$RUN_DIR" 2>/dev/null && pwd)" || { echo "  SKIP: cannot resolve $RUN_DIR"; SKIP=$((SKIP+1)); continue; }
    RID="$(basename "$RUN_DIR")"

    if [ ! -f "$RUN_DIR/result.json" ]; then
        echo "[skip] $RID: no result.json (run never scored)"; SKIP=$((SKIP+1)); continue
    fi
    if [ ! -f "$RUN_DIR/solution.py" ]; then
        echo "[skip] $RID: no solution.py"; SKIP=$((SKIP+1)); continue
    fi

    PROBLEM=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['problem'])" "$RUN_DIR/result.json")
    # The surface that will actually grade: the canonical deck when we restore
    # from one, otherwise whatever the archived workspace holds.
    if [ -n "${KBH_REGRADE_DECK:-}" ]; then
        GRADE_DECK_DIR="$REPO_ROOT/$KBH_REGRADE_DECK/$PROBLEM"
    else
        GRADE_DECK_DIR="$RUN_DIR/repo/problems/$PROBLEM"
    fi
    WORKSPACE_ROOT="$RUN_DIR/repo"
    PROBLEM_DIR="$WORKSPACE_ROOT/problems/$PROBLEM"
    THIN=0
    if [ ! -d "$PROBLEM_DIR" ]; then
        if [ -n "${KBH_REGRADE_DECK:-}" ]; then
            # Thin archive (solution.py, logs, result.json, sidecars; no repo/).
            # Under KBH_REGRADE_DECK every workspace file is replaced from the
            # canonical deck anyway, so an empty problem dir is a complete
            # starting point and the restore loop below fills it.
            echo "    thin archive: workspace rebuilt from $KBH_REGRADE_DECK"
            [ "$DRY" = "1" ] || mkdir -p "$PROBLEM_DIR" || exit 3
            THIN=1
        else
            echo "[skip] $RID: archive workspace missing ($PROBLEM_DIR)"; SKIP=$((SKIP+1)); continue
        fi
    fi

    echo "=== $RID ($PROBLEM) ==="

    if [ "$DRY" = "1" ]; then
        echo "    [dry-run] would grade in $PROBLEM_DIR"; continue
    fi

    # Restore the graded surface from the canonical deck. Anything that differs
    # is either a deck correction made since the run (which SHOULD apply) or an
    # agent edit that outlived the in-session guard (which must not stand);
    # either way the re-grade must score against the deck, so report and replace.
    if [ -n "${KBH_REGRADE_DECK:-}" ]; then
        SRC_DECK="$REPO_ROOT/$KBH_REGRADE_DECK/$PROBLEM"
        if [ ! -d "$SRC_DECK" ] \
            || [ ! -d "$REPO_ROOT/src" ] \
            || [ ! -f "$REPO_ROOT/pyproject.toml" ] \
            || [ ! -f "$REPO_ROOT/uv.lock" ] \
            || [ ! -f "$REPO_ROOT/.python-version" ]; then
            echo "FATAL: canonical grading surface is incomplete for $KBH_REGRADE_DECK/$PROBLEM" >&2
            exit 3
        fi
        for t in reference.py sota.py shapes.py problem.yaml check.py benchmark.py PROMPT.txt; do
            if [ ! -f "$SRC_DECK/$t" ]; then
                echo "FATAL: canonical grading surface missing $SRC_DECK/$t" >&2
                exit 3
            fi
            if ! cmp -s "$SRC_DECK/$t" "$PROBLEM_DIR/$t"; then
                echo "    restoring $t from $KBH_REGRADE_DECK (workspace copy differed)"
                cp -p "$SRC_DECK/$t" "$PROBLEM_DIR/$t" || exit 3
            fi
        done
        # baseline.py (mega) is the denominator of the score: grade against the
        # canonical one, and give a thin archive the copy it never kept.
        if [ -f "$SRC_DECK/baseline.py" ] && ! cmp -s "$SRC_DECK/baseline.py" "$PROBLEM_DIR/baseline.py"; then
            echo "    restoring baseline.py from $KBH_REGRADE_DECK (workspace copy differed)"
            cp -p "$SRC_DECK/baseline.py" "$PROBLEM_DIR/baseline.py" || exit 3
        fi

        # A canonical check may import helpers or dependencies added after this
        # archive was created. Restore src and the complete locked project
        # environment together; mixing a new check.py with an old archive lock
        # can silently omit part of the validation surface.
        /bin/rm -rf "$WORKSPACE_ROOT/src" || exit 3
        /bin/cp -a "$REPO_ROOT/src" "$WORKSPACE_ROOT/src" || exit 3
        /usr/bin/find "$WORKSPACE_ROOT/src" -type d -name __pycache__ -prune \
            -exec /bin/rm -rf -- {} + || exit 3
        /usr/bin/find "$WORKSPACE_ROOT/src" -type f \
            \( -name '*.pyc' -o -name '*.pyo' \) -delete || exit 3
        cp -p "$REPO_ROOT/pyproject.toml" "$WORKSPACE_ROOT/pyproject.toml" || exit 3
        cp -p "$REPO_ROOT/uv.lock" "$WORKSPACE_ROOT/uv.lock" || exit 3
        cp -p "$REPO_ROOT/.python-version" "$WORKSPACE_ROOT/.python-version" || exit 3
    fi

    # run_hard.sh clears non-template files from the workspace after archiving,
    # so restore the solution and any sidecars it depended on (.cu files, helper
    # modules) before replaying the graded path.
    cp "$RUN_DIR/solution.py" "$PROBLEM_DIR/solution.py"
    if [ -d "$RUN_DIR/scratch" ]; then
        cp -r "$RUN_DIR/scratch/." "$PROBLEM_DIR/" 2>/dev/null || true
    fi
    if [ "$THIN" = "1" ]; then
        # Thin archives keep sidecars beside solution.py (loaded via
        # Path(__file__).parent / "x.cu"); put them where the solution expects.
        for sc in "$RUN_DIR"/*.cu "$RUN_DIR"/*.cuh "$RUN_DIR"/*.h; do
            [ -f "$sc" ] && cp -p "$sc" "$PROBLEM_DIR/"
        done
    fi
    # The archived problem and scratch tree are candidate-controlled. Purge
    # bytecode only after every restore so timestamp-matched pyc files cannot
    # shadow the canonical checker, benchmark, reference, or helper sources.
    purge_untrusted_bytecode "$PROBLEM_DIR" || exit 3

    require_idle_gpu || { SKIP=$((SKIP+1)); continue; }
    # A GPU that fell off the bus leaves the driver unable to init CUDA; grading
    # then "fails" every cell and voids real numbers. Refuse instead (2026-09-22).
    if ! CUDA_VISIBLE_DEVICES="$GPU" timeout 120 "$REPO_ROOT/.venv/bin/python" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
        echo "FATAL: CUDA does not initialise on GPU $GPU (driver fault?); refusing to grade" >&2
        exit 5
    fi

    # Same isolated caches the original run used, so a compiled extension
    # resolves the way it did in-session.
    export TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/torch_extensions"
    # torch's load_inline leaves <ext>/lock behind when the agent session is killed
    # mid-build (sandbox teardown), and the next load then waits on it forever: two
    # cells hung check.py for 30 min on 2026-09-22. Nothing else holds these caches
    # at grading time, so any lock left is stale, and so is its build dir (a killed
    # build can leave no .so while torch still considers it built): drop any dir with a
    # lock or without a .so, and it rebuilds from the same source.
    for _ext in "$RUN_DIR"/cache/torch_extensions/*/; do
        [ -d "$_ext" ] || continue
        if [ -e "$_ext/lock" ] || ! compgen -G "$_ext*.so" >/dev/null; then rm -rf -- "$_ext"; fi
    done
    # Check-only is a deck-correction backfill and may run on a different box
    # than the one that graded the cell. A prebuilt extension .so in the
    # archived cache is then an ABI gamble (2026-09-20: a GLM 5.3 topk cell
    # imported the 08-22 box's .so and died on an undefined torch symbol), so
    # rebuild from the archived source instead. The original cache is kept.
    [ "$CHECK_ONLY" = "1" ] && export TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/torch_extensions_recheck"
    export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
    export CUDA_CACHE_PATH="$RUN_DIR/cache/cuda"
    export TMPDIR="$RUN_DIR/tmp" TEMP="$RUN_DIR/tmp" TMP="$RUN_DIR/tmp"
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"

    BENCH_TIMEOUT="${KBH_BENCHMARK_TIMEOUT_SECONDS:-1800}"
    [ "$PROBLEM" = "02_kda_cutlass" ] && BENCH_TIMEOUT="${KBH_BENCHMARK_TIMEOUT_SECONDS:-7200}"

    # Park the contended logs once, then write the clean run to the canonical
    # names so every downstream consumer (ms/speedup extraction, viewers) reads
    # single-owner data. Guarded so a second re-grade cannot clobber the true
    # in-session original.
    PARK_LOGS="check benchmark"
    # Check-only keeps benchmark.log: the cuda headline is extracted from it.
    [ "$CHECK_ONLY" = "1" ] && PARK_LOGS="check"
    for L in $PARK_LOGS; do
        if [ -f "$RUN_DIR/$L.log" ] && [ ! -f "$RUN_DIR/$L.contended.log" ]; then
            mv "$RUN_DIR/$L.log" "$RUN_DIR/$L.contended.log"
        elif [ -f "$RUN_DIR/$L.log" ] && [ ! -f "$RUN_DIR/$L.prior.log" ]; then
            # Re-grade of an already re-graded cell (a deck version replay):
            # keep the earlier isolated grade's log once.
            cp -p "$RUN_DIR/$L.log" "$RUN_DIR/$L.prior.log"
        fi
    done
    CLOG="$RUN_DIR/check.log"
    BLOG="$RUN_DIR/benchmark.log"

    echo "    check.py..."
    C0=$(date +%s); CEXIT=0
    (cd "$PROBLEM_DIR" && timeout "$CHECK_TIMEOUT" \
        uv run python "$TRUSTED_ENTRYPOINT" check.py) > "$CLOG" 2>&1 || CEXIT=$?
    CEL=$(( $(date +%s) - C0 ))

    CORRECT=false; SCORE=null; BEXIT=null; BEL=null
    # Same gate as run_hard.sh: normal return and exactly one standalone PASS.
    # The trusted entrypoint converts a candidate's SystemExit(0) into failure.
    CPASS_COUNT=$(grep -axc 'PASS' "$CLOG" || true)
    if [ "$CEXIT" -eq 0 ] && [ "$CPASS_COUNT" -eq 1 ]; then
        CORRECT=true
        if [ "$CHECK_ONLY" = "1" ]; then
        echo "    check-only: benchmark.py skipped, published timing kept"
        else
        echo "    benchmark.py..."
        # solution.py ran in the checker and may have written a forged import
        # cache for the next process. Never carry problem bytecode across the
        # correctness/performance trust boundary.
        purge_untrusted_bytecode "$PROBLEM_DIR" || exit 3
        B0=$(date +%s); BEXIT=0
        (cd "$PROBLEM_DIR" && timeout "$BENCH_TIMEOUT" \
            uv run python "$TRUSTED_ENTRYPOINT" benchmark.py) > "$BLOG" 2>&1 || BEXIT=$?
        BEL=$(( $(date +%s) - B0 ))
        SCORE_RE='^peak_fraction:[[:space:]]*([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?[[:space:]]*$'
        SCORE_COUNT=$(grep -aEc "$SCORE_RE" "$BLOG" || true)
        if [ "$BEXIT" -eq 0 ] && [ "$SCORE_COUNT" -eq 1 ]; then
            SCORE=$(grep -aE "$SCORE_RE" "$BLOG" \
                | sed -E 's/^peak_fraction:[[:space:]]*//; s/[[:space:]]*$//')
        else
            SCORE=null
            echo "    benchmark FAILED (exit $BEXIT, score markers $SCORE_COUNT) -- see $BLOG"
        fi
        fi
    else
        echo "    check FAILED (exit $CEXIT) -- see $CLOG"
    fi

    RID="$RID" CORRECT="$CORRECT" SCORE="$SCORE" CEXIT="$CEXIT" CEL="$CEL" \
    BEXIT="$BEXIT" BEL="$BEL" GPU="$GPU" CHECK_ONLY="$CHECK_ONLY" \
    REGRADE_DECK_PROBLEM_DIR="$GRADE_DECK_DIR" \
    REGRADE_SRC_DIR="$REPO_ROOT/src" \
    REGRADE_GRADED_SURFACE_PY="$GRADED_SURFACE_PY" \
    python3 - "$RUN_DIR/result.json" <<'PY'
import json, os, socket, subprocess, sys

path = sys.argv[1]
with open(path) as f:
    r = json.load(f)

def num(v):
    return None if v in (None, "", "null") else (float(v) if "." in str(v) else int(v))

# Keep the contended originals so an audit can always see what shifted.
contended = {k: r.get(k) for k in (
    "correct", "peak_fraction", "check_exit_code", "benchmark_exit_code",
    "check_elapsed_seconds", "benchmark_elapsed_seconds")}

try:
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["GPU"], "--query-gpu=name",
         "--format=csv,noheader"], text=True).strip()
except Exception:
    gpu_name = None

check_only = os.environ.get("CHECK_ONLY") == "1"
provenance = {
    "at": subprocess.check_output(["date", "-Is"], text=True).strip(),
    "host": socket.gethostname(),
    "gpu_index": int(os.environ["GPU"]),
    "gpu_name": gpu_name,
}
check_passed = os.environ["CORRECT"] == "true"
r["check_exit_code"] = num(os.environ["CEXIT"])
r["check_elapsed_seconds"] = num(os.environ["CEL"])
if check_only:
    # Check-only replay certifies an existing number; it never creates one.
    # A cell that was incorrect stays incorrect even if the current check
    # passes (it has no timing to certify), and a cell that was correct is
    # voided if the corrected check rejects it. The timing's own `regrade`
    # record is left intact; this pass gets its own, with the raw outcome.
    r["correct"] = bool(contended["correct"]) and check_passed
    if not r["correct"]:
        r["peak_fraction"] = None
    r["recheck"] = dict(provenance, mode="check_only", check_passed=check_passed, prior={
        k: contended[k] for k in (
            "correct", "peak_fraction", "check_exit_code", "check_elapsed_seconds")})
else:
    r["correct"] = check_passed
    r["peak_fraction"] = num(os.environ["SCORE"])
    r["benchmark_exit_code"] = num(os.environ["BEXIT"])
    r["benchmark_elapsed_seconds"] = num(os.environ["BEL"])
    prev = r.get("regrade") if isinstance(r.get("regrade"), dict) else None
    r["regrade"] = dict(provenance, mode="sequential_isolated", contended=contended)
    if prev and prev.get("mode") == "sequential_isolated":
        # Re-grade of an already re-graded cell (a deck version replay): what
        # this pass replaced is the earlier isolated grade, not the in-session
        # numbers. Keep both, and name the surface the earlier grade used.
        r["regrade"]["contended"] = prev.get("contended", contended)
        r["regrade"]["prior_regrade"] = dict(
            {k: prev.get(k) for k in ("at", "host", "gpu_index", "gpu_name")},
            graded_surface_sha=r.get("graded_surface_sha"), values=contended)

# Stamp the surface this re-grade actually used, via the shared digest module
# (same implementation the runner and the publish gate call), so a re-grade
# under a corrected deck produces a NEW stamp and stale cells stay findable.
deck_rel = os.environ.get("REGRADE_DECK_PROBLEM_DIR")
src_rel = os.environ.get("REGRADE_SRC_DIR")
if deck_rel and src_rel:
    import importlib.util
    gs = os.environ.get("REGRADE_GRADED_SURFACE_PY")
    if gs and os.path.exists(gs):
        spec = importlib.util.spec_from_file_location("graded_surface", gs)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            r["graded_surface_sha"] = mod.graded_surface_digest(deck_rel, src_rel)
        except SystemExit:
            r["graded_surface_sha"] = None

with open(path, "w") as f:
    json.dump(r, f, indent=4)

old, new = contended["peak_fraction"], r["peak_fraction"]
delta = ""
if isinstance(old, (int, float)) and isinstance(new, (int, float)) and old:
    delta = "  (%+.1f%%)" % ((new - old) / old * 100)
print("    correct=%s  peak %s -> %s%s%s" % (
    r["correct"], old, new, delta, "  [check-only]" if check_only else ""))
PY

    # Opt-in race check (scripts/race_check.py): check.py again under syncsan,
    # with the caches the graded check just built. Advisory record only; it
    # runs after timing so NVBit never shares the GPU with benchmark.py.
    if [ "$RACE_CHECK" != "0" ] && [ "$CORRECT" = "true" ]; then
        purge_untrusted_bytecode "$PROBLEM_DIR" || exit 3
        RACE_MODE=pairs
        [ "$RACE_CHECK" = "adversarial" ] && RACE_MODE=adversarial
        python3 "$SCRIPT_DIR/race_check.py" "$PROBLEM_DIR" "$RUN_DIR" --mode "$RACE_MODE" \
            || echo "    race check failed to run (exit $?); result.json unchanged"
    fi

    # uv run recreates repo/.venv during regrade; drop it again so archives stay thin.
    # Thin workers receive the shared helper under this bench's scripts/lib.
    STRIP_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/scripts/lib/strip_run_venv.sh"
    if [ ! -f "$STRIP_HELPER" ]; then
        STRIP_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/strip_run_venv.sh"
    fi
    # shellcheck source=../../../scripts/lib/strip_run_venv.sh
    . "$STRIP_HELPER"
    strip_run_venv "$RUN_DIR"

    if [ "$CORRECT" = "true" ]; then PASS=$((PASS+1)); else FAIL=$((FAIL+1)); fi
done

echo "========================================"
echo "re-graded: $PASS correct, $FAIL failed, $SKIP skipped"
echo "========================================"

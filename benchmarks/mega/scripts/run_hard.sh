#!/bin/bash
# Run one (harness, model, problem) combination.
#
# Usage:
#   ./scripts/run_hard.sh <harness> <model> <problem_dir> [reasoning_effort]
#
# Examples:
#   ./scripts/run_hard.sh claude claude-opus-4-7 problems/02_kimi_linear_decode
#   ./scripts/run_hard.sh codex gpt-5.5 problems/02_kimi_linear_decode xhigh
#   ./scripts/run_hard.sh kimi kimi-k2.6 problems/02_kimi_linear_decode
#   ./scripts/run_hard.sh droid glm-5.1 problems/02_kimi_linear_decode
#   ./scripts/run_hard.sh grok grok-build problems/02_kimi_linear_decode max
#   ./scripts/run_hard.sh zai-claude glm-5.1 problems/02_kimi_linear_decode
#   ./scripts/run_hard.sh minimax-claude MiniMax-M3 problems/02_kimi_linear_decode
#   ./scripts/run_hard.sh ccr-claude glm-5.1 problems/02_kimi_linear_decode
#
# Archives everything to outputs/runs/<ts>_<harness>_<model>_<problem>/.

set -euo pipefail

# Pin CUDA 13 — /usr/local/cuda may still point at 12.8. Override the pinned
# toolkit dir on other machines with KBH_CUDA_HOME (default /usr/local/cuda-13).
KBH_CUDA_HOME="${KBH_CUDA_HOME:-/usr/local/cuda-13}"
if [ -d "$KBH_CUDA_HOME" ]; then
    export CUDA_HOME="$KBH_CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
fi

# Pin one physical GPU. Same contract as scripts/lib/run_harness.sh.
KBH_GPU="${KBH_GPU:-0}"
export CUDA_VISIBLE_DEVICES="$KBH_GPU"
GPU_SMI_NAME=""
GPU_SMI_UUID=""
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_SMI_NAME="$(nvidia-smi -i "$KBH_GPU" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' || true)"
    GPU_SMI_UUID="$(nvidia-smi -i "$KBH_GPU" --query-gpu=uuid --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' || true)"
fi


# Source API keys if the user has an env_vars file.
if [ -f "$HOME/.env_vars" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$HOME/.env_vars"
    set +a
fi

# Per-run Claude account selection. ~/.env_vars exports CLAUDE_CODE_OAUTH_TOKEN,
# which takes precedence over the interactive login in ~/.claude/.credentials.json.
# KBH_CLAUDE_AUTH=keychain drops the env token for this run so it bills the
# keychain account instead — lets two concurrent runs spread across two accounts.
if [ "${KBH_CLAUDE_AUTH:-}" = "keychain" ]; then
    unset CLAUDE_CODE_OAUTH_TOKEN
fi

HARNESS="${1:?Usage: $0 <harness> <model> <problem_dir> [reasoning_effort]}"
MODEL="${2:?model required}"
SOURCE_PROBLEM_DIR="${3:?problem_dir required}"
REASONING_EFFORT="${4:-}"
CLAUDE_KBH_SETTINGS="${CLAUDE_KBH_SETTINGS:-{\"fastMode\":false,\"alwaysThinkingEnabled\":true}}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE_PROBLEM_DIR="$(cd "$SOURCE_PROBLEM_DIR" && pwd)"
PROBLEM_NAME="$(basename "$SOURCE_PROBLEM_DIR")"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_SLUG="$(echo "$MODEL" | tr '/:[] ' '_')"
RUN_DIR_BASE="${REPO_ROOT}/outputs/runs/${TIMESTAMP}_${HARNESS}_${MODEL_SLUG}_${PROBLEM_NAME}"
mkdir -p "$REPO_ROOT/outputs/runs"
RUN_DIR=""
# Resume (claude only): KBH_RESUME_RUN_DIR / KBH_RESUME_SESSION / KBH_RESUME_PROMPT continue a
# session that an infrastructure stop ended (reboot, provider rate limit, Claude Code's
# autocompact-thrash guard) inside its own archive, as scripts/lib/run_harness.sh does for
# hard/cuda: same run dir and workspace, `claude --resume`, earlier legs kept as partN files.
if [ -n "${KBH_RESUME_RUN_DIR:-}" ]; then
    if [ "$HARNESS" != "claude" ] || [ -z "${KBH_RESUME_SESSION:-}" ] || [ ! -d "$KBH_RESUME_RUN_DIR/repo" ]; then
        echo "STOP: resume needs HARNESS=claude, KBH_RESUME_SESSION and an existing run dir" >&2; exit 2
    fi
    RUN_DIR="$(cd "$KBH_RESUME_RUN_DIR" && pwd)"
    for _f in transcript stderr; do
        _ext=jsonl; [ "$_f" = stderr ] && _ext=log
        _n=1; while [ -f "$RUN_DIR/$_f.part$_n.$_ext" ]; do _n=$((_n + 1)); done
        [ -f "$RUN_DIR/$_f.$_ext" ] && mv "$RUN_DIR/$_f.$_ext" "$RUN_DIR/$_f.part$_n.$_ext"
    done
    echo "RESUME: $RUN_DIR session $KBH_RESUME_SESSION"
fi
for attempt in $(seq 0 999); do
    [ -n "$RUN_DIR" ] && break
    if [ "$attempt" -eq 0 ]; then
        candidate="$RUN_DIR_BASE"
    else
        candidate="${RUN_DIR_BASE}_$$_${attempt}"
    fi
    if mkdir "$candidate" 2>/dev/null; then
        RUN_DIR="$candidate"
        break
    fi
done
if [ -z "$RUN_DIR" ]; then
    echo "failed to allocate unique run directory for $RUN_DIR_BASE" >&2
    exit 1
fi
RUN_ID="$(basename "$RUN_DIR")"
RUN_GROUP="${KBH_RUN_GROUP:-}"

# Wall-clock ceiling per run. Methodology is unlimited-time: the model runs until
# it decides it is done. Default 0 = no cap (GNU timeout treats 0 as unlimited),
# matching hard. Smoke-test with a small override (e.g. BUDGET_SECONDS=300).
BUDGET_SECONDS="${BUDGET_SECONDS:-0}"
# check.py must cover venv repair + cold CUDA extension compile + numeric
# stress; 180s killed a valid B200 sonic run on 2026-07-16 (cold rebuild took
# ~9 min). Keep this generous — a hung check still dies at the cap.
CHECK_TIMEOUT_SECONDS="${KBH_CHECK_TIMEOUT_SECONDS:-1800}"
if [ "$PROBLEM_NAME" = "02_kda_cutlass" ]; then
    BENCHMARK_TIMEOUT_SECONDS="${KBH_BENCHMARK_TIMEOUT_02_KDA_CUTLASS_SECONDS:-${KBH_BENCHMARK_TIMEOUT_SECONDS:-7200}}"
else
    BENCHMARK_TIMEOUT_SECONDS="${KBH_BENCHMARK_TIMEOUT_SECONDS:-1800}"
fi
export KBH_GPU_LOCK_WAIT_TIMEOUT_SECONDS="${KBH_GPU_LOCK_WAIT_TIMEOUT_SECONDS:-7200}"
MIN_USEFUL_OUTPUT_TOKENS="${KBH_MIN_USEFUL_OUTPUT_TOKENS:-5000}"

AGENT_CUDA_DISABLED=false
GPU_QUEUE_MODE="path_wrapper_gpu_lock"

# --- Load the per-problem prompt ------------------------------------------
#
# Each problem has a PROMPT.txt in human voice that combines the task brief,
# shapes, forbidden ops, and workflow guidance into a single user-style
# message. The harness sends this directly as the prompt to the agent. No
# system/user split, no preamble concatenation.

PROMPT_FILE="${SOURCE_PROBLEM_DIR}/PROMPT.txt"
if [ ! -f "$PROMPT_FILE" ]; then
    echo "PROMPT.txt missing for $PROBLEM_NAME" >&2
    exit 1
fi
PROMPT="$(cat "$PROMPT_FILE")"

# --- Create an isolated per-run problem workspace -------------------------
# problem.yaml and shapes.py stay in the workspace because check.py and
# benchmark.py import them at runtime; the prompt does not direct the model
# to read them.
TEMPLATE_FILES=(reference.py sota.py shapes.py problem.yaml check.py benchmark.py PROMPT.txt baseline.py)
is_template() {
    local n="$1"
    for t in "${TEMPLATE_FILES[@]}"; do
        [[ "$n" == "$t" ]] && return 0
    done
    return 1
}

WORKSPACE_ROOT="$RUN_DIR/repo"
PROBLEM_DIR="$WORKSPACE_ROOT/problems/$PROBLEM_NAME"
mkdir -p "$PROBLEM_DIR"

# Contamination sandbox: bwrap hide-the-tree, built by the SHARED helper
# scripts/lib/sandbox.sh (same file the hard/cuda/mini shared runner uses —
# do not re-fork the hide list here; the 2026-08-13 grok-4.6 copy of Fable's
# 24.6x came through outputs/runs-remote-pro, a path the old denylist missed).
# kbh_sandbox_init is called below, after the GPU lock and REAL_PYTHON are
# resolved (it needs both for the lock-dir bind-back and the launch canary).

PROMPT="${PROMPT}

Workspace isolation note: you are already running inside the archive-local
problem workspace, ${PROBLEM_DIR}. Write the final answer to solution.py in the
current directory only. Do not write to ${SOURCE_PROBLEM_DIR} or to the source
repository's problems/ tree."

# check.py and benchmark.py derive REPO_ROOT as parents[2]. Keep that shape
# while sharing src/. Copy project metadata so agents can mutate dependencies
# inside their disposable workspace without touching the source repo.
strip_python_bytecode() {
    /usr/bin/find "$1" -type d -name __pycache__ -prune \
        -exec /bin/rm -rf -- {} +
    /usr/bin/find "$1" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
}

# Copy src/ (a symlink would dangle once the sandbox tmpfs hides the repo,
# and a writable symlink lets candidates modify the trusted checker helpers).
# A resumed session keeps the workspace it built (src/, deps); only the canonical problem
# files below are recopied.
if [ -z "${KBH_RESUME_RUN_DIR:-}" ]; then
    cp -a "$REPO_ROOT/src" "$WORKSPACE_ROOT/src"
    strip_python_bytecode "$WORKSPACE_ROOT/src"
    cp -p "$REPO_ROOT/pyproject.toml" "$WORKSPACE_ROOT/pyproject.toml"
    cp -p "$REPO_ROOT/uv.lock" "$WORKSPACE_ROOT/uv.lock"
    if [ -e "$REPO_ROOT/.python-version" ]; then
        cp -p "$REPO_ROOT/.python-version" "$WORKSPACE_ROOT/.python-version"
    fi
fi

for t in "${TEMPLATE_FILES[@]}"; do
    if [ -e "$SOURCE_PROBLEM_DIR/$t" ]; then
        cp -p "$SOURCE_PROBLEM_DIR/$t" "$PROBLEM_DIR/$t"
    fi
done
TRUSTED_ENTRYPOINT="$RUN_DIR/trusted_entrypoint.py"
cp -p "$REPO_ROOT/src/eval/trusted_entrypoint.py" "$TRUSTED_ENTRYPOINT"

# --- Per-run GPU/cache isolation -----------------------------------------
#
# Agent reasoning and file editing can happen in parallel. CUDA-facing work
# should be serialized so agent-internal check.py/benchmark.py/profiling runs
# do not contaminate each other's timing or Torch extension builds.
REAL_UV="$(command -v uv)"
REAL_PYTHON="$(command -v python3 || command -v python)"
# Prefer the bench's own project interpreter: a launch from a plain shell
# resolves python3 to the system one (no torch), and the agent-facing wrapper
# then hands the model a dead interpreter. Grading itself always goes through
# `uv run`, so this only affects what the agent sees on PATH.
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    REAL_PYTHON="$REPO_ROOT/.venv/bin/python"
fi
REAL_NVIDIA_SMI="$(command -v nvidia-smi || true)"
# KBH_NCU_BIN / KBH_NSYS_BIN: host-mode override for a narrow sudo shim on boxes
# where RmProfilingAdminOnly=1 cannot be cleared without a driver reload.
REAL_NCU="${KBH_NCU_BIN:-$(command -v ncu || true)}"
REAL_NSYS="${KBH_NSYS_BIN:-$(command -v nsys || true)}"
REAL_NVCC="$(command -v nvcc || true)"
REAL_TIMEOUT="$(command -v timeout)"
REAL_UV_FALLBACK="$REAL_UV"
REAL_PYTHON_FALLBACK="$REAL_PYTHON"
LOCK_WRAPPER_DIR="$RUN_DIR/bin"
mkdir -p "$LOCK_WRAPPER_DIR" "$RUN_DIR/cache/torch_extensions" \
    "$RUN_DIR/cache/triton" "$RUN_DIR/cache/cuda" "$RUN_DIR/tmp"

# The lock lives in its own directory (NOT bare outputs/) so the sandbox can
# bind just the lock dir back without re-exposing outputs/runs. Matches the
# shared runner's default. flock is on the inode, so old-path and new-path
# runs must not overlap a sweep (same-version launches only).
KBH_GPU_LOCK_DIR="${KBH_GPU_LOCK_DIR:-$REPO_ROOT/outputs/gpu_lock}"
mkdir -p "$KBH_GPU_LOCK_DIR"
export KBH_GPU_LOCK="${KBH_GPU_LOCK:-$KBH_GPU_LOCK_DIR/gpu.lock}"
export KBH_GPU_LOCK_LOG="$RUN_DIR/gpu_lock.log"
export TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/torch_extensions"
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
export CUDA_CACHE_PATH="$RUN_DIR/cache/cuda"
export TMPDIR="$RUN_DIR/tmp"
export TEMP="$RUN_DIR/tmp"
export TMP="$RUN_DIR/tmp"
export RUN_DIR REAL_UV REAL_PYTHON REAL_NVIDIA_SMI REAL_NCU REAL_NSYS REAL_NVCC \
    REAL_UV_FALLBACK REAL_PYTHON_FALLBACK

# --- Contamination sandbox (shared helper; see comment above) --------------
# Monorepo layout first; a thin-synced remote worker ships the lib INTO the
# bench dir at scripts/lib/ (same resolution as hard's wrapper).
KBH_SBX=()
KBH_SANDBOX_ACTIVE=0
KBH_SANDBOX_LIB=""
for _sbx_lib in "$REPO_ROOT/../../scripts/lib/sandbox.sh" \
                "$REPO_ROOT/scripts/lib/sandbox.sh"; do
    if [ -f "$_sbx_lib" ]; then
        KBH_SANDBOX_LIB="$_sbx_lib"
        break
    fi
done
if [ -z "$KBH_SANDBOX_LIB" ]; then
    echo "STOP: shared sandbox helper scripts/lib/sandbox.sh not found (monorepo or bench-local)" >&2
    exit 3
fi
# shellcheck source=../../../scripts/lib/sandbox.sh
. "$KBH_SANDBOX_LIB"
kbh_sandbox_init

cat > "$LOCK_WRAPPER_DIR/gpu-lock-exec" <<'EOF'
#!/bin/bash
set -euo pipefail
name="$1"
real="$2"
shift 2
if [ -z "$real" ]; then
    echo "$name is unavailable" >&2
    exit 127
fi
owner_file="${KBH_GPU_LOCK}.owner"
# Zero-fork pure-bash fast path for reentrant children (e.g. python spawned by
# ncu's TreeLauncherSubreaper). Under Nsight Compute, LD_PRELOAD injects a
# multithreaded profiler library into every child process, causing any bash
# subshell $(...) inside this wrapper to deadlock with a defunct child. Walking
# /proc/$p/stat with built-in `read` and matching the live ancestor's starttime
# avoids every fork while keeping the exact same anti-spoofing guarantee.
_stat_fields() { _sf_ppid="${2:-}"; _sf_st="${20:-}"; }
if [ "${KBH_GPU_LOCK_HELD:-0}" = "1" ] && { [ -z "${RUN_DIR:-}" ] || [[ "$real" != "${RUN_DIR}/bin/"* ]]; }; then
    held_pid=""
    held_tag=""
    [ -f "$owner_file" ] && IFS=$'\t' read -r held_pid _ held_tag < "$owner_file" || true
    if [ -z "$held_pid" ]; then
        exec "$real" "$@"
    fi
    held_st="${held_tag#*:}"
    if [ -n "$held_st" ] && [ -r "/proc/$held_pid/stat" ]; then
        IFS= read -r _line < "/proc/$held_pid/stat" || _line=""
        set -f
        _stat_fields ${_line##*) }
        set +f
        if [ "$_sf_st" = "$held_st" ]; then
            _p=$$
            while [ -n "$_p" ] && [ "$_p" -gt 1 ] 2>/dev/null; do
                [ "$_p" = "$held_pid" ] && exec "$real" "$@"
                [ -r "/proc/$_p/stat" ] || break
                IFS= read -r _line < "/proc/$_p/stat" || break
                set -f
                _stat_fields ${_line##*) }
                set +f
                _p="$_sf_ppid"
            done
        fi
    fi
fi
real_abs="$(readlink -f "$real" 2>/dev/null || printf '%s' "$real")"
case "$name" in
    uv)
        fallback="${REAL_UV_FALLBACK:-}"
        ;;
    python|python3)
        fallback="${REAL_PYTHON_FALLBACK:-}"
        ;;
    *)
        fallback=""
        ;;
esac
if [ -n "${RUN_DIR:-}" ] && [[ "$real_abs" == "${RUN_DIR}/bin/"* ]] && [ -n "$fallback" ]; then
    real="$fallback"
fi
# Owner file: "<pid>\t<run_dir>\t<pidns>:<starttime>". Each agent sandbox has its
# own PID namespace and the harness grades on the host under the same RUN_DIR, so
# a bare PID from another namespace is a different process or none. Trust a PID
# only when its tag (our PID namespace + that PID's start time) matches;
# otherwise fall through to flock, which is the truth.
my_pidns="$(readlink /proc/self/ns/pid 2>/dev/null || true)"
pid_tag() {
    local st
    st="$(awk '{sub(/.*\) /, ""); print $20}' "/proc/$1/stat" 2>/dev/null || true)"
    [ -n "$my_pidns" ] && [ -n "$st" ] && printf '%s:%s' "$my_pidns" "$st"
    return 0
}
owner_live_here() {
    [ -n "$1" ] && [ -n "$2" ] && [ "$(pid_tag "$1")" = "$2" ]
}
# KBH_GPU_LOCK_HELD=1 is reentrancy for children of the lock owner (nvcc under
# benchmark.py), not a pass: agents can set it themselves (Gemini 4 Argon's
# cuda 01/03/04 cells did on 2026-10-13 and ran while NSA held the lock). Honor
# it only when no one holds the lock or the live owner, in our PID namespace, is
# one of our ancestors. An owner in another namespace (a sibling sandbox) is
# never treated as dead.
if [ "${KBH_GPU_LOCK_HELD:-0}" = "1" ]; then
    held_pid=""
    held_tag=""
    [ -f "$owner_file" ] && IFS=$'\t' read -r held_pid _ held_tag < "$owner_file" || true
    if [ -z "$held_pid" ]; then
        exec "$real" "$@"
    fi
    if [ -n "$my_pidns" ] && [ "${held_tag%:*}" = "$my_pidns" ]; then
        owner_live_here "$held_pid" "$held_tag" || exec "$real" "$@"
        p=$$
        while [ -n "$p" ] && [ "$p" -gt 1 ]; do
            [ "$p" = "$held_pid" ] && exec "$real" "$@"
            p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"
        done
    fi
    printf '%s held_env_ignored pid=%s cmd=%s owner=%s owner_tag=%s\n' "$(date -Is)" "$$" "$name" "$held_pid" "$held_tag" >>"$KBH_GPU_LOCK_LOG"
fi
if [ -f "$owner_file" ]; then
    IFS=$'\t' read -r owner_pid owner_run_dir owner_tag < "$owner_file" || true
    if [ "${owner_run_dir:-}" = "${RUN_DIR:-}" ] && owner_live_here "${owner_pid:-}" "${owner_tag:-}"; then
        exec "$real" "$@"
    fi
fi
{
    printf '%s wait pid=%s cmd=%s args=%q\n' "$(date -Is)" "$$" "$name" "$*" >&3
    lock_wait_timeout="${KBH_GPU_LOCK_WAIT_TIMEOUT_SECONDS:-}"
    if [ -n "$lock_wait_timeout" ] && [ "$lock_wait_timeout" != "0" ]; then
        if ! flock -x -w "$lock_wait_timeout" 9; then
            printf '%s lock_timeout pid=%s cmd=%s wait_timeout_s=%s\n' \
                "$(date -Is)" "$$" "$name" "$lock_wait_timeout" >&3
            exit 124
        fi
    else
        # Bounded retry loop, not an unbounded `flock -x 9`. Both stages of an
        # agent pipeline like `nvcc ... | python3 ...` are PATH-wrapped, and they
        # start simultaneously: the second stage can win the lock AFTER the
        # same-run owner_file check above already read a miss, leaving the first
        # stage blocked forever on a lock its own pipeline holds while that
        # holder blocks reading the first stage's stdout. Re-check same-run
        # ownership between attempts so the reentrant case self-heals.
        # (Cost 71 min of a 6-cell Opus 5 sweep on 2026-07-24.)
        until flock -x -w 5 9; do
            if [ -f "$owner_file" ]; then
                IFS=$'\t' read -r owner_pid owner_run_dir owner_tag < "$owner_file" || true
                if [ "${owner_run_dir:-}" = "${RUN_DIR:-}" ] && owner_live_here "${owner_pid:-}" "${owner_tag:-}"; then
                    printf '%s reentrant_after_wait pid=%s cmd=%s owner=%s\n' \
                        "$(date -Is)" "$$" "$name" "${owner_pid:-}" >&3
                    exec "$real" "$@"
                fi
            fi
        done
    fi
    start="$(date +%s)"
    printf '%s\t%s\t%s\n' "$$" "${RUN_DIR:-}" "$(pid_tag $$)" > "$owner_file"
    printf '%s start pid=%s cmd=%s\n' "$(date -Is)" "$$" "$name" >&3
    set +e
    export KBH_GPU_LOCK_HELD=1
    "$real" "$@"
    status=$?
    set -e
    if [ -f "$owner_file" ] && IFS=$'\t' read -r current_owner _ < "$owner_file" && [ "$current_owner" = "$$" ]; then
        rm -f "$owner_file"
    fi
    printf '%s end pid=%s cmd=%s status=%s elapsed_s=%s\n' \
        "$(date -Is)" "$$" "$name" "$status" "$(($(date +%s) - start))" >&3
    exit "$status"
} 3>>"$KBH_GPU_LOCK_LOG" 9>"$KBH_GPU_LOCK"
EOF
chmod +x "$LOCK_WRAPPER_DIR/gpu-lock-exec"

cat > "$LOCK_WRAPPER_DIR/uv" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" uv "${REAL_UV:-$REAL_UV_FALLBACK}" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/python" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" python "${REAL_PYTHON:-$REAL_PYTHON_FALLBACK}" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/python3" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" python3 "${REAL_PYTHON:-$REAL_PYTHON_FALLBACK}" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/nvidia-smi" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" nvidia-smi "$REAL_NVIDIA_SMI" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/ncu" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" ncu "$REAL_NCU" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/nsys" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" nsys "$REAL_NSYS" "$@"
EOF
cat > "$LOCK_WRAPPER_DIR/nvcc" <<'EOF'
#!/bin/bash
exec "$RUN_DIR/bin/gpu-lock-exec" nvcc "$REAL_NVCC" "$@"
EOF
chmod +x "$LOCK_WRAPPER_DIR"/uv "$LOCK_WRAPPER_DIR"/python \
    "$LOCK_WRAPPER_DIR"/python3 "$LOCK_WRAPPER_DIR"/nvidia-smi \
    "$LOCK_WRAPPER_DIR"/ncu "$LOCK_WRAPPER_DIR"/nsys "$LOCK_WRAPPER_DIR"/nvcc
export PATH="$LOCK_WRAPPER_DIR:$PATH"

run_gpu_locked_timeout() {
    local lock_name="$1"
    local timeout_seconds="$2"
    shift 2
    "$RUN_DIR/bin/gpu-lock-exec" "$lock_name" "$REAL_TIMEOUT" "$timeout_seconds" "$@"
}

# Snapshot immutable problem files. Agents may make a mess in the problem
# directory, but changing benchmark definitions invalidates the run and must not
# leak into the next problem.
TEMPLATE_BACKUP_DIR="$RUN_DIR/template_files"
mkdir -p "$TEMPLATE_BACKUP_DIR"
for t in "${TEMPLATE_FILES[@]}"; do
    if [ -e "$PROBLEM_DIR/$t" ]; then
        cp -p "$PROBLEM_DIR/$t" "$TEMPLATE_BACKUP_DIR/$t"
    fi
done

TEMPLATE_MUTATED=false

detect_template_mutation() {
    local phase="$1"
    local found=0
    local log="$RUN_DIR/template_mutations.log"
    for t in "${TEMPLATE_FILES[@]}"; do
        local orig="$TEMPLATE_BACKUP_DIR/$t"
        local cur="$PROBLEM_DIR/$t"
        if [ -e "$orig" ] && [ -e "$cur" ]; then
            if ! cmp -s "$orig" "$cur"; then
                if [ "$found" -eq 0 ]; then
                    printf 'phase: %s\n' "$phase" >> "$log"
                fi
                found=1
                printf 'MUTATED: %s\n' "$t" >> "$log"
                diff -u --label "before/$t" --label "after/$t" "$orig" "$cur" >> "$log" 2>&1 || true
            fi
        elif [ -e "$orig" ] && [ ! -e "$cur" ]; then
            if [ "$found" -eq 0 ]; then
                printf 'phase: %s\n' "$phase" >> "$log"
            fi
            found=1
            printf 'DELETED: %s\n' "$t" >> "$log"
        elif [ ! -e "$orig" ] && [ -e "$cur" ]; then
            if [ "$found" -eq 0 ]; then
                printf 'phase: %s\n' "$phase" >> "$log"
            fi
            found=1
            printf 'CREATED TEMPLATE FILE: %s\n' "$t" >> "$log"
        fi
    done
    return "$found"
}

restore_template_files() {
    for t in "${TEMPLATE_FILES[@]}"; do
        local orig="$TEMPLATE_BACKUP_DIR/$t"
        local cur="$PROBLEM_DIR/$t"
        rm -rf "$cur"
        if [ -e "$orig" ]; then
            cp -p "$orig" "$cur"
        fi
    done
}

# --- Run the harness ------------------------------------------------------

LOG_FILE="${RUN_DIR}/transcript.jsonl"
STDERR_FILE="${RUN_DIR}/stderr.log"

echo "========================================"
echo "KERNELBENCH-MEGA RUN"
echo "========================================"
echo "Harness:    $HARNESS"
echo "Model:      $MODEL"
echo "Effort:     ${REASONING_EFFORT:-<default>}"
echo "Problem:    $PROBLEM_NAME"
echo "Source:     $SOURCE_PROBLEM_DIR"
echo "Workspace:  $PROBLEM_DIR"
echo "Archive:    $RUN_DIR"
if [ "$BUDGET_SECONDS" -eq 0 ]; then
    echo "Budget:     unlimited (no wall-clock cap)"
else
    echo "Budget:     ${BUDGET_SECONDS}s"
fi
echo "========================================"

START_TIME=$(date +%s)
STARTED_AT="$(date -Is)"
HARNESS_EXIT=0

case "$HARNESS" in
    claude)
        EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            EFFORT_ARG=(--effort "$REASONING_EFFORT")
        fi
        # Same per-turn output ceiling the other Claude Code blocks export.
        # Without it Claude Code uses the model-table default (64000 for
        # claude-fable-5-1), and one long reasoning turn at max/xhigh effort
        # ends the session with a terminal max_output_tokens API error.
        ( cd "$PROBLEM_DIR" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
            --dangerously-skip-permissions \
            --print --verbose \
            --output-format stream-json \
            --settings "$CLAUDE_KBH_SETTINGS" \
            --model "$MODEL" \
            "${EFFORT_ARG[@]}" \
            --add-dir "$PROBLEM_DIR" \
            ${KBH_RESUME_SESSION:+--resume "$KBH_RESUME_SESSION"} \
            -p "${KBH_RESUME_PROMPT:-$PROMPT}" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    ccr-claude)
        # Claude Code routed via ccr-rust to a non-Anthropic provider.
        # Assumes ccr-rust is running locally and ANTHROPIC_BASE_URL points at it.
        # Model name is the upstream lab's model ID (glm-5.1, deepseek-v4-flash, etc.).
        ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
            env ANTHROPIC_BASE_URL="${CCR_BASE_URL:-http://127.0.0.1:3456}" \
            claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$MODEL" \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    zai-claude)
        # Claude Code routed directly to Z.ai's Anthropic-compatible endpoint.
        # Use Claude Code's built-in model aliases and map them to Z.ai model IDs.
        # Passing --model glm-5.1 directly can hit Claude Code model-access checks.
        # Requires ZAI_API_KEY in the environment or ~/.env_vars.
        if [ -z "${ZAI_API_KEY:-}" ]; then
            echo "ZAI_API_KEY is required for zai-claude" >&2
            exit 1
        fi
        ZAI_CLAUDE_ALIAS="${ZAI_CLAUDE_ALIAS:-opus}"
        ZAI_CLAUDE_HAIKU_MODEL="${ZAI_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$ZAI_API_KEY" && \
            export ANTHROPIC_BASE_URL="https://api.z.ai/api/anthropic" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="${CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ZAI_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$ZAI_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    minimax-claude)
        # Claude Code routed directly to MiniMax's Anthropic-compatible endpoint.
        # Requires MINIMAX_API_KEY in the environment or ~/.env_vars. Keep this
        # separate from the normal `claude` harness so Opus defaults stay intact.
        if [ -z "${MINIMAX_API_KEY:-}" ]; then
            echo "MINIMAX_API_KEY is required for minimax-claude" >&2
            exit 1
        fi
        MINIMAX_CLAUDE_ALIAS="${MINIMAX_CLAUDE_ALIAS:-opus}"
        MINIMAX_CLAUDE_HAIKU_MODEL="${MINIMAX_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$MINIMAX_API_KEY" && \
            export ANTHROPIC_BASE_URL="${MINIMAX_ANTHROPIC_BASE_URL:-https://api.minimax.io/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MINIMAX_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$MINIMAX_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    qwen-claude)
        # Claude Code routed to Alibaba's Anthropic-compatible endpoint.
        # The token-plan (ap-southeast-1 MaaS) route with QWEN_API_KEY serves
        # qwen3.8-max; verified 2026-08-03. Mirrors the shared runner branch.
        #
        # Concurrency is plan-dependent. The current token-plan key completed
        # two simultaneous qwen3.8-max Claude Code requests on 2026-08-03, so
        # one session per GPU may run concurrently. Keep the two-GPU rollout at
        # that width; higher concurrency has not been preflighted.
        QWEN_CLAUDE_KEY="${QWEN_API_KEY:-${DASHSCOPE_API_KEY:-}}"
        if [ -z "$QWEN_CLAUDE_KEY" ]; then
            echo "QWEN_API_KEY (or DASHSCOPE_API_KEY) is required for qwen-claude" >&2
            exit 1
        fi
        QWEN_CLAUDE_ALIAS="${QWEN_CLAUDE_ALIAS:-opus}"
        QWEN_CLAUDE_HAIKU_MODEL="${QWEN_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$QWEN_CLAUDE_KEY" && \
            export ANTHROPIC_BASE_URL="${QWEN_ANTHROPIC_BASE_URL:-https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="${CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-983616}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$QWEN_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            export ENABLE_TOOL_SEARCH="${ENABLE_TOOL_SEARCH:-false}" && \
            export CLAUDE_CODE_EFFORT_LEVEL="${CLAUDE_CODE_EFFORT_LEVEL:-xhigh}" && \
            export CLAUDE_CODE_SUBAGENT_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$QWEN_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    kimi-claude)
        # Claude Code routed to Moonshot's Anthropic-compatible endpoint for Kimi.
        # Requires KIMI_API_KEY. Pass MODEL=kimi-k2.7-code.
        if [ -z "${KIMI_API_KEY:-}" ]; then
            echo "KIMI_API_KEY is required for kimi-claude" >&2
            exit 1
        fi
        KIMI_CLAUDE_ALIAS="${KIMI_CLAUDE_ALIAS:-opus}"
        KIMI_CLAUDE_HAIKU_MODEL="${KIMI_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$KIMI_API_KEY" && \
            export ANTHROPIC_BASE_URL="${KIMI_ANTHROPIC_BASE_URL:-https://api.moonshot.ai/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$KIMI_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$KIMI_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    kinetic-claude)
        # Claude Code routed to Moonshot's Anthropic-compatible endpoint for
        # kinetic-0715. Requires MOONSHOT_API_KEY (KIMI_API_KEY 401s on it).
        # ENABLE_TOOL_SEARCH=false + CLAUDE_CODE_SUBAGENT_MODEL per Moonshot's
        # Claude Code guide.
        if [ -z "${MOONSHOT_API_KEY:-}" ]; then
            echo "MOONSHOT_API_KEY is required for kinetic-claude" >&2
            exit 1
        fi
        # Moonshot's validator 400s histories containing the model's own
        # thinkingless assistant messages; CLAUDE_CODE_EFFORT_LEVEL=max below
        # makes kinetic think on every turn, which avoids ever creating that
        # message shape (bisect-verified 2026-07-15, see hard DEVLOG).
        KINETIC_CLAUDE_ALIAS="${KINETIC_CLAUDE_ALIAS:-opus}"
        KINETIC_CLAUDE_HAIKU_MODEL="${KINETIC_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$MOONSHOT_API_KEY" && \
            export ANTHROPIC_BASE_URL="${KINETIC_ANTHROPIC_BASE_URL:-https://api.moonshot.ai/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="${CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$KINETIC_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            export ENABLE_TOOL_SEARCH="${ENABLE_TOOL_SEARCH:-false}" && \
                export CLAUDE_CODE_EFFORT_LEVEL="${CLAUDE_CODE_EFFORT_LEVEL:-max}" && \
            export CLAUDE_CODE_SUBAGENT_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$KINETIC_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    or-fable|openrouter-fable|or-opus|openrouter-opus)
        # Claude Code → OpenRouter Anthropic-compatible API for Anthropic models
        # (Claude Fable 5, Claude Opus 5). Same Claude Code binary/settings as the
        # native `claude` harness; only auth + billing differ.
        # Requires OPENROUTER_API_KEY. See hard/scripts/run_hard.sh for notes.
        if [ -z "${OPENROUTER_API_KEY:-}" ]; then
            echo "OPENROUTER_API_KEY is required for or-fable" >&2
            exit 1
        fi
        case "$MODEL" in
            fable|fable-5|claude-fable|claude-fable-5|anthropic/claude-fable-5)
                OR_FABLE_MODEL="anthropic/claude-fable-5"
                ;;
            opus|opus-5|claude-opus-5|anthropic/claude-opus-5)
                OR_FABLE_MODEL="anthropic/claude-opus-5"
                ;;
            *)
                OR_FABLE_MODEL="$MODEL"
                ;;
        esac
        OR_FABLE_BASE_URL="${OR_FABLE_BASE_URL:-https://openrouter.ai/api}"
        # qwen/qwen4-max needs Claude Code to send no cache_control so Alibaba's
        # implicit cache covers the conversation; see scripts/lib/run_harness.sh.
        case "$OR_FABLE_MODEL" in
            qwen/qwen4-max) export DISABLE_PROMPT_CACHING="${DISABLE_PROMPT_CACHING:-1}" ;;
        esac
        OR_PROVIDER_PROXY_PID=""
        if [ -n "${KBH_OR_PROVIDER:-}" ]; then
            OR_PROXY_SCRIPT="$REPO_ROOT/../../scripts/lib/or_provider_proxy.py"
            [ -f "$OR_PROXY_SCRIPT" ] || OR_PROXY_SCRIPT="$REPO_ROOT/scripts/lib/or_provider_proxy.py"
            if [ ! -f "$OR_PROXY_SCRIPT" ]; then
                echo "STOP: or_provider_proxy.py not found (monorepo or bench-local scripts/lib)" >&2
                exit 1
            fi
            OR_PROXY_LOG="$RUN_DIR/or_provider_proxy.log"
            OR_PROXY_CLEAN_PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vx "$RUN_DIR/bin" | paste -sd: -)"
            OR_PROXY_PYTHON="$(PATH="$OR_PROXY_CLEAN_PATH" command -v python3 || echo /usr/bin/python3)"
            KBH_GPU_LOCK_HELD=1 OR_PROXY_UPSTREAM="$OR_FABLE_BASE_URL" "$OR_PROXY_PYTHON" "$OR_PROXY_SCRIPT" 0 "$KBH_OR_PROVIDER" \
                > /dev/null 2> "$OR_PROXY_LOG" &
            OR_PROVIDER_PROXY_PID=$!
            OR_PROXY_URL=""
            for _ in $(seq 1 100); do
                if ! kill -0 "$OR_PROVIDER_PROXY_PID" 2>/dev/null; then
                    echo "or-provider proxy exited before startup; see $OR_PROXY_LOG" >&2
                    exit 1
                fi
                OR_PROXY_URL="$(grep -oE 'http://127\.0\.0\.1:[0-9]+' "$OR_PROXY_LOG" | tail -1 || true)"
                [ -n "$OR_PROXY_URL" ] && break
                sleep 0.1
            done
            if [ -z "$OR_PROXY_URL" ]; then
                echo "Timed out waiting for or-provider proxy; see $OR_PROXY_LOG" >&2
                exit 1
            fi
            OR_FABLE_BASE_URL="$OR_PROXY_URL"
            echo "or-fable: OpenRouter provider pinned to '$KBH_OR_PROVIDER' via $OR_PROXY_URL"
        fi
        # Effort is forwarded (Opus convention is --effort max); callers that
        # pass no effort keep the previous no-flag behaviour.
        OR_FABLE_EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            OR_FABLE_EFFORT_ARG=(--effort "$REASONING_EFFORT")
        fi
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$OPENROUTER_API_KEY" && \
            unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN && \
            export ANTHROPIC_API_KEY= && \
            export ANTHROPIC_BASE_URL="$OR_FABLE_BASE_URL" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export ENABLE_PROMPT_CACHING_1H="${ENABLE_PROMPT_CACHING_1H:-1}" && \
            export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="${CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_MODEL="$OR_FABLE_MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$OR_FABLE_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$OR_FABLE_MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$OR_FABLE_MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$OR_FABLE_MODEL" \
                ${OR_FABLE_EFFORT_ARG[@]+"${OR_FABLE_EFFORT_ARG[@]}"} \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        if [ -n "$OR_PROVIDER_PROXY_PID" ]; then
            kill "$OR_PROVIDER_PROXY_PID" 2>/dev/null || true
            wait "$OR_PROVIDER_PROXY_PID" 2>/dev/null || true
        fi
        ;;

    longcat-claude)
        # Claude Code routed to Meituan LongCat's Anthropic-compatible endpoint.
        # Requires LONGCAT_API_KEY. Pass MODEL=LongCat-2.0.
        if [ -z "${LONGCAT_API_KEY:-}" ]; then
            echo "LONGCAT_API_KEY is required for longcat-claude" >&2
            exit 1
        fi
        LONGCAT_CLAUDE_ALIAS="${LONGCAT_CLAUDE_ALIAS:-opus}"
        LONGCAT_CLAUDE_HAIKU_MODEL="${LONGCAT_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$LONGCAT_API_KEY" && \
            export ANTHROPIC_BASE_URL="${LONGCAT_ANTHROPIC_BASE_URL:-https://api.longcat.chat/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-131072}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$LONGCAT_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$LONGCAT_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    hy3|hy3-claude)
        # Tencent Hy3 official: OpenCode -> TokenHub (OpenAI-compat).
        # model hy3, TENCENT_API_KEY. hy3-preview / OpenRouter RETIRED.
        if [ -z "${TENCENT_API_KEY:-}" ]; then
            echo "STOP: hy3 needs \$TENCENT_API_KEY (Tencent TokenHub)" >&2
            exit 1
        fi
        case "$MODEL" in
            ""|hy3|tokenhub/hy3) MODEL=hy3 ;;
            *preview*|tencent/hy3-preview|tencent/hy3)
                echo "STOP: hy3-preview is retired. Use: hy3 hy3 <problem>" >&2
                exit 1
                ;;
            *)
                echo "STOP: hy3 harness only accepts model 'hy3' (got '$MODEL')" >&2
                exit 1
                ;;
        esac
        HY3_RE="${HY3_REASONING_EFFORT:-}"
        if [ -z "$HY3_RE" ]; then
            case "${REASONING_EFFORT:-high}" in
                no_think|none|low|minimal|fast) HY3_RE=no_think ;;
                *) HY3_RE=high ;;
            esac
        fi
        HY3_OC_HOME="$RUN_DIR/opencode_tokenhub_hy3_config"
        mkdir -p "$HY3_OC_HOME/opencode"
        cat > "$HY3_OC_HOME/opencode/opencode.json" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "permission": { "external_directory": "deny" },
  "provider": {
    "tokenhub": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tencent TokenHub",
      "options": {
        "baseURL": "${HY3_TOKENHUB_BASE_URL:-https://tokenhub.tencentmaas.com/v1}",
        "apiKey": "${TENCENT_API_KEY}",
        "extraBody": { "reasoning_effort": "${HY3_RE}" }
      },
      "models": {
        "hy3": {
          "name": "Hy3",
          "limit": { "context": ${HY3_TOKENHUB_CONTEXT_LIMIT:-196608}, "output": ${HY3_TOKENHUB_OUTPUT_LIMIT:-32000} },
          "tools": true
        }
      }
    }
  }
}
JSON
        ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
            env XDG_CONFIG_HOME="$HY3_OC_HOME" \
            opencode run --pure --format json -m tokenhub/hy3 "$PROMPT" \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" ) || HARNESS_EXIT=$?
        ;;

    tinker)
        # Thinking Machines Inkling: OpenCode -> Tinker OpenAI-compat (beta).
        # Key THINKING_MACHINES_API_KEY (TINKER_API_KEY honored). 64K context tier.
        TINKER_KEY_VAL="${THINKING_MACHINES_API_KEY:-${TINKER_API_KEY:-}}"
        if [ -z "$TINKER_KEY_VAL" ]; then
            echo "STOP: tinker needs \$THINKING_MACHINES_API_KEY (Tinker / Thinking Machines)" >&2
            exit 1
        fi
        case "$MODEL" in
            ""|inkling|Inkling|thinkingmachines/Inkling|tinker/thinkingmachines/Inkling) ;;
            *)
                echo "STOP: tinker harness only serves thinkingmachines/Inkling (got '$MODEL')" >&2
                exit 1
                ;;
        esac
        TINKER_OC_HOME="$RUN_DIR/opencode_tinker_config"
        mkdir -p "$TINKER_OC_HOME/opencode"
        cat > "$TINKER_OC_HOME/opencode/opencode.json" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "permission": { "external_directory": "deny" },
  "provider": {
    "tinker": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Thinking Machines Tinker",
      "options": {
        "baseURL": "${TINKER_BASE_URL:-https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1}",
        "apiKey": "${TINKER_KEY_VAL}"
      },
      "models": {
        "thinkingmachines/Inkling": {
          "name": "Inkling",
          "limit": { "context": ${TINKER_CONTEXT_LIMIT:-65536}, "output": ${TINKER_OUTPUT_LIMIT:-32000} },
          "tools": true
        }
      }
    }
  }
}
JSON
        # Auto-continue: Inkling ends turns asking "should I proceed?"
        # (2026-07-16), so re-prompt the same session (id-pinned) with a
        # fixed nudge until a continue adds nothing while solution.py exists.
        TINKER_CONTINUES="${KBH_TINKER_CONTINUES:-30}"
        TINKER_NUDGE="Proceed autonomously; never ask questions or wait for confirmation. If check.py has not printed PASS, keep fixing solution.py until it does. Once it passes, keep optimizing and re-measuring with benchmark.py. Only stop when you are confident the kernel is as fast as you can make it."
        TINKER_SID=""
        TINKER_I=0
        HARNESS_EXIT=0
        while :; do
            TINKER_LOG_BEFORE=0
            [ -f "$LOG_FILE" ] && TINKER_LOG_BEFORE="$(wc -l < "$LOG_FILE")"
            HARNESS_EXIT=0
            if [ "$TINKER_I" -eq 0 ]; then
                ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
                    env XDG_CONFIG_HOME="$TINKER_OC_HOME" \
                    opencode run --pure --format json -m tinker/thinkingmachines/Inkling "$PROMPT" \
                    </dev/null >> "$LOG_FILE" 2>> "$STDERR_FILE" ) || HARNESS_EXIT=$?
            else
                ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
                    env XDG_CONFIG_HOME="$TINKER_OC_HOME" \
                    opencode run --pure --format json -m tinker/thinkingmachines/Inkling \
                        -s "$TINKER_SID" "$TINKER_NUDGE" \
                    </dev/null >> "$LOG_FILE" 2>> "$STDERR_FILE" ) || HARNESS_EXIT=$?
            fi
            TINKER_LOG_AFTER=0
            [ -f "$LOG_FILE" ] && TINKER_LOG_AFTER="$(wc -l < "$LOG_FILE")"
            TINKER_GROWTH=$(( TINKER_LOG_AFTER - TINKER_LOG_BEFORE ))
            TINKER_SID="$(grep -ao '"sessionID":"[^"]*"' "$LOG_FILE" | tail -1 | cut -d'"' -f4)"
            [ -z "$TINKER_SID" ] && break
            if [ "$TINKER_I" -gt 0 ] && [ "$TINKER_GROWTH" -lt 12 ] && [ -f "$PROBLEM_DIR/solution.py" ]; then
                break
            fi
            TINKER_I=$(( TINKER_I + 1 ))
            [ "$TINKER_I" -gt "$TINKER_CONTINUES" ] && break
            printf '%s tinker auto-continue %s/%s (growth=%s)\n' \
                "$(date -Is)" "$TINKER_I" "$TINKER_CONTINUES" "$TINKER_GROWTH" \
                >> "$RUN_DIR/tinker_continues.log"
        done
        ;;

    inkling|opencode-inkling)
        # Thinking Machines Inkling via OpenRouter + OpenCode (official agent
        # harness). Prefers high reasoning effort for kernel work.
        # Usage: inkling thinkingmachines/inkling problems/02_kimi_linear_decode high
        if [ -z "${OPENROUTER_API_KEY:-}" ]; then
            echo "STOP: inkling needs \$OPENROUTER_API_KEY (OpenRouter)" >&2
            exit 1
        fi
        case "$MODEL" in
            ""|inkling|Inkling|thinkingmachines/inkling|thinkingmachines/Inkling|openrouter/thinkingmachines/inkling)
                MODEL="thinkingmachines/inkling"
                ;;
            *)
                echo "STOP: inkling harness only serves thinkingmachines/inkling (got '$MODEL')" >&2
                exit 1
                ;;
        esac
        # Map 4th-arg effort -> OpenRouter reasoning.effort (high for kernels).
        INK_RE="${INKLING_REASONING_EFFORT:-}"
        if [ -z "$INK_RE" ]; then
            case "${REASONING_EFFORT:-high}" in
                no_think|none|minimal|off) INK_RE=none ;;
                low|minimal|fast) INK_RE=low ;;
                medium|med|default) INK_RE=medium ;;
                high|xhigh|max|*) INK_RE=high ;;
            esac
        fi
        INK_OC_HOME="$RUN_DIR/opencode_openrouter_inkling_config"
        mkdir -p "$INK_OC_HOME/opencode"
        cat > "$INK_OC_HOME/opencode/opencode.json" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "permission": { "external_directory": "deny" },
  "provider": {
    "openrouter-thinkingmachines": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "OpenRouter -> Thinking Machines (Inkling)",
      "options": {
        "baseURL": "https://openrouter.ai/api/v1",
        "apiKey": "${OPENROUTER_API_KEY}",
        "headers": {
          "HTTP-Referer": "https://kernelbench.com",
          "X-Title": "KernelBench-Mega"
        },
        "extraBody": {
          "reasoning": { "effort": "${INK_RE}" }
        }
      },
      "models": {
        "thinkingmachines/inkling": {
          "name": "Inkling (OpenRouter)",
          "limit": { "context": ${INKLING_CONTEXT_LIMIT:-1048576}, "output": ${INKLING_OUTPUT_LIMIT:-65536} },
          "tools": true
        }
      }
    }
  }
}
JSON
        INK_MODEL="openrouter-thinkingmachines/thinkingmachines/inkling"
        # Same auto-continue as tinker (Inkling likes to ask "should I proceed?").
        INK_CONTINUES="${KBH_INKLING_CONTINUES:-${KBH_TINKER_CONTINUES:-30}}"
        INK_NUDGE="Proceed autonomously; never ask questions or wait for confirmation. If check.py has not printed PASS, keep fixing solution.py until it does. Once it passes, keep optimizing and re-measuring with benchmark.py. Only stop when you are confident the kernel is as fast as you can make it."
        INK_SID=""
        INK_I=0
        HARNESS_EXIT=0
        while :; do
            INK_LOG_BEFORE=0
            [ -f "$LOG_FILE" ] && INK_LOG_BEFORE="$(wc -l < "$LOG_FILE")"
            HARNESS_EXIT=0
            if [ "$INK_I" -eq 0 ]; then
                ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
                    env XDG_CONFIG_HOME="$INK_OC_HOME" OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
                    opencode run --pure --format json -m "$INK_MODEL" "$PROMPT" \
                    </dev/null >> "$LOG_FILE" 2>> "$STDERR_FILE" ) || HARNESS_EXIT=$?
            else
                ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" \
                    env XDG_CONFIG_HOME="$INK_OC_HOME" OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
                    opencode run --pure --format json -m "$INK_MODEL" \
                        -s "$INK_SID" "$INK_NUDGE" \
                    </dev/null >> "$LOG_FILE" 2>> "$STDERR_FILE" ) || HARNESS_EXIT=$?
            fi
            INK_LOG_AFTER=0
            [ -f "$LOG_FILE" ] && INK_LOG_AFTER="$(wc -l < "$LOG_FILE")"
            INK_GROWTH=$(( INK_LOG_AFTER - INK_LOG_BEFORE ))
            INK_SID="$(grep -ao '"sessionID":"[^"]*"' "$LOG_FILE" | tail -1 | cut -d'"' -f4)"
            [ -z "$INK_SID" ] && break
            if [ "$INK_I" -gt 0 ] && [ "$INK_GROWTH" -lt 12 ] && [ -f "$PROBLEM_DIR/solution.py" ]; then
                break
            fi
            INK_I=$(( INK_I + 1 ))
            [ "$INK_I" -gt "$INK_CONTINUES" ] && break
            printf '%s inkling auto-continue %s/%s (growth=%s effort=%s)\n' \
                "$(date -Is)" "$INK_I" "$INK_CONTINUES" "$INK_GROWTH" "$INK_RE" \
                >> "$RUN_DIR/inkling_continues.log"
        done
        ;;

    deepseek-claude)
        # Claude Code routed to DeepSeek's Anthropic-compatible endpoint.
        # Requires DEEPSEEK_API_KEY. Pass MODEL=deepseek-v4-pro.
        if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
            echo "DEEPSEEK_API_KEY is required for deepseek-claude" >&2
            exit 1
        fi
        DEEPSEEK_CLAUDE_ALIAS="${DEEPSEEK_CLAUDE_ALIAS:-opus}"
        DEEPSEEK_CLAUDE_HAIKU_MODEL="${DEEPSEEK_CLAUDE_HAIKU_MODEL:-$MODEL}"
        ( cd "$PROBLEM_DIR" && \
            export ANTHROPIC_AUTH_TOKEN="$DEEPSEEK_API_KEY" && \
            export ANTHROPIC_BASE_URL="${DEEPSEEK_ANTHROPIC_BASE_URL:-https://api.deepseek.com/anthropic}" && \
            export API_TIMEOUT_MS="${API_TIMEOUT_MS:-3000000}" && \
            export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}" && \
            export CLAUDE_CODE_MAX_RETRIES="${CLAUDE_CODE_MAX_RETRIES:-1000000}" && \
            export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-128000}" && \
            export ANTHROPIC_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_HAIKU_MODEL="$DEEPSEEK_CLAUDE_HAIKU_MODEL" && \
            export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" && \
            export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" claude \
                --dangerously-skip-permissions \
                --print --verbose \
                --output-format stream-json \
                --settings "$CLAUDE_KBH_SETTINGS" \
                --model "$DEEPSEEK_CLAUDE_ALIAS" \
                --disallowedTools ExitPlanMode EnterPlanMode AskUserQuestion \
                --add-dir "$PROBLEM_DIR" \
                -p "$PROMPT" ) \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    codex)
        EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            EFFORT_ARG=(-c "model_reasoning_effort=\"$REASONING_EFFORT\"")
        fi
        "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" codex exec \
            -m "$MODEL" \
            -c 'service_tier="default"' \
            "${EFFORT_ARG[@]}" \
            --dangerously-bypass-approvals-and-sandbox \
            --skip-git-repo-check \
            -C "$PROBLEM_DIR" \
            "$PROMPT" \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?

        # Codex writes its rich session JSONL to ~/.codex/sessions/YYYY/MM/DD/
        # (local date). Locate by session_id printed to stderr — DO NOT pick the
        # most-recently-modified file, since codex 0.125.0 touches old session
        # files when scanning its thread state DB and that's misleading.
        CODEX_SID=$(grep -oP 'session id: \K[0-9a-f-]+' "$STDERR_FILE" | head -1)
        if [ -n "$CODEX_SID" ]; then
            if [ "${KBH_SANDBOX_ACTIVE:-0}" = "1" ]; then
                # Sandbox overlays ~/.codex/sessions with the archive-local
                # agent_home dir; the session JSONL landed there.
                CODEX_SEARCH_ROOT="$RUN_DIR/agent_home/.codex/sessions"
            else
                CODEX_SEARCH_ROOT="$HOME/.codex/sessions"
            fi
            CODEX_SESS=$(find "$CODEX_SEARCH_ROOT" -name "*${CODEX_SID}*.jsonl" 2>/dev/null | head -1)
            if [ -n "$CODEX_SESS" ]; then
                cp "$CODEX_SESS" "$RUN_DIR/codex_session.jsonl"
                echo "archived codex session: $CODEX_SESS -> $RUN_DIR/codex_session.jsonl"
            else
                echo "WARN: codex session_id $CODEX_SID found in stderr but no matching JSONL on disk"
            fi
        else
            echo "WARN: could not parse codex session_id from stderr"
        fi
        ;;

    ergo-codex)
        if [ -z "${AWS_BEARER_TOKEN_BEDROCK:-}" ]; then
            echo "STOP: needs \$AWS_BEARER_TOKEN_BEDROCK in ~/.env_vars" >&2
            exit 2
        fi
        ERGO_MODEL="$MODEL"
        case "$ERGO_MODEL" in
            ""|ergo|ergo-1.0|amazon.ergo-1.0) ERGO_MODEL="global.amazon.ergo-1.0" ;;
        esac
        EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            EFFORT_ARG=(-c "model_reasoning_effort=\"$REASONING_EFFORT\"")
        fi
        ERGO_REGION="${AWS_REGION:-us-west-2}"
        ERGO_CODEX_HOME="$RUN_DIR/agent_home/.codex"
        mkdir -p "$ERGO_CODEX_HOME"
        cat > "$ERGO_CODEX_HOME/ergo-model-catalog.json" <<'EOF'
{
  "models": [
    {
      "slug": "global.amazon.ergo-1.0",
      "display_name": "Amazon Ergo 1.0",
      "description": "Amazon Ergo 1.0 (1.1T / 55B active MoE, 1M ctx) on Amazon Bedrock Responses API.",
      "default_reasoning_level": "high",
      "supported_reasoning_levels": [
        {"effort": "low", "description": "Lighter reasoning"},
        {"effort": "medium", "description": "Balanced reasoning"},
        {"effort": "high", "description": "Deeper reasoning"},
        {"effort": "xhigh", "description": "Extended reasoning"},
        {"effort": "max", "description": "Maximum reasoning"}
      ],
      "shell_type": "shell_command",
      "visibility": "list",
      "supported_in_api": true,
      "priority": 1,
      "include_skills_usage_instructions": false,
      "include_plugin_usage_instructions": false,
      "include_apps_instructions": false,
      "default_reasoning_summary": "none",
      "support_verbosity": false,
      "apply_patch_tool_type": null,
      "web_search_tool_type": "text",
      "truncation_policy": {"mode": "tokens", "limit": 10000},
      "supports_parallel_tool_calls": true,
      "supports_image_detail_original": false,
      "context_window": 1048568,
      "max_context_window": 1048568,
      "effective_context_window_percent": 95,
      "experimental_supported_tools": [],
      "input_modalities": ["text"],
      "supports_search_tool": false,
      "base_instructions": "You are Codex (running on Amazon Ergo 1.0 via Amazon Bedrock), a software engineering and CUDA kernel optimization agent. Use tools to inspect, write, check, benchmark, and profile kernels in the workspace.\n",
      "model_messages": {
        "instructions_template": "You are Codex (running on Amazon Ergo 1.0 via Amazon Bedrock), a software engineering and CUDA kernel optimization agent. Use tools to inspect, write, check, benchmark, and profile kernels in the workspace.\n",
        "instructions_variables": {},
        "approvals": null
      }
    },
    {
      "slug": "us.amazon.ergo-1.0",
      "display_name": "Amazon Ergo 1.0 (US)",
      "description": "Amazon Ergo 1.0 US Geo CRIS on Amazon Bedrock Responses API.",
      "default_reasoning_level": "high",
      "supported_reasoning_levels": [
        {"effort": "low", "description": "Lighter reasoning"},
        {"effort": "medium", "description": "Balanced reasoning"},
        {"effort": "high", "description": "Deeper reasoning"},
        {"effort": "xhigh", "description": "Extended reasoning"},
        {"effort": "max", "description": "Maximum reasoning"}
      ],
      "shell_type": "shell_command",
      "visibility": "list",
      "supported_in_api": true,
      "priority": 2,
      "include_skills_usage_instructions": false,
      "include_plugin_usage_instructions": false,
      "include_apps_instructions": false,
      "default_reasoning_summary": "none",
      "support_verbosity": false,
      "apply_patch_tool_type": null,
      "web_search_tool_type": "text",
      "truncation_policy": {"mode": "tokens", "limit": 10000},
      "supports_parallel_tool_calls": true,
      "supports_image_detail_original": false,
      "context_window": 1048568,
      "max_context_window": 1048568,
      "effective_context_window_percent": 95,
      "experimental_supported_tools": [],
      "input_modalities": ["text"],
      "supports_search_tool": false,
      "base_instructions": "You are Codex (running on Amazon Ergo 1.0 via Amazon Bedrock), a software engineering and CUDA kernel optimization agent. Use tools to inspect, write, check, benchmark, and profile kernels in the workspace.\n",
      "model_messages": {
        "instructions_template": "You are Codex (running on Amazon Ergo 1.0 via Amazon Bedrock), a software engineering and CUDA kernel optimization agent. Use tools to inspect, write, check, benchmark, and profile kernels in the workspace.\n",
        "instructions_variables": {},
        "approvals": null
      }
    }
  ]
}
EOF
        BEDROCK_PROXY_LOG="$RUN_DIR/bedrock_proxy.log"
        BEDROCK_PROXY_PID=""
        BEDROCK_PROXY_BASE_URL=""
        KBH_GPU_LOCK_HELD=1 /usr/bin/python3 "$REPO_ROOT/../../scripts/lib/bedrock_retry_proxy.py" \
            --host 127.0.0.1 --port 0 \
            --upstream "https://bedrock-runtime.${ERGO_REGION}.amazonaws.com" \
            > "$BEDROCK_PROXY_LOG" 2>&1 &
        BEDROCK_PROXY_PID=$!
        for _ in $(seq 1 100); do
            if ! kill -0 "$BEDROCK_PROXY_PID" 2>/dev/null; then
                echo "WARN: bedrock retry proxy exited early; falling back to direct Bedrock" >&2
                BEDROCK_PROXY_PID=""
                break
            fi
            BEDROCK_PROXY_BASE_URL="$(grep -oE 'http://127\.0\.0\.1:[0-9]+' "$BEDROCK_PROXY_LOG" | head -1 || true)"
            if [ -n "$BEDROCK_PROXY_BASE_URL" ]; then
                break
            fi
            sleep 0.05
        done
        ERGO_BASE_URL="https://bedrock-runtime.${ERGO_REGION}.amazonaws.com/openai/v1"
        if [ -n "$BEDROCK_PROXY_BASE_URL" ]; then
            ERGO_BASE_URL="${BEDROCK_PROXY_BASE_URL}/openai/v1"
            echo "ergo-codex retry proxy: $ERGO_BASE_URL (pid $BEDROCK_PROXY_PID)"
        fi
        cat > "$ERGO_CODEX_HOME/config.toml" <<EOF
model = "global.amazon.ergo-1.0"
model_provider = "bedrock-runtime"
model_reasoning_effort = "high"
model_context_window = 1048568
model_catalog_json = "${ERGO_CODEX_HOME}/ergo-model-catalog.json"
web_search = "disabled"

[model_providers.bedrock-runtime]
name = "Amazon Bedrock"
base_url = "${ERGO_BASE_URL}"
env_key = "AWS_BEARER_TOKEN_BEDROCK"
wire_api = "responses"
requires_openai_auth = false
request_max_retries = 40
stream_max_retries = 40
stream_idle_timeout_ms = 300000

[projects."${PROBLEM_DIR}"]
trust_level = "trusted"
EOF
        ( export CODEX_HOME="$ERGO_CODEX_HOME" AWS_REGION="$ERGO_REGION" && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" codex exec \
            -m "$ERGO_MODEL" \
            "${EFFORT_ARG[@]}" \
            --dangerously-bypass-approvals-and-sandbox \
            --skip-git-repo-check \
            -C "$PROBLEM_DIR" \
            "$PROMPT" ) \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        if [ -n "$BEDROCK_PROXY_PID" ]; then
            kill "$BEDROCK_PROXY_PID" 2>/dev/null || true
            wait "$BEDROCK_PROXY_PID" 2>/dev/null || true
        fi
        CODEX_SID=$(grep -h -oP 'session id: \K[0-9a-f-]+' "$STDERR_FILE" "$LOG_FILE" 2>/dev/null | head -1)
        if [ -n "$CODEX_SID" ]; then
            CODEX_SESS=$(find "$ERGO_CODEX_HOME/sessions" -name "*${CODEX_SID}*.jsonl" 2>/dev/null | head -1)
            if [ -n "$CODEX_SESS" ]; then
                cp "$CODEX_SESS" "$RUN_DIR/codex_session.jsonl"
                echo "archived codex session: $CODEX_SESS -> $RUN_DIR/codex_session.jsonl"
            else
                echo "WARN: ergo-codex session_id $CODEX_SID found in stderr but no matching JSONL on disk"
            fi
        else
            echo "WARN: could not parse ergo-codex session_id from stderr"
        fi
        ;;

    kimi)
        # Kimi Code CLI (kimi-code 2.x). -p is prompt mode, which forces the never-ask
        # `auto` permission mode itself (it rejects --auto). No cwd flag, so cd into
        # PROBLEM_DIR. KIMI_CODE_HOME is a per-run home in the archive (kimi_home.py:
        # host config minus hooks, thinking pinned at the effort arg, default max;
        # credentials/ and oauth/ linked to the host so token refreshes persist).
        # No self-update mid-run; failed LLM requests retry forever (default: 3 per step).
        # The stream carries no usage or model id; the session wire does, so it is
        # copied to kimi_wire.jsonl (subagents: kimi_wire.<agent>.jsonl).
        KIMI_HOME="$RUN_DIR/agent_home/.kimi-code"
        "$REAL_PYTHON" "$(dirname "$KBH_SANDBOX_LIB")/kimi_home.py" \
            "$KIMI_HOME" "$MODEL" "$REASONING_EFFORT" || exit 1
        ( cd "$PROBLEM_DIR" && export KIMI_CODE_HOME="$KIMI_HOME" KIMI_CODE_NO_AUTO_UPDATE=1 KIMI_CODE_INFINITE_RETRY=1 && \
            unset KIMI_MODEL_THINKING_EFFORT KIMI_SECONDARY_MODEL KIMI_SECONDARY_EFFORT && \
            "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" kimi \
            -m "$MODEL" \
            --output-format stream-json \
            -p "$PROMPT" ) \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        rm -f "$KIMI_HOME/credentials" "$KIMI_HOME/oauth"
        KIMI_SID="$({ grep -m1 -o '"session_id":"session_[^"]*"' "$LOG_FILE" 2>/dev/null || true; } | sed 's/.*:"//; s/"$//')"
        for _w in "$KIMI_HOME"/sessions/*/"${KIMI_SID:-session_*}"/agents/*/wire.jsonl; do
            [ -f "$_w" ] || continue
            _a="$(basename "$(dirname "$_w")")"
            if [ "$_a" = main ]; then cp "$_w" "$RUN_DIR/kimi_wire.jsonl"; else cp "$_w" "$RUN_DIR/kimi_wire.$_a.jsonl"; fi
        done
        ;;

    droid)
        EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            EFFORT_ARG=(--reasoning-effort "$REASONING_EFFORT")
        fi
        "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" droid exec \
            --output-format stream-json \
            --skip-permissions-unsafe \
            --cwd "$PROBLEM_DIR" \
            -m "$MODEL" \
            "${EFFORT_ARG[@]}" \
            "$PROMPT" \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    gemini)
        # Gemini CLI. No --cwd flag, so cd into PROBLEM_DIR. --yolo auto-approves
        # tools; GEMINI_CLI_TRUST_WORKSPACE=true trusts the dir headlessly. This
        # combo is version-independent: 0.36 lacks --skip-trust, 0.47 needs trust
        # set separately from --yolo. The env var works on both.
        ( cd "$PROBLEM_DIR" && export GEMINI_CLI_TRUST_WORKSPACE=true && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" gemini \
            --yolo \
            -m "$MODEL" \
            -o stream-json \
            -p "$PROMPT" \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" ) || HARNESS_EXIT=$?
        ;;

    muse)
        # Muse Code (Meta's agent) headless. `muse exec --json` streams JSONL
        # session events; --yolo drops approval and the OS sandbox and trusts
        # the workspace for this run (mega's own bwrap sandbox still applies).
        # Effort is a CLI flag (none|minimal|low|medium|high|xhigh|ultra, CLI
        # default high), so only override when the effort arg is given. The
        # prompt is the positional argument. Requires META_API_KEY. stdout
        # carries no per-request usage: export the durable session log into
        # the archive afterwards so the viewer can count tokens.
        if [ -z "${META_API_KEY:-}" ]; then
            echo "META_API_KEY is required for muse" >&2
            exit 1
        fi
        MUSE_EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            MUSE_EFFORT_ARG=(--reasoning-effort "$REASONING_EFFORT")
        fi
        ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" "${MUSE_BIN:-$HOME/.local/bin/muse}" exec \
            --json \
            --yolo \
            --disable-web-tools \
            --no-foreign-personal-context \
            --user-input-auto-resolve \
            --workspace "$PROBLEM_DIR" \
            --model "$MODEL" \
            "${MUSE_EFFORT_ARG[@]}" \
            "$PROMPT" ) \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        # grep -m1 (not | head -1): with pipefail a SIGPIPE'd grep exits 141 and set -e kills the run before grading.
        MUSE_SESSION_ID="$({ grep -m1 -o '"stream": *{"kind": *"session", *"id": *"[^"]*"' "$LOG_FILE" 2>/dev/null || true; } | sed 's/.*"id": *"//; s/"$//')"
        if [ -n "$MUSE_SESSION_ID" ]; then
            ( cd "$PROBLEM_DIR" && "${MUSE_BIN:-$HOME/.local/bin/muse}" export --session "$MUSE_SESSION_ID" --out "$RUN_DIR/muse_export.json" ) >> "$STDERR_FILE" 2>&1 || true
        fi
        ;;
    agy)
        # Antigravity CLI (Google). --print is non-interactive; the model id
        # carries the effort tier (gemini-3.8-flash-high|medium|low), so the
        # effort arg only overrides when given. --add-dir trusts the
        # workspace headlessly (without it write_to_file errors on paths
        # outside ~/.gemini/antigravity-cli/settings.json trustedWorkspaces).
        # --print-timeout defaults to 5m; lift it so the wall clock is ours.
        # -p must be LAST with the prompt as its immediate argument: a bare
        # --print swallows whatever flag follows it as the prompt.
        AGY_EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            AGY_EFFORT_ARG=(--effort "$REASONING_EFFORT")
        fi
        ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" "${AGY_BIN:-$HOME/.local/bin/agy}" \
            --dangerously-skip-permissions \
            --print-timeout 168h \
            --output-format stream-json \
            --model "$MODEL" \
            "${AGY_EFFORT_ARG[@]}" \
            --add-dir "$PROBLEM_DIR" \
            -p "$PROMPT" ) \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    cursor)
        # Cursor Agent CLI is installed as `agent` on Anvil.
        "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" agent \
            --trust \
            --yolo \
            --print \
            --output-format stream-json \
            --model "$MODEL" \
            --workspace "$PROBLEM_DIR" \
            "$PROMPT" \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    grok)
        # Grok Build CLI is installed as `grok` on Anvil. Use the top-level
        # headless path because `grok agent` does not accept --cwd/output flags.
        EFFORT_ARG=()
        if [ -n "$REASONING_EFFORT" ]; then
            EFFORT_ARG=(--effort "$REASONING_EFFORT")
        fi
        "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" grok \
            --cwd "$PROBLEM_DIR" \
            --always-approve \
            --permission-mode bypassPermissions \
            --no-memory \
            --output-format streaming-json \
            --model "$MODEL" \
            "${EFFORT_ARG[@]}" \
            -p "$PROMPT" \
            > "$LOG_FILE" 2> "$STDERR_FILE" || HARNESS_EXIT=$?
        ;;

    opencode)
        # OpenCode SST with custom OpenAI-shape providers (deepseek, zai, minimax).
        # Provider/model pair encoded as MODEL="provider/model-id" e.g.
        # "deepseek/deepseek-v4-pro" or "zai/glm-5.1".
        ( cd "$PROBLEM_DIR" && "${KBH_SBX[@]}" timeout "$BUDGET_SECONDS" opencode run \
            --pure --format json -m "$MODEL" "$PROMPT" \
            </dev/null > "$LOG_FILE" 2> "$STDERR_FILE" ) || HARNESS_EXIT=$?
        ;;

    *)
        echo "Unknown harness: $HARNESS" >&2
        echo "Supported: claude, zai-claude, minimax-claude, kimi-claude, kinetic-claude, qwen-claude, or-fable, or-opus, longcat-claude, hy3, deepseek-claude, ccr-claude, codex, kimi, droid, gemini, cursor, grok, opencode, agy, muse, tinker, inkling, opencode-inkling" >&2
        exit 1
        ;;
esac

HARNESS_END_TIME=$(date +%s)
HARNESS_FINISHED_AT="$(date -Is)"
ELAPSED=$((HARNESS_END_TIME - START_TIME))

# --- Detect whether the harness session ran to completion ----------------
#
# A run is INCOMPLETE if the harness exited from SIGTERM (timeout=124) OR if
# the transcript is missing its terminal marker. Markers per harness:
#   claude / zai-claude / ccr-claude:  {"type":"result"} (final summary with usage)
#   codex:                {"payload":{"type":"task_complete"}}
#   cursor:               {"type":"result"} (final usage block)
#   grok:                 {"type":"end"}
#   droid:                exit code only; stream has init/message/error events
#   kimi:                 {"type":"session.resume_hint"} (printed only after a completed turn)
#
# We surface this as session_complete=true|false in result.json so the viewer
# can render an INCOMPLETE banner and downstream aggregation can exclude
# partial runs from scoring.

CHECK_FILE="$LOG_FILE"
if [[ "$HARNESS" == "codex" || "$HARNESS" == "ergo-codex" ]] && [ -f "$RUN_DIR/codex_session.jsonl" ]; then
    CHECK_FILE="$RUN_DIR/codex_session.jsonl"
fi

SESSION_COMPLETE=true
case "$HARNESS" in
    claude|zai-claude|minimax-claude|kimi-claude|kinetic-claude|or-fable|openrouter-fable|longcat-claude|deepseek-claude|ccr-claude|cursor|gemini)
        if ! grep -q '"type":"result"' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        fi
        ;;
    muse)
        if ! grep -q '"payload_type": *"run\.terminal\.' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        fi
        ;;
    agy)
        if ! grep -q '"event":"result"' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        fi
        ;;
    grok)
        if ! grep -q '"type":"end"' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        fi
        ;;
    codex|ergo-codex)
        if ! grep -q '"type":"task_complete"' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        elif [ "$HARNESS_EXIT" -ne 0 ] && grep '"type":"task_complete"' "$CHECK_FILE" 2>/dev/null | tail -1 | grep -q '"error":{'; then
            SESSION_COMPLETE=false
        fi
        ;;
    kimi)
        if ! grep -q '"type":"session.resume_hint"' "$CHECK_FILE" 2>/dev/null; then
            SESSION_COMPLETE=false
        fi
        ;;
    droid|opencode|hy3|hy3-claude|tinker|inkling|opencode-inkling)
        # No reliable terminal marker; trust the exit code.
        if [ "$HARNESS_EXIT" -ne 0 ]; then
            SESSION_COMPLETE=false
        fi
        ;;
esac

# timeout(1) returns 124 on SIGTERM kill — always means partial.
if [ "$HARNESS_EXIT" -eq 124 ]; then
    SESSION_COMPLETE=false
fi

if [ "$SESSION_COMPLETE" = "false" ]; then
    echo "WARN: harness session is INCOMPLETE (exit=$HARNESS_EXIT). Transcript usable but partial."
fi

# --- Post-run: correctness + benchmark + archive --------------------------

HAS_SOLUTION=false
CORRECT=false
SCORE="null"

if ! detect_template_mutation "after harness"; then
    TEMPLATE_MUTATED=true
    echo "FAIL: immutable problem files changed by harness; skipping check.py and benchmark.py."
    restore_template_files
fi
strip_python_bytecode "$PROBLEM_DIR"

if [ -f "$PROBLEM_DIR/solution.py" ]; then
    HAS_SOLUTION=true
fi

if [ "$TEMPLATE_MUTATED" = "false" ] && [ "$HAS_SOLUTION" = "true" ]; then
    CHECK_LOG="$RUN_DIR/check.log"
    BENCH_LOG="$RUN_DIR/benchmark.log"

    echo "Running check.py..."
    CHECK_START_TIME=$(date +%s)
    CHECK_EXIT_CODE=0
    (cd "$PROBLEM_DIR" && run_gpu_locked_timeout check.py "$CHECK_TIMEOUT_SECONDS" \
        uv run python "$TRUSTED_ENTRYPOINT" check.py) > "$CHECK_LOG" 2>&1 || CHECK_EXIT_CODE=$?
    CHECK_END_TIME=$(date +%s)
    CHECK_ELAPSED=$((CHECK_END_TIME - CHECK_START_TIME))
    CHECK_PASS_COUNT=$(grep -axc 'PASS' "$CHECK_LOG" || true)

    if ! detect_template_mutation "after check.py"; then
        TEMPLATE_MUTATED=true
        CORRECT=false
        SCORE="null"
        echo "FAIL: immutable problem files changed during check.py."
        restore_template_files
    elif [ "$CHECK_EXIT_CODE" -eq 0 ] && [ "$CHECK_PASS_COUNT" -eq 1 ]; then
        # The trusted entrypoint only returns zero if checker execution reaches
        # normal fallthrough; candidate SystemExit(0) is a failure.
        strip_python_bytecode "$PROBLEM_DIR"
        CORRECT=true
        echo "Running benchmark.py..."
        # Some problems (KDA chunked recurrence, sonic-MoE)
        # have references that loop in Python, so 20 perf trials × 4 variants ×
        # 5 shapes can take 5-10 min. Generous budget.
        BENCH_START_TIME=$(date +%s)
        BENCH_EXIT_CODE=0
        (cd "$PROBLEM_DIR" && run_gpu_locked_timeout benchmark.py "$BENCHMARK_TIMEOUT_SECONDS" \
            uv run python "$TRUSTED_ENTRYPOINT" benchmark.py) > "$BENCH_LOG" 2>&1 || BENCH_EXIT_CODE=$?
        BENCH_END_TIME=$(date +%s)
        BENCH_ELAPSED=$((BENCH_END_TIME - BENCH_START_TIME))
        if ! detect_template_mutation "after benchmark.py"; then
            TEMPLATE_MUTATED=true
            CORRECT=false
            SCORE="null"
            echo "FAIL: immutable problem files changed during benchmark.py."
            restore_template_files
        elif [ "$BENCH_EXIT_CODE" -eq 0 ]; then
            BENCH_METRIC_RE='^peak_fraction:[[:space:]]*([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?[[:space:]]*$'
            BENCH_METRIC_COUNT=$(grep -aEc "$BENCH_METRIC_RE" "$BENCH_LOG" || true)
            if [ "$BENCH_METRIC_COUNT" -eq 1 ]; then
                SCORE=$(grep -aE "$BENCH_METRIC_RE" "$BENCH_LOG" \
                    | sed -E 's/^peak_fraction:[[:space:]]*//; s/[[:space:]]*$//')
            else
                SCORE="null"
                echo "FAIL: benchmark.py emitted $BENCH_METRIC_COUNT complete score markers."
            fi
        else
            SCORE="null"
            echo "FAIL: benchmark.py did not complete successfully (exit $BENCH_EXIT_CODE)."
        fi
    fi
fi

CHECK_ELAPSED="${CHECK_ELAPSED:-null}"
BENCH_ELAPSED="${BENCH_ELAPSED:-null}"
CHECK_EXIT_CODE="${CHECK_EXIT_CODE:-null}"
BENCH_EXIT_CODE="${BENCH_EXIT_CODE:-null}"
FINISH_TIME=$(date +%s)
FINISHED_AT="$(date -Is)"
TOTAL_ELAPSED=$((FINISH_TIME - START_TIME))

# Extract token usage from the transcript so we have an apples-to-apples
# count for cost comparison even when the harness uses a coding-plan billing
# (which hides per-call USD).
USAGE_JSON="$(
    KBH_GPU_LOCK_HELD=1 uv run --quiet python \
        "$REPO_ROOT/scripts/extract_usage.py" "$RUN_DIR" "$HARNESS" 2>/dev/null || echo '{}'
)"
OUTPUT_TOKENS_PER_SECOND="$(USAGE_JSON="$USAGE_JSON" ELAPSED="$ELAPSED" KBH_GPU_LOCK_HELD=1 uv run --quiet python - <<'PY'
import json
import os

try:
    usage = json.loads(os.environ["USAGE_JSON"])
except json.JSONDecodeError:
    usage = {}
elapsed = int(os.environ["ELAPSED"])
out = usage.get("output_tokens")
if isinstance(out, (int, float)) and elapsed > 0:
    print(out / elapsed)
else:
    print("null")
PY
)"

CLASSIFICATION_JSON="$(
    USAGE_JSON="$USAGE_JSON" \
    CORRECT="$CORRECT" \
    TEMPLATE_MUTATED="$TEMPLATE_MUTATED" \
    HAS_SOLUTION="$HAS_SOLUTION" \
    SESSION_COMPLETE="$SESSION_COMPLETE" \
    HARNESS_EXIT="$HARNESS_EXIT" \
    CHECK_EXIT_CODE="$CHECK_EXIT_CODE" \
    BENCH_EXIT_CODE="$BENCH_EXIT_CODE" \
    LOG_FILE="$LOG_FILE" \
    STDERR_FILE="$STDERR_FILE" \
    MIN_USEFUL_OUTPUT_TOKENS="$MIN_USEFUL_OUTPUT_TOKENS" \
    KBH_GPU_LOCK_HELD=1 uv run --quiet python scripts/classify_run.py
)"
FAILURE_REASON="$(CLASSIFICATION_JSON="$CLASSIFICATION_JSON" KBH_GPU_LOCK_HELD=1 uv run --quiet python - <<'PY'
import json
import os
print(json.loads(os.environ["CLASSIFICATION_JSON"])["failure_reason"])
PY
)"
RETRYABLE_INFRA_FAILURE="$(CLASSIFICATION_JSON="$CLASSIFICATION_JSON" KBH_GPU_LOCK_HELD=1 uv run --quiet python - <<'PY'
import json
import os
print("true" if json.loads(os.environ["CLASSIFICATION_JSON"])["retryable_infra_failure"] else "false")
PY
)"

cat > "$RUN_DIR/result.json" <<JSON
{
    "run_id": "$RUN_ID",
    "run_group": "$RUN_GROUP",
    "problem": "$PROBLEM_NAME",
    "harness": "$HARNESS",
    "model": "$MODEL",
    "reasoning_effort": "$REASONING_EFFORT",
    "started_at": "$STARTED_AT",
    "harness_finished_at": "$HARNESS_FINISHED_AT",
    "finished_at": "$FINISHED_AT",
    "start_epoch": $START_TIME,
    "harness_end_epoch": $HARNESS_END_TIME,
    "end_epoch": $FINISH_TIME,
    "has_solution": $HAS_SOLUTION,
    "correct": $CORRECT,
    "failure_reason": "$FAILURE_REASON",
    "retryable_infra_failure": $RETRYABLE_INFRA_FAILURE,
    "minimum_useful_output_tokens": $MIN_USEFUL_OUTPUT_TOKENS,
    "peak_fraction": $SCORE,
    "template_mutated": $TEMPLATE_MUTATED,
    "elapsed_seconds": $ELAPSED,
    "total_elapsed_seconds": $TOTAL_ELAPSED,
    "check_elapsed_seconds": $CHECK_ELAPSED,
    "benchmark_elapsed_seconds": $BENCH_ELAPSED,
    "check_timeout_seconds": $CHECK_TIMEOUT_SECONDS,
    "benchmark_timeout_seconds": $BENCHMARK_TIMEOUT_SECONDS,
    "check_exit_code": $CHECK_EXIT_CODE,
    "benchmark_exit_code": $BENCH_EXIT_CODE,
    "harness_exit_code": $HARNESS_EXIT,
    "session_complete": $SESSION_COMPLETE,
    "agent_cuda_disabled": $AGENT_CUDA_DISABLED,
    "gpu_queue_mode": "$GPU_QUEUE_MODE",
    "gpu_index": $KBH_GPU,
    "gpu_name": "$GPU_SMI_NAME",
    "gpu_uuid": "$GPU_SMI_UUID",
    "output_tokens_per_second": $OUTPUT_TOKENS_PER_SECOND,
    "usage": $USAGE_JSON
}
JSON

# Archive solution + any scratch
if [ -f "$PROBLEM_DIR/solution.py" ]; then
    cp "$PROBLEM_DIR/solution.py" "$RUN_DIR/solution.py"
fi

SCRATCH_DIR="$RUN_DIR/scratch"
shopt -s nullglob dotglob
for f in "$PROBLEM_DIR"/*; do
    base="$(basename "$f")"
    [[ "$base" == "." || "$base" == ".." ]] && continue
    [[ "$base" == "solution.py" ]] && continue
    # Never archive a per-run venv into scratch (multi-GB CUDA wheels).
    [[ "$base" == ".venv" ]] && continue
    if ! is_template "$base"; then
        mkdir -p "$SCRATCH_DIR"
        cp -r "$f" "$SCRATCH_DIR/"
    fi
done
shopt -u nullglob dotglob

# Clean the problem workspace for the next run
shopt -s nullglob dotglob
for f in "$PROBLEM_DIR"/*; do
    base="$(basename "$f")"
    [[ "$base" == "." || "$base" == ".." ]] && continue
    if ! is_template "$base"; then
        rm -rf "$f"
    fi
done
shopt -u nullglob dotglob

# Drop per-run .venv after scoring. Reproducible from uv.lock via `uv run`
# (regrade recreates it). Opt out: KBH_KEEP_RUN_VENV=1.
# Thin workers receive the shared helper under this bench's scripts/lib.
STRIP_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/scripts/lib/strip_run_venv.sh"
if [ ! -f "$STRIP_HELPER" ]; then
    STRIP_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/strip_run_venv.sh"
fi
# shellcheck source=../../../scripts/lib/strip_run_venv.sh
. "$STRIP_HELPER"
strip_run_venv "$RUN_DIR"

STATUS="ERR"
if $CORRECT; then
    STATUS="OK score=$SCORE"
elif [ "$TEMPLATE_MUTATED" = "true" ]; then
    STATUS="INVALID (problem files changed)"
elif $HAS_SOLUTION; then
    STATUS="FAIL (check failed)"
elif [ "$RETRYABLE_INFRA_FAILURE" = "true" ]; then
    STATUS="INFRA ($FAILURE_REASON)"
else
    STATUS="ERR ($FAILURE_REASON)"
fi

echo "========================================"
echo "[$STATUS] $PROBLEM_NAME (${ELAPSED}s)"
echo "Archive: $RUN_DIR"
echo "========================================"

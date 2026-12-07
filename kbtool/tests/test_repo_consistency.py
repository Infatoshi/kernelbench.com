"""Repo-wide consistency guards.

These tests exist because every failure mode they check has already happened
in this repo (see benchmarks/*/DEVLOG.md):
- forked copies of shared bench code silently diverging (mega's stale roofline
  table shipped 2.5x-wrong peaks for six weeks),
- shell entry points breaking with zero test signal (lambda_worker.sh ssh_base
  dropped its command args and every `kb lambda run` was a no-op),
- docs drifting from code (91 env vars and 15 harnesses were undocumented,
  AGENTS.md carried a flag removed from the harness).

Run via: uv run --project kbtool pytest kbtool/tests/
"""

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCHES = ("cuda", "hard", "mini", "mega")
AGENTS_FILES = (
    "AGENTS.md",
    "kbtool/AGENTS.md",
    "benchmarks/hard/AGENTS.md",
    "benchmarks/cuda/AGENTS.md",
    "benchmarks/mega/AGENTS.md",
    "benchmarks/mini/AGENTS.md",
    "benchmarks/multi/AGENTS.md",
    "media/AGENTS.md",
    "app/AGENTS.md",
)

# Files that are SUPPOSED to be byte-identical across the single-GPU benches.
# If you diverge one on purpose, either sync it back or remove it here with a
# DEVLOG entry recording the deliberate fork.
SHARED_IDENTICAL = [
    "scripts/extract_usage.py",
    "src/eval/correctness.py",
    "src/eval/timing.py",
    "src/eval/roofline.py",
    "src/eval/shapes.py",
    "src/hardware/__init__.py",
    "src/hardware/rtx_pro_6000.py",
    "src/hardware/h100.py",
    "src/hardware/h100_sxm.py",
    "src/hardware/b200.py",
    "src/hardware/m4_max.py",
    "src/hardware/identify.py",
]


def _read(bench: str, rel: str) -> bytes:
    return (REPO / "benchmarks" / bench / rel).read_bytes()


def test_shared_bench_files_are_identical():
    drifted = []
    for rel in SHARED_IDENTICAL:
        ref_path = REPO / "benchmarks/cuda" / rel
        assert ref_path.exists(), f"reference file missing: {ref_path}"
        ref = ref_path.read_bytes()
        for bench in BENCHES[1:]:
            p = REPO / "benchmarks" / bench / rel
            if not p.exists():
                continue  # bench legitimately lacks the component (e.g. mega/kbh)
            if p.read_bytes() != ref:
                drifted.append(f"{bench}/{rel}")
    assert not drifted, (
        "shared bench files drifted from cuda's copy (sync them or record a "
        f"deliberate fork in DEVLOG and remove from SHARED_IDENTICAL): {drifted}"
    )


def test_all_shell_scripts_parse():
    scripts = sorted(
        list((REPO / "scripts").glob("*.sh"))
        + [
            p
            for b in (*BENCHES, "multi")
            for p in (REPO / "benchmarks" / b / "scripts").glob("*.sh")
        ]
    )
    assert scripts, "no shell scripts found — path bug in the test"
    bad = []
    for sc in scripts:
        r = subprocess.run(["bash", "-n", str(sc)], capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{sc.relative_to(REPO)}: {r.stderr.strip()[:200]}")
    assert not bad, f"shell syntax errors: {bad}"


def _harness_case_labels() -> set[str]:
    labels: set[str] = set()
    # hard/cuda/mini dispatch from the shared runner; mega and multi keep forks.
    runners = [
        REPO / "scripts/lib/run_harness.sh",
        REPO / "benchmarks/mega/scripts/run_hard.sh",
        REPO / "benchmarks/multi/scripts/run_agent.sh",
    ]
    # PATH-wrapper / plumbing case labels that are not harnesses.
    not_harnesses = {"uv", "python", "python3", "nvidia-smi", "ncu", "nsys", "nvcc"}
    for rn in runners:
        text = rn.read_text()
        for m in re.finditer(r"^\s{4}([a-z0-9_|\- ]+)\)$", text, re.M):
            for label in m.group(1).split("|"):
                label = label.strip()
                if label and label not in not_harnesses and "*" not in label:
                    labels.add(label)
    return labels


def test_harness_doc_covers_all_case_labels():
    doc = (REPO / "kbtool/AGENTS.md").read_text()
    missing = sorted(h for h in _harness_case_labels() if f"`{h}`" not in doc)
    assert not missing, f"harness branches with no kbtool/AGENTS.md row: {missing}"


def test_env_doc_covers_all_read_vars():
    var_re = re.compile(r"KB(?:H|M|MINI)?_[A-Z][A-Z0-9_]*")
    roots = [REPO / "scripts", REPO / "kbtool/kb"]
    for b in (*BENCHES, "multi"):
        roots += [REPO / "benchmarks" / b / "scripts", REPO / "benchmarks" / b / "src"]
    found: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix not in (".sh", ".py") or not p.is_file():
                continue
            found |= set(var_re.findall(p.read_text(errors="ignore")))
    # Every AGENTS.md together must name every variable (each one documents its
    # own prefix and lists its deliberately-excluded scan artifacts).
    doc = "\n".join((REPO / rel).read_text() for rel in AGENTS_FILES)
    missing = sorted(v for v in found if f"`{v}`" not in doc)
    assert not missing, (
        f"env vars read by code but absent from every AGENTS.md: {missing}"
    )


def test_lambda_worker_ssh_forwards_command():
    """ssh_base dropped "$@" once and every remote command silently no-opped."""
    text = (REPO / "scripts/lambda_worker.sh").read_text()
    m = re.search(r"ssh_base\(\) \{.*?\n\}", text, re.S)
    assert m, "ssh_base() not found"
    assert '"$@"' in m.group(0), "ssh_base() no longer forwards its command args"


def test_teardown_scripts_cannot_false_succeed():
    """A failed provider listing must never be reported as a completed teardown."""
    brev = (REPO / "scripts/brev_teardown.sh").read_text()
    assert "cannot confirm state" in brev, "brev_teardown lost its failed-listing guard"
    lam = (REPO / "scripts/lambda_worker.sh").read_text()
    assert "curl -sSf" in lam, "lambda api() no longer fails on HTTP errors"
    assert 'if LISTING="$(api GET /instances)"' in lam, (
        "lambda down poll no longer distinguishes a failed listing from a gone instance"
    )


def test_gpu_lock_bounded_retry_everywhere():
    """The unbounded `flock -x 9` deadlock cost 71 min of an Opus 5 sweep; the
    bounded-retry fix must exist in the shared single-GPU runner."""
    text = (REPO / "scripts/lib/run_harness.sh").read_text()
    assert "until flock -x -w 5 9; do" in text, (
        "bounded flock retry missing from shared runner"
    )


def test_or_proxy_launch_bypasses_gpu_lock_wrapper():
    """The or-provider proxy is a CPU-only daemon; launched via the $RUN_DIR/bin
    python3 wrapper it inherits the flock fd and holds outputs/gpu.lock for its
    whole life, starving every later run (2026-08-01)."""
    text = (REPO / "scripts/lib/run_harness.sh").read_text()
    m = re.search(r"\n\s*OR_PROXY_UPSTREAM=[^\n]*", text)
    assert m, "or-provider proxy launch line not found"
    assert '"$OR_PROXY_PYTHON"' in m.group(0), (
        "proxy launch must use the wrapper-bypassing $OR_PROXY_PYTHON, not bare python3"
    )


def test_bench_wrappers_are_thin_and_use_shared_runner():
    """hard/cuda/mini run_hard.sh are identity-pinning wrappers over
    scripts/lib/run_harness.sh. Logic creeping back into a wrapper is the
    fork-drift failure mode this structure exists to kill (mini's fork shipped
    a KERNELBENCH-CUDA banner and a stale or-fable branch)."""
    for b in ("hard", "cuda", "mini"):
        p = REPO / "benchmarks" / b / "scripts/run_hard.sh"
        text = p.read_text()
        assert "scripts/lib/run_harness.sh" in text, (
            f"{b}: wrapper does not exec the shared runner"
        )
        assert "KB_BENCH_DIR" in text and "KB_BENCH_BANNER" in text, (
            f"{b}: wrapper missing identity pins"
        )
        assert 'case "$HARNESS"' not in text, (
            f"{b}: harness dispatch leaked back into the wrapper"
        )
        assert len(text.splitlines()) < 30, (
            f"{b}: wrapper no longer thin ({len(text.splitlines())} lines)"
        )


def test_lambda_sync_preserves_torch_index_patch():
    """Re-syncing a bootstrapped node once shipped the Mac's cu130 uv.lock over
    the node's cu128-patched one; every later graded env build then died with
    driver-too-old at check time (2026-08-01)."""
    text = (REPO / "scripts/lambda_worker.sh").read_text()
    assert "preserving node torch-index patch" in text, (
        "lambda sync no longer guards the bootstrapped pyproject/uv.lock torch-index patch"
    )


def test_lambda_sync_ships_shared_runner_lib():
    """kb lambda sync copies one bench dir to the node; the wrapper's fallback
    path (bench-local scripts/lib/) only works if sync ships the lib there."""
    text = (REPO / "scripts/lambda_worker.sh").read_text()
    assert "scripts/lib/" in text, (
        "lambda_worker sync no longer ships scripts/lib to workers"
    )


def test_agents_md_fits_harness_caps():
    """Grok truncates every AGENTS.md at 10,000 characters and Codex at 32 KB.
    The operator guide reached 63 KB (2026-09-02): Grok never saw a rule and
    Codex never saw the audit gates. The root AGENTS.md is the entrypoint
    (universal rules + pointers); each directory's AGENTS.md carries the detail
    and must itself fit Codex's cap."""
    text = (REPO / "AGENTS.md").read_text()
    assert len(text.encode()) < 10_000, (
        f"AGENTS.md is {len(text.encode())} bytes; move detail into a sub AGENTS.md"
    )
    for rel in AGENTS_FILES[1:]:
        p = REPO / rel
        assert p.exists(), f"{rel} is missing"
        size = len(p.read_bytes())
        assert size < 32_000, f"{rel} is {size} bytes; Codex truncates at 32 KB"
    for rel in (
        "kbtool/AGENTS.md",
        "benchmarks/hard/AGENTS.md",
        "media/AGENTS.md",
        "app/AGENTS.md",
    ):
        assert rel in text, f"AGENTS.md no longer points at {rel}"


def test_only_root_claude_md_and_no_stray_docs():
    """CLAUDE.md and .cursorrules are symlinks to the root AGENTS.md; every other
    directory gets an AGENTS.md only. Project markdown is AGENTS/SPEC/DEVLOG/GOAL."""
    skip = ("node_modules", ".venv", "outputs", ".next")
    for p in REPO.rglob("CLAUDE.md"):
        rel = p.relative_to(REPO).as_posix()
        if any(s in rel for s in skip):
            continue
        assert rel == "CLAUDE.md" and p.is_symlink(), f"stray CLAUDE.md: {rel}"
    assert not (REPO / "docs").exists(), (
        "docs/ came back; fold it into the directory AGENTS.md files"
    )
    for b in (*BENCHES, "multi"):
        assert not (REPO / "benchmarks" / b / "README.md").exists(), (
            f"benchmarks/{b}/README.md came back"
        )


ALLOWED_TOP_DIRS = ("app", "benchmarks", "kbtool", "media", "public", "scripts")
BANNED_PREFIXES = (
    "archive/",
    "paper/",
    "bin/",
    "docs/",
    "environments/",
    "rescue/",
    "benchmarks/v3/",
)


def test_top_level_tree_stays_closed():
    """The 2026-09-02 cleanup deleted archive/, paper/, bin/, docs/,
    environments/, rescue/, and root outputs/. A new sibling is how the
    repo bloated last time; put the work in the directory that owns it."""
    files = subprocess.check_output(
        ["git", "ls-files"], cwd=REPO, text=True
    ).splitlines()
    top = {Path(p).parts[0] for p in files if "/" in p}
    extra = sorted(top - set(ALLOWED_TOP_DIRS))
    assert not extra, f"new top-level dir (put it under an existing one): {extra}"
    missing = sorted(set(ALLOWED_TOP_DIRS) - top)
    assert not missing, f"expected top-level dir vanished: {missing}"
    banned = [p for p in files if p.startswith(BANNED_PREFIXES)]
    assert not banned, f"deleted path came back: {banned}"
    cli = (REPO / "kbtool/kb/cli.py").read_text()
    assert "build_catalog.py" in cli, "kb publish no longer rebuilds catalog.json"


def test_graded_surface_digest_is_shared_and_importable():
    """One digest implementation, three callers.

    A published number is only meaningful if the gate can recompute the stamp
    the grader wrote. If any caller grew its own copy of the hashing, a
    widened check.py could ship without the gate noticing -- which is the
    failure this whole mechanism exists to prevent.
    """
    import importlib.util

    mod_path = REPO / "scripts" / "lib" / "graded_surface.py"
    assert mod_path.is_file(), "scripts/lib/graded_surface.py is missing"
    spec = importlib.util.spec_from_file_location("graded_surface", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Stability: same inputs, same digest.
    deck = REPO / "benchmarks" / "cuda" / "problems-rtxpro6000" / "01_glm52_fused_moe"
    src = REPO / "benchmarks" / "cuda" / "src"
    if deck.is_dir() and src.is_dir():
        first = mod.graded_surface_digest(deck, src)
        assert first == mod.graded_surface_digest(deck, src)
        # Discrimination: a different problem must not collide.
        other = REPO / "benchmarks" / "cuda" / "problems-rtxpro6000" / "02_deepseek_nsa"
        if other.is_dir():
            assert first != mod.graded_surface_digest(other, src)

    # Every emitter and the gate must reference the shared module rather than
    # reimplementing the hash.
    # ALL FOUR regrade copies, not just hard's: they are separate files that
    # have already diverged once, and a cell graded through any of them must
    # still carry a stamp or publish gate E cannot see it.
    callers = {
        "scripts/lib/run_harness.sh": "graded_surface.py",
        "scripts/check_publish_gates.py": "graded_surface",
    }
    for bench in BENCHES:
        callers[f"benchmarks/{bench}/scripts/regrade_sequential.sh"] = "graded_surface.py"
    for rel, needle in callers.items():
        text = (REPO / rel).read_text()
        assert needle in text, f"{rel} must call the shared digest ({needle})"
        assert "sha256" not in text or "graded_surface" in text, (
            f"{rel} looks like it reimplements hashing instead of delegating"
        )


def test_graded_surface_stamp_is_emitted_by_both_graders():
    """Both paths that can produce a published number must write the stamp."""
    emitters = ["scripts/lib/run_harness.sh"]
    emitters += [f"benchmarks/{b}/scripts/regrade_sequential.sh" for b in BENCHES]
    for rel in emitters:
        text = (REPO / rel).read_text()
        assert "graded_surface_sha" in text, (
            f"{rel} does not emit graded_surface_sha; cells it grades would be "
            f"refused by publish gate E"
        )
    gate = (REPO / "scripts" / "check_publish_gates.py").read_text()
    assert "graded_surface_sha" in gate, "publish gate E does not read the stamp"


def test_regrade_check_only_mode_in_every_copy():
    """Backfilling a deck correction must not re-time on other hardware.

    Every regrade copy honours KBH_REGRADE_CHECK_ONLY: benchmark.py is skipped,
    peak_fraction is only voided (never rewritten) and benchmark.log is kept,
    since the cuda headline is extracted from it downstream. The publish gate
    feeds the backfill, so it must name the switch and list the stale cells.
    """
    for b in BENCHES:
        text = (REPO / f"benchmarks/{b}/scripts/regrade_sequential.sh").read_text()
        assert 'CHECK_ONLY="${KBH_REGRADE_CHECK_ONLY:-0}"' in text, b
        assert '"mode": "check_only"' in text or 'mode="check_only"' in text, b
        assert 'PARK_LOGS="check"' in text, f"{b}: check-only must keep benchmark.log"
        assert "benchmark.py skipped" in text, b
    gate = (REPO / "scripts/check_publish_gates.py").read_text()
    assert "--list-stale" in gate and "KBH_REGRADE_CHECK_ONLY" in gate


def test_lambda_default_type_matches_deck_key():
    # hard/cuda problems-h100 claim the PCIe `H100` key; SXM is only for mini and multi.
    lam = (REPO / "scripts/lambda_worker.sh").read_text()
    assert 'TYPE="${2:-${KB_LAMBDA_TYPE:-$DEFAULT_TYPE}}"' in lam
    assert '*)     DEFAULT_TYPE="gpu_1x_h100_pcie" ;;' in lam

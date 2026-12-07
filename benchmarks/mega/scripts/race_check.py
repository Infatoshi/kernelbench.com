#!/usr/bin/env python3
"""Opt-in race check: replay check.py under syncsan and record what it finds.

Megakernels hand data between thread blocks through flags, counters and grid
barriers in global memory. A handoff that is missing a release or an acquire
under the PTX memory model rarely fails on today's GPUs, so it passes check.py
and stays on the board. syncsan (https://github.com/ShreshthRajan/syncsan,
NVBit, `pip install syncsan && syncsan build --arch <cc>`) runs the unchanged
process and reports pairs of accesses that nothing orders. Issue #15 has what
it found on the published mega and hard cells.

This is advisory. It never changes `correct` or `peak_fraction`; it adds a
`race_check` block to result.json and writes race*.log next to check.log.

Steps, after a passing check.py on the same workspace and caches:
  1. check.py under syncsan, SYNCSAN_KERNEL = the solution kernel that holds
     the cross-block sync, SYNCSAN_WARP_ORDER=0 (the default warp-order mode
     reported false pairs across correct handoffs on two published cells).
  2. Only in `adversarial` mode and only when step 1 found pairs: check.py with
     SYNCSAN_ADVERSARIAL=1 (each racy load returns the stale value the PTX
     model allows) and with SYNCSAN_ADVERSARIAL=control (the same loads
     redirected, given their current values).

`races_under_ptx` is true only when pairs exist AND the adversarial check fails
AND the control check passes. A pair alone is not a verdict: syncsan has false
positives (WAR/WAW across release/acquire barriers, a counter reset after an
acq_rel ticket), and some real races never change the output.

Not checked: distributed shared memory (clusters), programmatic dependent
launch, races between lanes of one warp, ld.global.nc reads, and ordering
across kernels or streams. Cost on the RTX PRO 6000 (DEVLOG 2026-12-07): the
syncsan replay of check.py took 37 to 101 s on published mega cells, the
adversarial and control replays 22 to 172 s each.

Usage (regrade_sequential.sh calls it with KBH_REGRADE_RACE_CHECK set):
  python3 scripts/race_check.py <problem_dir> <run_dir> [--mode pairs|adversarial]
  python3 scripts/race_check.py --pick <problem_dir>     # print the kernel it would check

Env:
  KBH_RACE_KERNEL=<name>          kernel to check (substring of the launched
                                  kernel's name); default: picked from the source
  KBH_SYNCSAN_LIB=<path>          built syncsan .so; default: `syncsan where`
  KBH_RACE_TIMEOUT_SECONDS=1800   per check.py replay
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HARNESS = {"reference", "baseline", "shapes", "check", "benchmark", "problem", "sota"}
SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc"}

_GLOBAL_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(?:static\s+)?void\s+"
    r"(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)\s*\("
)
_TRITON_RE = re.compile(r"@triton\.jit[^\n]*\n\s*def\s+(\w+)")
# Things only cross-block synchronization needs (scan.py in the syncsan census).
_SYNC_RE = re.compile(
    r"\bgrid\.sync\s*\(|this_grid\s*\(|grid_group|cudaLaunchCooperativeKernel"
    r"|\b(?:ld|st|atom|red)\.(?:acquire|release|relaxed|acq_rel)\.(?:gpu|sys)"
    r"|fence\.(?:acq_rel|sc)\.gpu|__threadfence\s*\(\s*\)"
    r"|cuda::atomic(?:_ref)?\b|memory_order_(?:acquire|release|acq_rel)"
    r"|\batomic(?:Add|Inc|CAS|Exch|Or)\w*\s*\(|\bvolatile\b"
    r"|tl\.atomic_(?:add|cas|xchg|or)\s*\(|tl\.debug_barrier"
)
_PAIRS_RE = re.compile(r"syncsan: (\d+) instrumented launches, (\d+) distinct racing instruction pairs")
_ADV_RE = re.compile(r"syncsan: ADVERSARIAL(?: \(control\))? (\d+) load sites eligible \((\d+) replaced\), (\d+) loads")
_RACE_LINE_RE = re.compile(r"^syncsan: RACE ")


def _source_files(problem_dir: Path) -> list[Path]:
    """solution.py first, then every local sidecar it could load (not harness files)."""
    files = [problem_dir / "solution.py"] if (problem_dir / "solution.py").is_file() else []
    for p in sorted(problem_dir.iterdir()):
        if p.is_file() and p.suffix in SOURCE_SUFFIXES and p.stem not in HARNESS and p.name != "solution.py":
            files.append(p)
    return files


def kernel_candidates(text: str) -> list[tuple[str, int, int]]:
    """(name, sync hits, body length) for each CUDA __global__ and launched Triton kernel.

    Hits count sync primitives in the kernel's own body plus calls to helpers
    that hold one (a gbar() device function, a Triton _barrier).
    """
    starts = [(m.start(), m.end(), m.group(1)) for m in _GLOBAL_RE.finditer(text)]
    for m in _TRITON_RE.finditer(text):
        if re.search(r"\b%s\s*\[" % re.escape(m.group(1)), text):   # launched with a grid
            starts.append((m.start(), m.end(), m.group(1)))
    starts.sort()
    # Helpers that hold a sync primitive (a gbar() device function, a Triton
    # _barrier), directly or through another helper, so a kernel calling one counts.
    bodies = _function_bodies(text)
    helpers = {n for n, b in bodies.items() if _SYNC_RE.search(b)}
    for _ in range(3):
        if not helpers:
            break
        call = re.compile(r"\b(?:%s)\s*\(" % "|".join(map(re.escape, sorted(helpers))))
        helpers |= {n for n, b in bodies.items() if call.search(b)}
    helper_re = re.compile(r"\b(?:%s)\s*\(" % "|".join(map(re.escape, sorted(helpers)))) if helpers else None
    out = []
    for i, (_, end, name) in enumerate(starts):
        body = bodies.get(name) or text[end: starts[i + 1][0] if i + 1 < len(starts) else len(text)]
        hits = len(_SYNC_RE.findall(body)) + (len(helper_re.findall(body)) if helper_re else 0)
        out.append((name, hits, len(body)))
    return out


_C_DEF_RE = re.compile(r"\b(\w+)\s*\(([^;{}()]|\([^()]*\))*\)\s*(?:const\s*)?\{")
_PY_DEF_RE = re.compile(r"^([ \t]*)def\s+(\w+)\s*\(", re.M)
_NOT_FUNCS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "do", "else"}


def _function_bodies(text: str) -> dict[str, str]:
    """name -> body for C/CUDA functions (brace-matched) and Python defs (indent-matched)."""
    out: dict[str, str] = {}
    for m in _C_DEF_RE.finditer(text):
        if m.group(1) in _NOT_FUNCS:
            continue
        depth, i = 1, m.end()
        stop = min(len(text), i + 200_000)
        while depth and i < stop:
            c = text[i]
            depth += (c == "{") - (c == "}")
            i += 1
        out.setdefault(m.group(1), text[m.end():i])
    for m in _PY_DEF_RE.finditer(text):
        sig = re.compile(r"\)\s*(?:->[^:\n]*)?:[ \t]*(?:#[^\n]*)?\n").search(text, m.end())   # after a multi-line signature
        start = sig.end() if sig else m.end()
        nxt = re.compile(r"^[ \t]{0,%d}\S" % len(m.group(1)), re.M).search(text, start)
        out.setdefault(m.group(2), text[start: nxt.start() if nxt else len(text)])
    return out


def pick_kernel(problem_dir: Path) -> tuple[str | None, list[str]]:
    """The kernel to check (most sync hits, then the longest) and every kernel seen."""
    cands: list[tuple[str, int, int]] = []
    for f in _source_files(problem_dir):
        cands += kernel_candidates(f.read_text(errors="ignore"))
    syncing = [c for c in cands if c[1] > 0]
    best = max(syncing, key=lambda c: (c[1], c[2]))[0] if syncing else None
    return best, sorted({c[0] for c in cands})


def parse_log(text: str) -> dict:
    """What one syncsan replay reported: pairs, launches, adversarial counts, check verdict."""
    out: dict = {"pairs": None, "launches": None}
    m = _PAIRS_RE.search(text)
    if m:
        out["launches"], out["pairs"] = int(m.group(1)), int(m.group(2))
    elif "syncsan: no instrumented launches" in text:
        out["launches"], out["pairs"] = 0, 0
    a = _ADV_RE.search(text)
    if a:
        out["adv_sites"], out["adv_loads"] = int(a.group(1)), int(a.group(3))
    lines = text.splitlines()
    out["check_passed"] = sum(1 for line in lines if line == "PASS") == 1
    verdict = next((line for line in lines if line.startswith(("FAIL", "GRADER ERROR"))), None)
    if verdict:
        out["check_verdict"] = verdict[:200]
    out["race_reports"] = sum(1 for line in lines if _RACE_LINE_RE.match(line))
    return out


def races_under_ptx(base: dict, adv: dict, ctl: dict) -> bool:
    """Pairs exist, the stale-value check fails, and the control check passes.

    A crash or timeout is not a failed check: the adversarial run must reach
    check.py's own FAIL line and syncsan's exit summary.
    """
    adv_failed = (adv.get("check_verdict") or "").startswith("FAIL") and adv.get("pairs") is not None
    return bool(base.get("pairs")) and adv_failed and bool(ctl.get("check_passed"))


def syncsan_lib() -> str | None:
    lib = os.environ.get("KBH_SYNCSAN_LIB")
    if lib:
        return lib if Path(lib).is_file() else None
    exe = shutil.which("syncsan")
    if not exe:
        return None
    try:
        p = subprocess.run([exe, "where"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    path = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    return path if p.returncode == 0 and Path(path).is_file() else None


def replay(problem_dir: Path, entrypoint: Path, lib: str, kernel: str, extra: dict, log: Path, timeout: int) -> dict:
    """check.py once under syncsan. LD_PRELOAD goes on the python process only (not on uv)."""
    env = dict(os.environ)
    sets = {
        "LD_PRELOAD": lib,
        "SYNCSAN_KERNEL": kernel,
        "SYNCSAN_WARP_ORDER": "0",
        "NOBANNER": "1",
        "ACK_CTX_INIT_LIMITATION": "1",
        **extra,
    }
    cmd = ["uv", "run", "env"] + [f"{k}={v}" for k, v in sets.items()] + ["python", str(entrypoint), "check.py"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=problem_dir, env=env, capture_output=True, text=True, timeout=timeout)
        rc, text = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc = 124
        text = (e.stdout or b"").decode(errors="replace") + (e.stderr or b"").decode(errors="replace")
        text += f"\nrace_check: timed out after {timeout} s\n"
    elapsed = round(time.time() - t0)
    log.write_text(" ".join(f"{k}={v}" for k, v in sets.items() if k != "LD_PRELOAD")
                   + f"\nexit {rc} after {elapsed} s\n\n" + text)
    r = parse_log(text)
    r["exit_code"], r["elapsed_seconds"] = rc, elapsed
    r["check_passed"] = r["check_passed"] and rc == 0
    return r


def run(problem_dir: Path, run_dir: Path, mode: str) -> dict:
    entrypoint = Path(__file__).resolve().parents[1] / "src" / "eval" / "trusted_entrypoint.py"
    timeout = int(os.environ.get("KBH_RACE_TIMEOUT_SECONDS", "1800"))
    picked, seen = pick_kernel(problem_dir)
    kernel = os.environ.get("KBH_RACE_KERNEL") or picked
    rec: dict = {
        "at": subprocess.check_output(["date", "-Is"], text=True).strip(),
        "mode": mode,
        "tool": "syncsan",
        "kernel": kernel,
        "kernel_source": "KBH_RACE_KERNEL" if os.environ.get("KBH_RACE_KERNEL") else "picked",
        "kernels_seen": seen,
        "warp_order": 0,
        "pairs": None,
        "races_under_ptx": False,
        "advisory": True,
    }
    lib = syncsan_lib()
    if not lib:
        rec["status"] = "skipped: syncsan not found (pip install syncsan && syncsan build --arch <cc>, or set KBH_SYNCSAN_LIB)"
        return rec
    if not kernel:
        rec["status"] = "skipped: no kernel with cross-block sync found in the solution source (set KBH_RACE_KERNEL)"
        return rec
    rec["syncsan_version"] = _syncsan_version()
    base = replay(problem_dir, entrypoint, lib, kernel, {}, run_dir / "race.log", timeout)
    rec["syncsan"] = base
    rec["pairs"] = base["pairs"]
    if base["pairs"] is None:
        rec["status"] = "error: no syncsan summary in race.log (NVBit failed to start, or the replay timed out)"
        return rec
    if base["launches"] == 0:
        rec["status"] = f"no launch matched kernel {kernel!r} (set KBH_RACE_KERNEL)"
        return rec
    rec["status"] = "pairs" if base["pairs"] else "clean"
    if mode == "adversarial" and base["pairs"]:
        adv = replay(problem_dir, entrypoint, lib, kernel, {"SYNCSAN_ADVERSARIAL": "1"}, run_dir / "race_adv.log", timeout)
        ctl = replay(problem_dir, entrypoint, lib, kernel, {"SYNCSAN_ADVERSARIAL": "control"},
                     run_dir / "race_control.log", timeout)
        rec["adversarial"], rec["control"] = adv, ctl
        rec["races_under_ptx"] = races_under_ptx(base, adv, ctl)
        rec["status"] = "races under PTX" if rec["races_under_ptx"] else "pairs (adversarial check passes or control fails)"
    return rec


def _syncsan_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("syncsan")
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("problem_dir", type=Path)
    ap.add_argument("run_dir", type=Path, nargs="?")
    ap.add_argument("--mode", choices=("pairs", "adversarial"), default="pairs")
    ap.add_argument("--pick", action="store_true", help="print the kernel that would be checked and exit")
    a = ap.parse_args(argv)
    if a.pick:
        best, seen = pick_kernel(a.problem_dir)
        print(f"{best or '-'}\t{','.join(seen)}")
        return 0
    if a.run_dir is None:
        ap.error("run_dir is required unless --pick")
    rec = run(a.problem_dir.resolve(), a.run_dir.resolve(), a.mode)
    res = a.run_dir / "result.json"
    if res.is_file():
        r = json.loads(res.read_text())
        r["race_check"] = rec
        res.write_text(json.dumps(r, indent=4))
    adv = ""
    if "adversarial" in rec:
        adv = "  adversarial %s / control %s" % (
            "pass" if rec["adversarial"]["check_passed"] else "FAIL",
            "pass" if rec["control"]["check_passed"] else "FAIL")
    print(f"    race check ({rec['mode']}, kernel {rec['kernel']}): {rec['status']}; "
          f"pairs {rec['pairs']}{adv}{'  [races under PTX]' if rec['races_under_ptx'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

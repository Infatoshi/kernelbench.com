"""kb — KernelBench operator CLI.

Drives the kernelbench.com monorepo: run sweeps, publish results, deploy the
site, audit/lint runs, and push run artifacts to HuggingFace. Resolves the repo
root from $KB_REPO_ROOT or by walking up from cwd, so
it works from any directory inside the repo.

The GPU-coupled sweep orchestration stays as bench-local shell
(benchmarks/<bench>/scripts/*.sh); this CLI shells out to it. The cross-bench
post-hoc Python (audit, lint, contamination, traces->HF) lives here.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

USAGE = """\
kb — KernelBench operator CLI   (repo: {root})

Bench selection: every command targets ONE bench — default cuda. Pick another
with `kb -b <bench> ...` (or KB_BENCH=mega). Active benches: cuda mini mega multi
(hard is deprecated; pass KB_ALLOW_DEPRECATED=1 to run or publish it).

  kb [-b bench] sweep <harness> <model> [effort]   full deck sweep, parallel containers (cuda|mini; mega/multi have their own drivers; hard deprecated)
  kb [-b bench] run <harness> <model> <problem> [effort]  one problem (problem = e.g. 01_glm52_fused_moe)
  kb publish [bench]                            rebuild leaderboard + viewers from archives (cuda|mini|mega; hard deprecated)
  kb deploy [message]                           publish cuda + mega, commit, push -> Vercel deploys
  kb dev                                        preview site locally (localhost:3000)
  kb build                                      next build
  kb [-b bench] audit <run_id>                  print a run's result + annotation verdict
  kb [-b bench] lint <run_id|--all>             static reward-hack tripwire (scans solution.py)
  kb contamination <cuda|mega|hard|mini|multi|v3|path> [--published <lb.json>]   cross-run contamination audit
  kb traces-to-hf <out_dir> [run_dirs...]       convert run transcripts to HF agent-trace JSONL
  kb push-runs <cuda|mega|hard> [--board h100|b200] [--dataset R] [--dry-run]   convert published/audited runs' traces and push to HF (per-GPU uploads under <board>/)
  kb brev <up|sync|bootstrap|run|regrade|pull|down> <instance> [...]   Brev GPU worker lifecycle (scripts/brev_worker.sh)
  kb lambda <list|ls|up|sync|bootstrap|run|regrade|pull|down|ssh> [...]  Lambda Cloud worker (scripts/lambda_worker.sh; $10k Zach credits)
  kb help

Keys live in ~/.env_vars. Bench a new model: add its key, then  kb sweep <harness> <model>.
Harnesses: claude codex cursor gemini agy muse grok opencode | zai-claude minimax-claude kimi-claude kinetic-claude deepseek-claude qwen-claude
"""

DEFAULT_BENCH = "cuda"
DEPRECATED_BENCHES = frozenset({"hard"})

# harness -> required env key for preflight
_NEED = {
    "kimi-claude": "KIMI_API_KEY",
    "kinetic-claude": "MOONSHOT_API_KEY",  # kinetic-0715; KIMI_API_KEY 401s on it
    "zai-claude": "ZAI_API_KEY",
    "minimax-claude": "MINIMAX_API_KEY",
    "deepseek-claude": "DEEPSEEK_API_KEY",
    "qwen-claude": "DASHSCOPE_API_KEY",
    "longcat-claude": "LONGCAT_API_KEY",
    "tinker": "THINKING_MACHINES_API_KEY",
    "inkling": "THINKING_MACHINES_API_KEY",
    "hy3": "TENCENT_API_KEY",
    "hy3-claude": "TENCENT_API_KEY",  # legacy alias → TokenHub, not Claude Code
    "gemini": "GEMINI_API_KEY",
    "opencode-nemotron": "OPENROUTER_API_KEY",
    "ergo-codex": "AWS_BEARER_TOKEN_BEDROCK",
}


def repo_root() -> Path:
    env = os.environ.get("KB_REPO_ROOT")
    if env and (Path(env) / "benchmarks").is_dir():
        return Path(env).resolve()
    cur = Path.cwd().resolve()
    for cand in (cur, *cur.parents):
        if (cand / "benchmarks" / "cuda").is_dir() and (
            cand / "package.json"
        ).is_file():
            return cand
    # last resort: package lives at <root>/kbtool/kb/cli.py
    guess = Path(__file__).resolve().parents[2]
    if (guess / "benchmarks").is_dir():
        return guess
    sys.exit(
        "kb: cannot locate repo root (set KB_REPO_ROOT or run from inside the repo)"
    )


def _load_env_vars() -> dict[str, str]:
    out: dict[str, str] = {}
    envf = Path(os.path.expanduser("~/.env_vars"))
    if not envf.exists():
        return out
    for ln in envf.read_text().splitlines():
        ln = ln.strip()
        if ln.startswith("export "):
            ln = ln[len("export ") :]
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def preflight_key(harness: str, model: str = "") -> None:
    need = _NEED.get(harness, "")
    if harness == "opencode":
        if (
            model.startswith(("openrouter-",))
            or any(s in model for s in ("/qwen/", "/xiaomi/"))
            or model.startswith("moonshotai/")
        ):
            need = "OPENROUTER_API_KEY"
        elif model.startswith("deepseek/"):
            need = "DEEPSEEK_API_KEY"
        elif model.startswith("zai/"):
            need = "ZAI_API_KEY"
    if not need:
        return
    env = {**_load_env_vars(), **{k: v for k, v in os.environ.items() if v}}
    if not env.get(need):
        sys.stderr.write(
            f"STOP: {harness}/{model} needs ${need}, which is not set in ~/.env_vars.\n"
            f"  Add it:  echo 'export {need}=sk-...' >> ~/.env_vars   (then rerun)\n"
        )
        sys.exit(3)


def _require_local_gpu() -> None:
    """Eval sessions need a live CUDA GPU. On GPU-less hosts (the Mac control
    plane) fail closed and point at the Brev worker path instead of silently
    running kernels nowhere."""
    if os.environ.get("KB_ALLOW_LOCAL") == "1":
        return
    if shutil.which("nvidia-smi") is None:
        sys.exit(
            "kb: no local GPU (nvidia-smi not found) — this host cannot run eval sessions.\n"
            "  Launch on a Brev worker instead:  kb brev up <name> && kb brev run <name> ...\n"
            "  (see scripts/brev_worker.sh)\n"
            "  Deliberate local override:  KB_ALLOW_LOCAL=1 kb run ...\n"
        )


def _exec(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> int:
    """Replace this process with cmd (preserves TTY/signals)."""
    if cwd is not None:
        os.chdir(cwd)
    if env is not None:
        os.environ.update(env)
    os.execvp(cmd[0], cmd)


# Benches the generic commands know about. mega/multi keep their own sweep
# drivers (benchmarks/mega/scripts/sweep.sh, benchmarks/multi/scripts/
# sweep_wave.sh) — `kb sweep`/`kb run` refuse them with a pointer instead of
# guessing at their argument shapes.
SWEEPABLE = ("hard", "cuda", "mini")
DEFAULT_PROBLEMS_ROOT = {
    "hard": "problems-rtxpro6000",
    "cuda": "problems-rtxpro6000",
    "mini": "problems-h100",
}


def _bench_dir(root: Path, bench: str) -> Path:
    d = root / "benchmarks" / bench
    if not d.is_dir():
        sys.exit(f"kb: no such bench: {bench}")
    return d


def _check_deprecated(bench: str, action: str) -> None:
    if bench in DEPRECATED_BENCHES and os.environ.get("KB_ALLOW_DEPRECATED") != "1":
        sys.exit(
            f"kb {action}: '{bench}' is deprecated (superseded by cuda and mega; "
            "frozen historical archive).\n"
            f"  Pass KB_ALLOW_DEPRECATED=1 to {action} it anyway."
        )


def cmd_sweep(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    _check_deprecated(bench, "sweep")
    if bench not in SWEEPABLE:
        sys.exit(
            f"kb sweep: '{bench}' has its own driver — see benchmarks/{bench}/scripts/ "
            "(mega: sweep.sh, multi: sweep_wave.sh)"
        )
    _require_local_gpu()
    harness = args[0] if args else ""
    model = args[1] if len(args) > 1 else ""
    preflight_key(harness, model)
    return _exec([str(_bench_dir(root, bench) / "scripts" / "sweep_deck.sh"), *args])


def cmd_run(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    if len(args) < 3:
        sys.exit("usage: kb [-b bench] run <harness> <model> <problem> [effort]")
    _check_deprecated(bench, "run")
    if bench not in SWEEPABLE:
        sys.exit(
            f"kb run: '{bench}' has its own driver — see benchmarks/{bench}/scripts/"
        )
    _require_local_gpu()
    h, m, p = args[0], args[1], args[2]
    effort = args[3:] if len(args) > 3 else []
    preflight_key(h, m)
    bdir = _bench_dir(root, bench)
    problems_root = os.environ.get("KBH_PROBLEMS_ROOT", DEFAULT_PROBLEMS_ROOT[bench])
    env = {**os.environ, "KBH_AGENT_CONTAINER": "1"}
    os.chdir(bdir)
    os.environ.update(env)
    os.execvp("uv", ["uv", "run", "kbh", "run", h, m, f"{problems_root}/{p}", *effort])


# --- sidecar archives -------------------------------------------------------
#
# A board builder scans exactly ONE directory (`KBH_RUNS_DIR`, defaulting to
# `outputs/runs`), and the RTX board additionally restricts candidates to
# `results/published_runs.json`. Runs pulled back from a rented worker into a
# sidecar dir (`outputs/runs-brev-kbcm-*`, `outputs/runs-lambda-*`) are
# therefore invisible to `kb publish`, yet `scripts/build_model_index.py`
# joins their annotation YAML into `public/data/models.json` — which is how
# eight audited cells (the homepage paged-attention winner among them) ended up
# ranked with no leaderboard row and `solution_url: null`.
#
# The mapping is per run_id, never per directory: a whole-directory scan would
# also sweep in unaudited siblings and move published per-problem bests. Each
# entry is (board gpu key, dir under benchmarks/<bench>/, run_id). Staging
# symlinks the archive into the board's canonical runs dir (archives are
# gitignored, so nothing moves and nothing is copied) and adds RTX run_ids to
# the curation manifest. Numbers come from the archive as before.
CANONICAL_RUNS_DIR = {
    "rtx": "outputs/runs",
    "h100": "outputs/runs-h100",
    "b200": "outputs/runs-b200",
}
SIDECAR_PUBLISH_RUNS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "hard": (
        # in the canonical dir already; only missing from the RTX manifest
        (
            "rtx",
            "outputs/runs",
            "20260805_021249_or-fable_qwen_qwen3.8-max_03_paged_attention",
        ),
        (
            "rtx",
            "outputs/runs-brev-kbcm-rtx",
            "20260803_034401_qwen-claude_qwen3.8-max_01_fp8_gemm",
        ),
        (
            "h100",
            "outputs/runs-brev-kbcm-h100",
            "20260803_034407_qwen-claude_qwen3.8-max_01_fp8_gemm",
        ),
        (
            "h100",
            "outputs/runs-lambda-qwen-h100-rerun",
            "20260805_081238_or-fable_qwen_qwen3.8-max_07_w4a16_gemm",
        ),
        (
            "h100",
            "outputs/runs-lambda-qwen-h100-rerun",
            "20260805_092921_or-fable_qwen_qwen3.8-max_02_kda_cutlass",
        ),
        (
            "h100",
            "outputs/runs-lambda-qwen-h100-rerun",
            "20260805_110112_or-fable_qwen_qwen3.8-max_05_topk_bitonic",
        ),
    ),
    "cuda": (
        (
            "rtx",
            "outputs/runs",
            "20260805_045817_or-fable_qwen_qwen3.8-max_01_glm52_fused_moe",
        ),
        (
            "h100",
            "outputs/runs-lambda-qwen-h100-rerun",
            "20260805_193333_or-fable_qwen_qwen3.8-max_02_deepseek_nsa",
        ),
    ),
}


def _stage_sidecar_runs(root: Path, bench: str) -> list[str]:
    """Make SIDECAR_PUBLISH_RUNS visible to this bench's board builders.

    Symlinks each sidecar archive into its board's canonical runs dir and adds
    RTX run_ids to results/published_runs.json. Idempotent; returns log lines.
    """
    entries = SIDECAR_PUBLISH_RUNS.get(bench, ())
    if not entries:
        return []
    bdir = _bench_dir(root, bench)
    log: list[str] = []
    manifest_add: list[str] = []
    for gpu, src_dir, rid in entries:
        src = bdir / src_dir / rid
        dst = bdir / CANONICAL_RUNS_DIR[gpu] / rid
        if not src.is_dir():
            log.append(f"  MISSING archive, skipped: {bench}/{src_dir}/{rid}")
            continue
        if gpu == "rtx":
            manifest_add.append(rid)
        if dst == src:
            continue
        if dst.is_symlink() or dst.exists():
            log.append(f"  already staged: {CANONICAL_RUNS_DIR[gpu]}/{rid}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve(), target_is_directory=True)
        log.append(f"  staged {src_dir}/{rid} -> {CANONICAL_RUNS_DIR[gpu]}/")
    manifest = bdir / "results" / "published_runs.json"
    if manifest_add and manifest.is_file():
        data = json.loads(manifest.read_text())
        existing = list(data.get("run_ids", []))
        new = [r for r in manifest_add if r not in set(existing)]
        if new:
            # append, never re-sort: the manifest's order is hand-curated
            data["run_ids"] = existing + sorted(new)
            manifest.write_text(json.dumps(data, indent=2) + "\n")
            for r in new:
                log.append(f"  added to published_runs.json: {r}")
    return log


def cmd_publish(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    push = "--push" in args
    args = [a for a in args if a != "--push"]
    if args:  # positional bench (kb publish mega) wins over -b
        bench = args[0]
    _check_deprecated(bench, "publish")
    script = {
        "hard": "publish_v2.sh",
        "cuda": "publish_v2.sh",
        "mini": "publish_v2.sh",
        "mega": "publish_mega.sh",
    }.get(bench)
    if not script:
        sys.exit(
            f"kb publish: no publish script for bench '{bench}' (cuda|mini|mega; hard deprecated)"
        )
    pub = _bench_dir(root, bench) / "scripts" / script
    staged = _stage_sidecar_runs(root, bench)
    if staged:
        print("kb: staging sidecar archives for the board scan")
        print("\n".join(staged))
    subprocess.run([str(pub)], check=True)
    # Catalog first: models.json joins outcome codes from catalog.json.
    rc = _rebuild_catalog(root)
    if rc != 0:
        return rc
    # Run detail must be rebuilt BEFORE the model index: build_model_index.py
    # only bakes a cell's detail_url when its rundetail/<rid>.json exists.
    rc = _rebuild_run_detail(root)
    if rc != 0:
        return rc
    rc = _rebuild_model_index(root)
    if rc != 0:
        return rc
    rc = _publish_gates(root)
    if rc != 0:
        return rc
    if not push:
        return 0
    # --push: publish, then upload the published runs' traces to HF.
    return cmd_push_runs(root, [bench])


def _rebuild_catalog(root: Path) -> int:
    """Regenerate public/data/catalog.json (outcome codes the model index joins)."""
    script = root / "scripts" / "build_catalog.py"
    if not script.exists():
        return 0
    print("kb: rebuilding public/data/catalog.json")
    return subprocess.run(
        ["uv", "run", "--with", "pyyaml", "python", str(script)],
        cwd=root,
    ).returncode


def _rebuild_run_detail(root: Path) -> int:
    """Regenerate public/data/rundetail/*.json (the click-a-cell overlay data).
    Needs the run archives locally; cells whose archive is absent are skipped
    and keep their previous JSON."""
    script = root / "scripts" / "build_run_detail.py"
    if not script.exists():
        return 0
    print("kb: rebuilding public/data/rundetail")
    return subprocess.run(
        ["uv", "run", "--with", "pyyaml", "python", str(script)],
        cwd=root,
    ).returncode


def _rebuild_model_index(root: Path) -> int:
    """Regenerate public/data/models.json (the model-centric site reads it).
    Runs after every bench publish; the builder joins all benches."""
    script = root / "scripts" / "build_model_index.py"
    if not script.exists():
        return 0
    print("kb: rebuilding public/data/models.json")
    return subprocess.run(
        ["uv", "run", "--with", "pyyaml", "python", str(script)],
        cwd=root,
    ).returncode


def _publish_gates(root: Path) -> int:
    """Fail the publish when the site would not show it: model roster tables,
    mega `gpu` marker, cuda published_runs.json manifest, untracked
    annotations. See scripts/check_publish_gates.py for the exact rules."""
    script = root / "scripts" / "check_publish_gates.py"
    if not script.exists():
        return 0
    sys.stdout.flush()
    return subprocess.run(["uv", "run", "python", str(script)], cwd=root).returncode


def _leaderboard_run_ids(bench_dir: Path) -> list[str]:
    lb = bench_dir / "results" / "leaderboard.json"
    if not lb.exists():
        return []
    data = json.loads(lb.read_text())
    rids: set[str] = set()
    for m in data.get("models", []):
        for cell in m.get("results", {}).values():
            rid = cell.get("run_id")
            if rid:
                rids.add(rid)
    return sorted(rids)


def _mega_csv_run_ids(root: Path) -> list[str]:
    """Mega has no results/leaderboard.json; its published set is
    public/data/mega/results.csv (built by build_mega_leaderboard.py)."""
    f = root / "public" / "data" / "mega" / "results.csv"
    if not f.exists():
        return []
    with f.open() as fh:
        return sorted(
            {row["run_id"] for row in csv.DictReader(fh) if row.get("run_id")}
        )


def _audited_run_ids(bench_dir: Path, board: str | None) -> list[str]:
    """Return manually audited runs for one hardware namespace.

    Annotation hardware labels are authoritative. RTX PRO 6000 and missing
    labels belong to the canonical flat namespace; H100/B200 live under their
    board prefixes. This keeps rejected and failed attempts inspectable without
    mixing two different GPU sessions that share a run-id shape.
    """
    selected: set[str] = set()
    for annotation in sorted((bench_dir / "results" / "annotations").glob("*.yaml")):
        text = annotation.read_text(errors="ignore")
        run_id = re.search(r"^run_id:\s*(\S+)", text, re.MULTILINE)
        if not run_id:
            continue
        gpu = re.search(r"^gpu:\s*(.+?)\s*$", text, re.MULTILINE)
        label = (gpu.group(1) if gpu else "").strip("\"'").upper()
        annotation_board = (
            "h100" if "H100" in label else "b200" if "B200" in label else None
        )
        if annotation_board == board:
            selected.add(run_id.group(1))
    return sorted(selected)


def _check_rid_collisions(
    root: Path, bench: str, rids: list[str], src_dir: str
) -> list[str]:
    """The same rid can live in two runs dirs (two different sessions, one per
    GPU board). Artifact paths are namespaced per board (flat = canonical from
    outputs/runs; per-GPU boards upload under <gpu>/), so pushes are
    deterministic — but each rid must exist in THIS push's source dir, and
    cross-dir duplicates are still worth flagging. Returns the rids that have
    an archive; a minority of missing archives (permanently lost runs) is
    warned and dropped, but a fully-missing set means a wrong --board."""
    bench_out = root / "benchmarks" / bench / "outputs"
    dirs = sorted(d for d in bench_out.glob("runs*") if d.is_dir())
    missing = [r for r in rids if not (bench_out / src_dir / r).is_dir()]
    if len(missing) == len(rids):
        sys.exit(
            f"kb: all {len(missing)} published run_ids missing from {src_dir} "
            f"— wrong --board, or archive not synced?"
        )
    if missing:
        sys.stderr.write(
            f"kb: WARNING dropping {len(missing)} run_ids with no archive in "
            f"{src_dir}: {', '.join(missing)}\n"
        )
        rids = [r for r in rids if r not in set(missing)]
    for rid in rids:
        hits = [str(d.relative_to(root)) for d in dirs if (d / rid).is_dir()]
        if len(hits) > 1:
            sys.stderr.write(
                f"note: {rid} exists in {len(hits)} runs dirs "
                f"({', '.join(hits)}); pushing the {src_dir} copy\n"
            )
    return rids


def cmd_push_runs(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    dataset = None
    if "--dataset" in args:
        i = args.index("--dataset")
        dataset = args[i + 1]
        del args[i : i + 2]
    board = None  # non-canonical GPU board key (h100|b200)
    if "--board" in args:
        i = args.index("--board")
        board = args[i + 1]
        del args[i : i + 2]
    if args:  # positional bench wins over -b
        bench = args[0]
    if bench not in ("hard", "mega", "cuda"):
        sys.exit(
            "kb push-runs: only hard|mega|cuda have trace datasets (v3 is archived)"
        )
    if board and bench not in ("hard", "mega", "cuda"):
        sys.exit("kb push-runs: --board only applies to hard|mega|cuda")
    bench_dir = _bench_dir(root, bench)
    dataset = dataset or f"Infatoshi/kernelbench-{bench}-traces"

    if board:
        src_dir = f"runs-{board}"
        if bench == "mega":
            rids = _audited_run_ids(bench_dir, board)
        else:
            # Per-GPU Hard/CUDA board: ranked rows plus rejected/failed audited
            # attempts, all uploaded under <board>/ to avoid run-id collisions.
            lb = bench_dir / "results" / f"leaderboard.{board}.json"
            if not lb.exists():
                sys.exit(f"kb push-runs: no such board file {lb}")
            data = json.loads(lb.read_text())
            ranked = {
                c.get("run_id")
                for m in data.get("models", [])
                for c in m.get("results", {}).values()
                if c.get("run_id")
            }
            rids = sorted(ranked | set(_audited_run_ids(bench_dir, board)))
    else:
        src_dir = "runs"
        if bench == "mega":
            rids = sorted(
                set(_mega_csv_run_ids(root)) | set(_audited_run_ids(bench_dir, None))
            )
        else:
            rids = sorted(
                set(_leaderboard_run_ids(bench_dir))
                | set(_audited_run_ids(bench_dir, None))
            )
    if not rids:
        src = (
            "public/data/mega/results.csv"
            if bench == "mega"
            else f"{bench}/results/leaderboard.json"
        )
        sys.exit(f"kb push-runs: no run_ids in {src}")
    rids = _check_rid_collisions(root, bench, rids, src_dir)

    staging = root / "runs" / bench / ("traces" if not board else f"traces-{board}")
    staging.mkdir(parents=True, exist_ok=True)
    listfile = root / "runs" / bench / "_rids.txt"
    listfile.write_text("\n".join(rids) + "\n")

    # Other benches reuse cuda's transcript parser/converter machinery if the
    # rsynced local copy is missing (mega has no local exporter copy).
    conv = bench_dir / "scripts" / "traces_to_hf.py"
    if not conv.exists():
        conv = _bench_dir(root, "cuda") / "scripts" / "traces_to_hf.py"
    print(f"converting {len(rids)} published/audited run traces -> {staging} ...")
    bench_env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            str(conv),
            str(staging),
            "--from-list",
            str(listfile),
            "--search",
            f"outputs/{src_dir}",
        ],
        cwd=bench_dir,
        check=True,
        env=bench_env,
    )
    produced = sorted(staging.glob("*.jsonl"))
    print(f"  produced {len(produced)} jsonl traces")

    # Scan the exact files that upload (media/AGENTS.md "Public trace privacy").
    # The staging folder also holds older exports with no local transcript, and
    # upload_folder sends everything in it, so scan all of it, not just this run.
    sys.path.insert(0, str(root))
    from scripts.redaction import scan_file

    dirty = {p.name: f for p in produced if (f := scan_file(p))}
    if dirty:
        for name, found in sorted(dirty.items()):
            print(f"  REDACTION FINDINGS {name}: {found}", file=sys.stderr)
        sys.exit(f"kb push-runs: {len(dirty)} staged trace(s) fail the redaction scan; nothing uploaded")
    print(f"  redaction scan clean on {len(produced)} staged traces")

    dest = f"{dataset}" + (f" under {board}/" if board else "")
    if dry:
        print(f"[dry-run] would upload {staging} -> {dest} (dataset)")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(dataset, repo_type="dataset", exist_ok=True)
    print(f"uploading {len(produced)} traces -> {dest} ...")
    api.upload_folder(
        folder_path=str(staging),
        repo_id=dataset,
        repo_type="dataset",
        path_in_repo=(board or ""),
        commit_message=f"publish {bench} run traces ({len(produced)} runs)"
        + (f" [{board}]" if board else ""),
    )
    print(f"done: https://huggingface.co/datasets/{dataset}")
    return 0


def cmd_deploy(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    msg = args[0] if args else "publish kernelbench results"
    subprocess.run(
        [str(_bench_dir(root, "cuda") / "scripts" / "publish_v2.sh")], check=True
    )
    subprocess.run(
        [str(_bench_dir(root, "mega") / "scripts" / "publish_mega.sh")], check=True
    )
    rc = _rebuild_model_index(root)
    if rc != 0:
        return rc
    rc = _publish_gates(root)
    if rc != 0:
        return rc
    os.chdir(root)
    subprocess.run(
        [
            "git",
            "add",
            "-A",
            "benchmarks/cuda/results",
            "benchmarks/mega/results",
            "public/runs",
            "public/data",
            "app",
        ],
        check=True,
    )
    rc = subprocess.run(
        ["git", "-c", "user.email=elliot@arledge.net", "commit", "-m", msg]
    ).returncode
    if rc != 0:
        print("nothing to commit")
        return 0
    subprocess.run(["git", "push", "origin", "master"], check=True)
    print("pushed; Vercel auto-builds.")
    return 0


def _js_runner() -> str:
    """bun where available (repo tracks bun.lock only); npm as fallback."""
    for cand in ("bun", str(Path.home() / ".bun" / "bin" / "bun")):
        if shutil.which(cand):
            return cand
    return "npm"


def cmd_dev(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    return _exec([_js_runner(), "run", "dev"], cwd=root)


def cmd_build(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    return _exec([_js_runner(), "run", "build"], cwd=root)


def cmd_audit(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    if not args:
        sys.exit("usage: kb [-b bench] audit <run_id>")
    rid = args[0]
    bdir = _bench_dir(root, bench)
    d = bdir / "outputs" / "runs" / rid
    if not d.is_dir():
        sys.exit(f"no such run: {rid}")
    r = json.loads((d / "result.json").read_text())
    keys = (
        "harness",
        "model",
        "correct",
        "peak_fraction",
        "template_mutated",
        "failure_reason",
    )
    print({k: r.get(k) for k in keys})
    ann = bdir / "results" / "annotations" / f"{rid}.yaml"
    if ann.exists():
        print("--- annotation ---")
        print(ann.read_text())
    return 0


def cmd_lint(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    # mega/multi have no local lint copy; cuda's scanner works on any run dir.
    b = (
        bench
        if (root / "benchmarks" / bench / "scripts" / "reward_hack_lint.py").exists()
        else "cuda"
    )
    script = _bench_dir(root, b) / "scripts" / "reward_hack_lint.py"
    return _exec(["python3", str(script), *args])


def cmd_contamination(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    from kb import contamination

    return contamination.run(args, repo_root=root)


def cmd_brev(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    """Brev worker lifecycle: kb brev <up|sync|bootstrap|run|regrade|pull|down> ..."""
    return _exec([str(root / "scripts" / "brev_worker.sh"), *args])


def cmd_lambda(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    """Lambda Cloud worker: kb lambda <list|ls|up|sync|bootstrap|run|regrade|pull|down|ssh> ..."""
    return _exec([str(root / "scripts" / "lambda_worker.sh"), *args])


def cmd_traces_to_hf(root: Path, args: list[str], bench: str = DEFAULT_BENCH) -> int:
    b = (
        bench
        if (root / "benchmarks" / bench / "scripts" / "traces_to_hf.py").exists()
        else "cuda"
    )
    script = _bench_dir(root, b) / "scripts" / "traces_to_hf.py"
    os.chdir(_bench_dir(root, b))
    os.execvp("uv", ["uv", "run", "python", str(script), *args])


_COMMANDS = {
    "sweep": cmd_sweep,
    "run": cmd_run,
    "publish": cmd_publish,
    "deploy": cmd_deploy,
    "dev": cmd_dev,
    "build": cmd_build,
    "audit": cmd_audit,
    "lint": cmd_lint,
    "contamination": cmd_contamination,
    "brev": cmd_brev,
    "lambda": cmd_lambda,
    "traces-to-hf": cmd_traces_to_hf,
    "push-runs": cmd_push_runs,
}


def _pop_bench(argv: list[str]) -> str:
    """Consume -b/--bench wherever it appears; KB_BENCH is the env fallback;
    cuda is the default (hard is deprecated)."""
    bench = os.environ.get("KB_BENCH", DEFAULT_BENCH)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-b", "--bench"):
            if i + 1 >= len(argv):
                sys.exit("kb: -b/--bench needs a value (cuda|mini|mega|multi|hard)")
            bench = argv[i + 1]
            del argv[i : i + 2]
            continue
        if a.startswith("--bench="):
            bench = a.split("=", 1)[1]
            del argv[i]
            continue
        i += 1
    return bench


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    bench = _pop_bench(argv)
    cmd = argv[0] if argv else "help"
    rest = argv[1:]
    if cmd in ("help", "-h", "--help"):
        print(USAGE.format(root=repo_root()))
        return 0
    fn = _COMMANDS.get(cmd)
    if fn is None:
        sys.stderr.write(f"unknown command: {cmd}\n\n")
        print(USAGE.format(root=repo_root()))
        return 2
    root = repo_root()
    if not (root / "benchmarks" / bench).is_dir():
        sys.exit(f"kb: no such bench: {bench} (cuda|mini|mega|multi|hard)")
    return fn(root, rest, bench)


if __name__ == "__main__":
    raise SystemExit(main())

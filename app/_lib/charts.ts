// Homepage chart data. Built at request/build time from the same sources the
// /mega and /hard pages read. Mega is scored as speedup over the reference
// megakernel; hard is scored as percent of the hardware roofline (peak_fraction),
// consistent with the site's stated metric.

import { readFile, readdir } from "node:fs/promises"
import { join } from "node:path"
import type { Cell } from "./data"
import { loadLeaderboard } from "./data"
import { FLAG_VERDICTS, isCellValid } from "./models"

const REPO_ROOT = process.cwd()

/** Leaderboard cell plus the audit fields the builder bakes in but the shared
 *  `Cell` type does not declare (app/_lib/data.ts is owned elsewhere). */
type AuditedCell = Cell & {
  annotation_verdict?: string | null
  board_eligible?: boolean | null
}

/**
 * Chart-eligible === board-eligible. The charts previously averaged every
 * `correct` cell, so audit-rejected peaks (reward_hack / contamination /
 * rubric_leak / suspect) and never-reviewed cells inflated model means while
 * the boards excluded them. Route every chart cell through the same
 * `isCellValid` the model index bakes into models.json.
 */
function chartEligible(c: AuditedCell): boolean {
  return isCellValid({
    correct: c.correct,
    score: c.peak_fraction,
    verdict: c.annotation_verdict ?? "unaudited",
    board_eligible: c.board_eligible,
  })
}

/**
 * run_id -> effective audit verdict, read from the per-bench annotation YAMLs.
 * Mega's results.csv carries no verdict column, so the mega chart has to join
 * the audits itself (the CSV builder lives in kbtool). `megakernel_authentic:
 * false` maps to megakernel_not_authentic, exactly as
 * scripts/build_model_index.py does.
 */
async function loadVerdicts(dir: string): Promise<Map<string, string>> {
  const out = new Map<string, string>()
  let names: string[]
  try {
    names = await readdir(join(REPO_ROOT, dir))
  } catch {
    return out // missing annotations dir: every cell reads as unaudited
  }
  for (const name of names) {
    if (!name.endsWith(".yaml")) continue
    const text = await readFile(join(REPO_ROOT, dir, name), "utf-8")
    const runId = /^run_id:\s*(\S+)/m.exec(text)?.[1] ?? name.slice(0, -5)
    let verdict = /^verdict:\s*([A-Za-z_]+)/m.exec(text)?.[1] ?? ""
    if (/^megakernel_authentic:\s*false\b/m.test(text) && !FLAG_VERDICTS.has(verdict))
      verdict = "megakernel_not_authentic"
    out.set(runId, verdict || "unaudited")
  }
  return out
}

// Formal display names for homepage / chart bars. Prefer adding a row here
// when a new model is published so labels stay pretty; `displayName()` falls
// back to the raw model id if a key is missing so charts never silently drop
// a published row (see AGENTS.md "Publishing results" → site charts).
export const MODEL_NAMES: Record<string, string> = {
  "claude-opus-4-8": "Opus 4.8",
  "claude-opus-5": "Opus 5",
  "anthropic/claude-opus-5": "Opus 5",
  "claude-fable-5": "Fable 5",
  "anthropic/claude-fable-5": "Fable 5",
  "claude-fable-5-1": "Fable 5.1",
  "anthropic/claude-fable-5-1": "Fable 5.1",
  "claude-fable-5-2": "Fable 5.2",
  "claude-sonnet-5": "Sonnet 5",
  "glm-5.2": "GLM-5.2",
  "glm-5.3": "GLM-5.3",
  "ox-alpha": "GLM-5.3 Flash",
  "stealth/ox-alpha": "GLM-5.3 Flash",
  "gpt-5.5": "GPT-5.5",
  "gpt-5.6-sol": "GPT-5.6 Sol",
  "gpt-6-astra-pro": "GPT-6 Astra",
  "openai/gpt-6-astra-pro": "GPT-6 Astra",
  "gpt-6.2-astra": "GPT-6.2 Astra",
  "openai/gpt-6.2-astra": "GPT-6.2 Astra",
  "gpt-6.3-astra": "GPT-6.3 Astra",
  "openai/gpt-6.3-astra": "GPT-6.3 Astra",
  "gpt-6-sol": "GPT-6 Sol",
  "gpt-6.1-sol": "GPT-6.1 Sol",
  "gpt-6-luna": "GPT-6 Luna",
  "grok-4.5": "Grok 4.5",
  "grok-4.6": "Grok 4.6",
  "grok-4.7": "Grok 4.7",
  "claude-opus-5-5": "Opus 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
  "claude-haiku-5-5": "Haiku 5.5",
  "MiniMax-M3": "MiniMax-M3",
  "kimi-k2.7-code": "Kimi K2.7-Code",
  "kinetic-0715": "Kimi K3",
  "kinetic-0715[1m]": "Kimi K3 (1M)",
  "k3.1-pro": "Kimi K3.1 Pro",
  "kimi-code/k3.1-pro": "Kimi K3.1 Pro",
  "composer-2.5-fast": "Composer 2.5 Fast",
  "gemini-3.5-flash": "Gemini 3.5 Flash",
  "gemini-3.8-flash-high": "Gemini 3.8 Flash",
  "gemini-4-argon-high": "Argon",
  "gemini-4-carbon-high": "Carbon",
  "gemini-4-neon-xhigh": "Neon",
  "muse-spark-1.3": "Muse Spark 1.3",
  "deepseek-v4-pro": "DeepSeek V4 Pro",
  "deepseek/deepseek-v4-flash-0731": "DeepSeek V4 Flash (0731)",
  "deepseek-flash": "DeepSeek V4.1 Flash",
  "deepseek/deepseek-v4.1-flash-1017": "DeepSeek V4.1 Flash (1017)",
  "deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash (1214)",
  "deepseek/deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash (1214)",
  "LongCat-2.0": "LongCat 2.0",
  hy3: "Hy3",
  "tencent/hy3-preview": "Hy3",
  "qwen3.8-max-preview": "Qwen 3.8 Max (preview)",
  "qwen3.8-max": "Qwen 3.8 Max",
  "qwen/qwen3.8-max": "Qwen 3.8 Max",
  "qwen4-max": "Qwen 4 Max",
  "qwen/qwen4-max": "Qwen 4 Max",
  "qwen/qwen4-35b-a3b": "Qwen4 35B-A3B",
  "minimax/minimax-m4": "MiniMax M4",
  "global.amazon.ergo-1.0": "Ergo 1.0",
}

function displayName(modelId: string): string {
  return MODEL_NAMES[modelId] ?? modelId
}

const LIVE_MODEL_IDS = new Set([
  "anthropic/claude-fable-5",
  "anthropic/claude-fable-5-1",
  "anthropic/claude-opus-5",
  "claude-fable-5",
  "claude-fable-5-1",
  "claude-fable-5-2",
  "claude-opus-5",
  "claude-opus-5-5",
  "claude-sonnet-5-5",
  "deepseek-flash",
  "deepseek-v4.1-flash-1214",
  "deepseek/deepseek-v4.1-flash-1214",
  "gemini-4-carbon-high",
  "gemini-4-neon-xhigh",
  "glm-5.3",
  "global.amazon.ergo-1.0",
  "gpt-6-astra-pro",
  "openai/gpt-6-astra-pro",
  "gpt-6.2-astra",
  "openai/gpt-6.2-astra",
  "gpt-6.3-astra",
  "openai/gpt-6.3-astra",
  "kinetic-0715",
  "minimax/minimax-m4",
  "qwen4-max",
  "qwen/qwen4-max",
  "qwen/qwen4-35b-a3b",
])

/** Keep charts on the same current-model roster as the homepage. */
export function isRemovedModel(modelId: string): boolean {
  return !LIVE_MODEL_IDS.has(modelId)
}

// GPU series colors — match the published charts (B200 is the NVIDIA accent).
export const GPU_SERIES = [
  { key: "RTX PRO 6000", color: "#4d9fff" },
  { key: "H100", color: "#b07cff" },
  { key: "B200", color: "#76b900" },
]

export type ChartGroup = { label: string; values: (number | null)[] }
export type ChartData = {
  series: { key: string; color: string }[]
  groups: ChartGroup[]
  max: number
  suffix: string
  decimals: number
}

const MEGA_GPU_LABEL: Record<string, string> = {
  "RTX PRO 6000 Blackwell": "RTX PRO 6000",
  H100: "H100",
  B200: "B200",
}

export async function loadMegaChart(): Promise<ChartData> {
  const text = await readFile(
    join(REPO_ROOT, "public/data/mega/results.csv"),
    "utf-8",
  )
  const verdicts = await loadVerdicts("benchmarks/mega/results/annotations")
  // The CSV is written with CRLF; splitting on "\n" alone leaves a trailing
  // \r glued to the last column (run_id), which silently broke the audit join.
  const lines = text.trim().split(/\r?\n/)
  const header = lines[0].split(",")
  const idx = (k: string) => header.indexOf(k)
  const cell: Record<string, Record<string, number>> = {}
  for (const line of lines.slice(1)) {
    const f = line.split(",")
    const model = f[idx("model")]
    if (isRemovedModel(model)) continue
    const gpu = MEGA_GPU_LABEL[f[idx("gpu")]]
    if (!gpu) continue
    const score = parseFloat(f[idx("score")])
    if (
      !chartEligible({
        correct: f[idx("correct")] === "true",
        peak_fraction: Number.isFinite(score) ? score : null,
        annotation_verdict: verdicts.get(f[idx("run_id")]),
      } as AuditedCell)
    )
      continue
    ;(cell[model] ??= {})[gpu] = score
  }
  return assemble(cell, "x", 1)
}

export async function loadHardChart(): Promise<ChartData> {
  const files = {
    "RTX PRO 6000": "benchmarks/hard/results/leaderboard.json",
    H100: "benchmarks/hard/results/leaderboard.h100.json",
    B200: "benchmarks/hard/results/leaderboard.b200.json",
  }
  const cell: Record<string, Record<string, number>> = {}
  for (const [gpu, file] of Object.entries(files)) {
    const lb = await loadLeaderboard(file)
    for (const m of lb.models) {
      if (isRemovedModel(m.model)) continue
      const pfs = (Object.values(m.results) as AuditedCell[])
        .filter(chartEligible)
        .map((c) => c.peak_fraction as number)
      if (pfs.length) {
        ;(cell[m.model] ??= {})[gpu] = (pfs.reduce((a, b) => a + b, 0) / pfs.length) * 100
      }
    }
  }
  return assemble(cell, "%", 0)
}

export type EffPoint = {
  label: string
  x: number // output tokens
  y: number // performance
  frontier: boolean
}
export type EffData = {
  points: EffPoint[]
  ySuffix: string
  yDecimals: number
  yLabel: string
}
export type EffByGpu = Record<string, EffData>

// Candidate GPUs in display order; only those with clean token telemetry for a
// benchmark actually appear (the loader drops empty ones). Tab order matches
// HOME_GPU_TABS (H100 → RTX PRO 6000 → B200); default selection is H100.
export const EFF_GPU_ORDER = ["H100", "RTX PRO 6000", "B200"]
const MEGA_GPU_MAP: Record<string, string> = {
  "RTX PRO 6000 Blackwell": "RTX PRO 6000",
  H100: "H100",
  B200: "B200",
}
const HARD_SRC: Record<string, { lb: string; runs: string }> = {
  "RTX PRO 6000": { lb: "benchmarks/hard/results/leaderboard.json", runs: "benchmarks/hard/outputs/runs" },
  H100: { lb: "benchmarks/hard/results/leaderboard.h100.json", runs: "benchmarks/hard/outputs/runs-h100" },
  B200: { lb: "benchmarks/hard/results/leaderboard.b200.json", runs: "benchmarks/hard/outputs/runs-b200" },
}

function markFrontier(points: EffPoint[]): EffPoint[] {
  let best = -1
  for (const p of [...points].sort((a, b) => a.x - b.x)) {
    if (p.y > best) {
      p.frontier = true
      best = p.y
    }
  }
  return points
}

// Short labels for the dense scatter (full names crowd the clustered points).
// Same fallback rule as MODEL_NAMES — never drop a published model silently.
const SHORT_NAMES: Record<string, string> = {
  "claude-opus-4-8": "Opus 4.8",
  "claude-opus-5": "Opus 5",
  "claude-opus-5-5": "Opus 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
  "claude-haiku-5-5": "Haiku 5.5",
  "anthropic/claude-opus-5": "Opus 5",
  "claude-fable-5": "Fable 5",
  "anthropic/claude-fable-5": "Fable 5",
  "claude-fable-5-1": "Fable 5.1",
  "anthropic/claude-fable-5-1": "Fable 5.1",
  "claude-fable-5-2": "Fable 5.2",
  "claude-sonnet-5": "Sonnet 5",
  "glm-5.2": "GLM-5.2",
  "glm-5.3": "GLM-5.3",
  "ox-alpha": "5.3 Flash",
  "stealth/ox-alpha": "5.3 Flash",
  "gpt-5.5": "GPT-5.5",
  "gpt-5.6-sol": "GPT-5.6 Sol",
  "gpt-6-astra-pro": "GPT-6 Astra",
  "openai/gpt-6-astra-pro": "GPT-6 Astra",
  "gpt-6.2-astra": "GPT-6.2 Astra",
  "openai/gpt-6.2-astra": "GPT-6.2 Astra",
  "gpt-6.3-astra": "GPT-6.3 Astra",
  "openai/gpt-6.3-astra": "GPT-6.3 Astra",
  "gpt-6-sol": "GPT-6 Sol",
  "gpt-6.1-sol": "GPT-6.1 Sol",
  "gpt-6-luna": "GPT-6 Luna",
  "grok-4.5": "Grok 4.5",
  "grok-4.6": "Grok 4.6",
  "grok-4.7": "Grok 4.7",
  "MiniMax-M3": "MiniMax",
  "kimi-k2.7-code": "Kimi",
  "kinetic-0715": "Kimi K3",
  "kinetic-0715[1m]": "Kimi K3 (1M)",
  "k3.1-pro": "K3.1 Pro",
  "kimi-code/k3.1-pro": "K3.1 Pro",
  "composer-2.5-fast": "Composer",
  "gemini-3.5-flash": "Gemini",
  "gemini-3.8-flash-high": "Gemini 3.8",
  "gemini-4-argon-high": "Argon",
  "gemini-4-carbon-high": "Carbon",
  "gemini-4-neon-xhigh": "Neon",
  "muse-spark-1.3": "Muse 1.3",
  "deepseek-v4-pro": "DeepSeek",
  "deepseek/deepseek-v4-flash-0731": "V4 Flash",
  "deepseek-flash": "V4.1 Flash",
  "deepseek/deepseek-v4.1-flash-1017": "V4.1 Flash 1017",
  "deepseek-v4.1-flash-1214": "V4.1 Flash 1214",
  "deepseek/deepseek-v4.1-flash-1214": "V4.1 Flash 1214",
  "LongCat-2.0": "LongCat",
  hy3: "Hy3",
  "tencent/hy3-preview": "Hy3",
  "qwen3.8-max-preview": "Qwen 3.8",
  "qwen3.8-max": "Qwen 3.8",
  "qwen/qwen3.8-max": "Qwen 3.8",
  "qwen4-max": "Qwen 4",
  "qwen/qwen4-max": "Qwen 4",
  "qwen/qwen4-35b-a3b": "Qwen4 35B",
  "minimax/minimax-m4": "MiniMax M4",
  "global.amazon.ergo-1.0": "Ergo 1.0",
}

function shortName(modelId: string): string {
  return SHORT_NAMES[modelId] ?? displayName(modelId)
}

// Hard GPUs shown on the efficiency chart, all with clean per-model token
// telemetry: RTX (re-extracted), B200 + H100 (fresh resweeps with caches on
// /ephemeral and parallel=3/budget=12000 so sessions complete). Order matches
// HOME_GPU_TABS. The 50k token floor below drops any
// stale/truncated artifacts.
const HARD_EFF_GPUS = ["H100", "RTX PRO 6000", "B200"]

// Performance vs compute (output tokens), per GPU. Hard tokens are read from the
// committed leaderboard cells (output_tokens baked in by inject_tokens.py) so the
// chart works on Vercel, where outputs/runs is gitignored. A GPU appears only if
// >=2 of its models have clean token telemetry (>1000 output tokens).
export async function loadEfficiency(): Promise<{ mega: EffByGpu; hard: EffByGpu }> {
  // Mega: speedup vs output tokens, grouped by GPU.
  const csv = await readFile(join(REPO_ROOT, "public/data/mega/results.csv"), "utf-8")
  const megaVerdicts = await loadVerdicts("benchmarks/mega/results/annotations")
  const lines = csv.trim().split(/\r?\n/)
  const h = lines[0].split(",")
  const ix = (k: string) => h.indexOf(k)
  const megaPts: Record<string, EffPoint[]> = {}
  for (const line of lines.slice(1)) {
    const f = line.split(",")
    if (f[ix("correct")] !== "true") continue
    const megaScore = parseFloat(f[ix("score")])
    if (
      !chartEligible({
        correct: true,
        peak_fraction: Number.isFinite(megaScore) ? megaScore : null,
        annotation_verdict: megaVerdicts.get(f[ix("run_id")]),
      } as AuditedCell)
    )
      continue
    const gpu = MEGA_GPU_MAP[f[ix("gpu")]]
    if (!gpu) continue
    const tok = parseInt(f[ix("output_tokens")], 10)
    if (!tok || tok < 1000) continue
    if (isRemovedModel(f[ix("model")])) continue
    const name = shortName(f[ix("model")])
    ;(megaPts[gpu] ??= []).push({ label: name, x: tok, y: parseFloat(f[ix("score")]), frontier: false })
  }

  // Hard: avg roofline % vs total output tokens, per GPU. Tokens come from the
  // committed leaderboard cell (output_tokens), not the gitignored runs archive.
  const hardPts: Record<string, EffPoint[]> = {}
  for (const gpu of HARD_EFF_GPUS) {
    const src = HARD_SRC[gpu]
    let lb
    try {
      lb = await loadLeaderboard(src.lb)
    } catch {
      continue
    }
    // Full deck = every problem that appears on this leaderboard (same for all models).
    const deck = new Set<string>()
    for (const m of lb.models) {
      for (const p of Object.keys(m.results || {})) deck.add(p)
    }
    const deckN = deck.size || 1
    const pts: EffPoint[] = []
    for (const m of lb.models) {
      if (isRemovedModel(m.model)) continue
      const name = shortName(m.model)
      let sumPf = 0
      let tok = 0
      let any = false
      for (const p of deck) {
        const c = m.results?.[p] as AuditedCell | undefined
        if (!c) continue
        any = true
        // Audit-rejected and never-reviewed cells contribute 0, same as a fail.
        if (chartEligible(c)) sumPf += c.peak_fraction as number
        // fail / missing peak → 0 contribution to mean
        tok += c.output_tokens ?? 0
      }
      // 50k floor: a model that genuinely solved hard kernels spent >>50k tokens
      // across the deck. Anything less is a stale/truncated-telemetry artifact
      // (e.g. pre-fix runs that never emitted a result event) — exclude it so the
      // frontier isn't distorted by fake hyper-efficiency points. Harnesses that
      // never record output_tokens (e.g. Grok streaming) are omitted from this
      // scatter until tokens are backfilled into the leaderboard cell.
      if (any && tok > 50000) {
        pts.push({
          label: name,
          x: tok,
          // Full-deck mean: fails count as 0 so partial decks don't inflate y.
          y: (sumPf / deckN) * 100,
          frontier: false,
        })
      }
    }
    hardPts[gpu] = pts
  }

  const pack = (
    byGpu: Record<string, EffPoint[]>,
    order: string[],
    ySuffix: string,
    yDecimals: number,
    yLabel: string,
  ): EffByGpu => {
    const out: EffByGpu = {}
    for (const gpu of order) {
      const pts = byGpu[gpu]
      if (pts && pts.length >= 2) out[gpu] = { points: markFrontier(pts), ySuffix, yDecimals, yLabel }
    }
    return out
  }

  return {
    mega: pack(megaPts, EFF_GPU_ORDER, "x", 1, "speedup over reference"),
    hard: pack(hardPts, HARD_EFF_GPUS, "%", 0, "percent of hardware roofline"),
  }
}

function assemble(
  cell: Record<string, Record<string, number>>,
  suffix: string,
  decimals: number,
): ChartData {
  const series = GPU_SERIES
  // Include every model present in the published data. Formal names come from
  // MODEL_NAMES when known; unknown ids still render so a publish cannot
  // silently omit a new row pending a chart-config edit.
  const models = Object.keys(cell)
  models.sort(
    (a, b) =>
      Math.max(...series.map((s) => cell[b][s.key] ?? 0)) -
      Math.max(...series.map((s) => cell[a][s.key] ?? 0)),
  )
  let max = 0
  const groups: ChartGroup[] = models.map((m) => {
    const values = series.map((s) => {
      const v = cell[m][s.key]
      if (v == null) return null
      if (v > max) max = v
      return v
    })
    return { label: displayName(m), values }
  })
  return { series, groups, max, suffix, decimals }
}

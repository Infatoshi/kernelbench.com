import type { Metadata } from "next"
import Link from "next/link"
import { BENCH_LABELS } from "@/app/_lib/models"
import {
  buildSiteAuditSummary,
  COMPARISON_PAGE_PATH,
  COMPARISON_PAGE_UPDATED,
  SITE_URL,
  TRACES_HF,
} from "@/app/_lib/seo.server"
import { PageHead } from "@/app/_components/page-head"

export const metadata: Metadata = {
  title: "kernelbench.com vs Stanford KernelBench — Which Leaderboard Is Live?",
  description:
    "Direct comparison of kernelbench.com, Stanford KernelBench (2024), and Stanford/Meta FAIR KernelBench-Verified (2026): live update dates, evaluated frontier models, workloads, hardware, and reward-hack auditing.",
  alternates: { canonical: COMPARISON_PAGE_PATH },
  openGraph: {
    title: "kernelbench.com vs Stanford KernelBench · kernelbench.com",
    description:
      "Which KernelBench leaderboard is actively updated today? Verified dates, model rosters, workloads, and audit protocols comparing kernelbench.com against Stanford KernelBench and KernelBench-Verified.",
    url: `${SITE_URL}${COMPARISON_PAGE_PATH}`,
  },
}

function fmtIsoDate(iso: string): string {
  const dt = new Date(iso)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toISOString().slice(0, 10)
}

export default async function KernelBenchVsStanfordPage() {
  const summary = await buildSiteAuditSummary()
  const latestBoardDate = fmtIsoDate(summary.generated)
  const pageUpdatedIso =
    new Date(summary.generated).getTime() > COMPARISON_PAGE_UPDATED.getTime()
      ? summary.generated
      : COMPARISON_PAGE_UPDATED.toISOString()

  const structuredData = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "BreadcrumbList",
        itemListElement: [
          { "@type": "ListItem", position: 1, name: "KernelBench Leaderboard", item: SITE_URL },
          {
            "@type": "ListItem",
            position: 2,
            name: "kernelbench.com vs Stanford KernelBench",
            item: `${SITE_URL}${COMPARISON_PAGE_PATH}`,
          },
        ],
      },
      {
        "@type": "Article",
        "@id": `${SITE_URL}${COMPARISON_PAGE_PATH}#article`,
        headline: "kernelbench.com vs Stanford KernelBench: Which KernelBench Leaderboard Is Live?",
        description:
          "Factual comparison with verified dates between the live audited kernelbench.com leaderboard, Stanford Scaling Intelligence Lab's original KernelBench (Dec 2024), and Stanford/Meta FAIR's KernelBench-Verified (2026).",
        datePublished: "2026-12-06T00:00:00Z",
        dateModified: pageUpdatedIso,
        author: {
          "@type": "Person",
          name: "Elliot Arledge",
          url: "https://elliotarledge.com",
        },
        publisher: {
          "@type": "Person",
          name: "Elliot Arledge",
          url: "https://elliotarledge.com",
        },
        mainEntityOfPage: `${SITE_URL}${COMPARISON_PAGE_PATH}`,
      },
      {
        "@type": "FAQPage",
        "@id": `${SITE_URL}${COMPARISON_PAGE_PATH}#faq`,
        mainEntity: [
          {
            "@type": "Question",
            name: "Which KernelBench leaderboard is actively updated right now?",
            acceptedAnswer: {
              "@type": "Answer",
              text: `kernelbench.com is the actively updated leaderboard (latest board publish: ${latestBoardDate}), tracking ${summary.liveModelCount} live frontier coding agents across ${summary.auditedSessions} audited active sessions on RTX PRO 6000 Blackwell and H100 PCIe. Stanford's original Kernelsseum L40S leaderboard was last modified on 2024-12-03, and Stanford/Meta FAIR's KernelBench-Verified leaderboard page was last modified on 2026-10-17 with 7 mid-2026 models (its evaluation repo last pushed 2026-07-17).`,
            },
          },
          {
            "@type": "Question",
            name: "Is kernelbench.com affiliated with Stanford KernelBench or Meta FAIR?",
            acceptedAnswer: {
              "@type": "Answer",
              text: "No. kernelbench.com is an independent benchmark and open evidence archive built and maintained by Elliot Arledge. Stanford KernelBench (ScalingIntelligence/KernelBench) and KernelBench-Verified (facebookresearch/kernel_bench_verified) are separate academic and Meta FAIR research projects.",
            },
          },
          {
            "@type": "Question",
            name: "How do the workloads and scoring differ between kernelbench.com and Stanford KernelBench?",
            acceptedAnswer: {
              "@type": "Answer",
              text: "Stanford KernelBench and KernelBench-Verified evaluate single-shot or fixed-budget LLM generation across 250 PyTorch operator tasks (Levels 1-3) measured by speedup over PyTorch (with TF32 baselines and four hidden distributions in Verified). kernelbench.com evaluates long-running autonomous coding agents with full compiler and Nsight Compute access on real inference engine workloads (Kimi-Linear Decode megakernel, GLM-5.3 Fused MoE, DeepSeek NSA, MegaQwen Decode), requiring sequential idle-GPU isolated regrades and mandatory per-run manual/subagent reward-hack audit YAMLs.",
            },
          },
        ],
      },
    ],
  }

  return (
    <div className="space-y-6">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(structuredData) }}
      />

      <PageHead
        kicker="Disambiguation · Verified Dates"
        title="kernelbench.com vs Stanford KernelBench"
        sub={
          <>
            Which KernelBench leaderboard is live today?{" "}
            <strong>kernelbench.com</strong> is actively maintained (latest publish:{" "}
            <strong className="tabular">{latestBoardDate}</strong>, {summary.liveModelCount} live
            frontier models, {summary.auditedSessions} audited active sessions). Stanford&apos;s
            original leaderboard and the Meta FAIR / Stanford KernelBench-Verified snapshot are
            separate academic projects with older model rosters.
          </>
        }
        notes={
          <p>
            <strong>Independence notice.</strong> kernelbench.com is built and maintained
            independently by{" "}
            <a href="https://elliotarledge.com" target="_blank" rel="noreferrer">
              Elliot Arledge
            </a>
            . It is not affiliated with Stanford University&apos;s Scaling Intelligence Lab or Meta
            FAIR. Dates below come directly from live repository push timestamps, HTTP{" "}
            <code>Last-Modified</code> headers, and published board manifests.
          </p>
        }
      />

      <section className="chart-panel" aria-labelledby="cmp-table-heading">
        <div className="chart-panel-head">
          <h2 id="cmp-table-heading" className="chart-panel-title">
            Side-by-side status and methodology
          </h2>
          <span className="panel-note">dates verified from primary sources</span>
        </div>
        <div className="cmp-table-wrap">
          <table className="cmp-table">
            <thead>
              <tr>
                <th>Dimension</th>
                <th>kernelbench.com (this board)</th>
                <th>Stanford KernelBench (original)</th>
                <th>KernelBench-Verified (Meta FAIR / Stanford)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Maintainer</th>
                <td>Elliot Arledge (independent)</td>
                <td>Stanford Scaling Intelligence Lab</td>
                <td>Meta FAIR &amp; Stanford University</td>
              </tr>
              <tr>
                <th>Board status</th>
                <td>
                  <span className="status-pill status-pill-good">live · active</span>
                </td>
                <td>
                  <span className="status-pill status-pill-muted">static 2024 snapshot</span>
                </td>
                <td>
                  <span className="status-pill status-pill-muted">2026 paper snapshot</span>
                </td>
              </tr>
              <tr>
                <th>Latest verified dates</th>
                <td className="tabular">
                  Board updated <strong>{latestBoardDate}</strong>; active Mega &amp; CUDA sweeps
                  ongoing (Hard archive frozen 2026-11-23)
                </td>
                <td className="tabular">
                  Blog &amp; Kernelsseum board: 2024-12-03; HF dataset: 2025-07-21; GitHub repo
                  last pushed 2026-03-24
                </td>
                <td className="tabular">
                  Repo created 2026-06-15, last pushed 2026-07-17; leaderboard page{" "}
                  <code>Last-Modified</code>: 2026-10-17
                </td>
              </tr>
              <tr>
                <th>Evaluated models</th>
                <td>
                  {summary.liveModelCount} live late-2026 frontier coding agents (Fable 5.2, Opus
                  5.5, GPT-6.2, Gemini 4 Neon, Qwen 4 Max, MiniMax M4, Ergo 1.0, etc.)
                </td>
                <td>2024-era LLMs on L40S per-problem rankings</td>
                <td>
                  7 mid-2026 models (GPT-5.5, Claude Opus 4.8 &amp; 4.7, Sonnet 4.6, Gemini 3.1
                  Pro, Gemini 3 Flash, Kimi K2.6)
                </td>
              </tr>
              <tr>
                <th>Evaluation regime</th>
                <td>
                  Long-running autonomous coding agents in isolated containers with compiler,
                  profiler (<code>ncu</code>), and unlimited wall-clock
                </td>
                <td>Automated PyTorch-to-CUDA generation across 250 L1-L3 tasks</td>
                <td>Automated PyTorch-to-CUDA generation across L1-L3 with TF32 baseline</td>
              </tr>
              <tr>
                <th>Workloads &amp; metrics</th>
                <td>
                  <strong>Mega</strong>: full-model Kimi-Linear Decode megakernel speedup vs
                  optimized PyTorch. <strong>CUDA</strong>: pure-CUDA GLM-5.3 Fused MoE, DeepSeek
                  NSA (ms), MegaQwen Decode (% hardware roofline)
                </td>
                <td>250 PyTorch ops (Levels 1-3); fast_p speedup over PyTorch eager</td>
                <td>
                  L1-L3 PyTorch ops; geomean speedup over TF32 PyTorch + peak GPU memory efficiency
                </td>
              </tr>
              <tr>
                <th>Hardware</th>
                <td>NVIDIA RTX PRO 6000 Blackwell (sm_120a) &amp; H100 PCIe</td>
                <td>NVIDIA L40S (Kernelsseum) / H100</td>
                <td>NVIDIA H100 / paper evaluation hardware</td>
              </tr>
              <tr>
                <th>Anti-cheat &amp; auditing</th>
                <td>
                  Sequential idle-GPU isolated regrade plus mandatory per-cell manual/subagent audit
                  YAML inspecting kernel source &amp; full agent transcript ({summary.flaggedSessions}{" "}
                  flagged runs excluded and kept public)
                </td>
                <td>Automated correctness check on benchmark test inputs</td>
                <td>
                  4-distribution hidden test suite (original, 3x, 0.01x, negated) + input-blind
                  prompts on 4 tasks
                </td>
              </tr>
              <tr>
                <th>Open artifacts</th>
                <td>
                  Redacted CUDA source, per-shape rooflines, audit YAMLs,{" "}
                  <Link href="/data/models.json">models.json</Link>, and raw HF agent transcripts (
                  <a href={TRACES_HF.mega} target="_blank" rel="noreferrer">
                    Mega
                  </a>
                  ,{" "}
                  <a href={TRACES_HF.cuda} target="_blank" rel="noreferrer">
                    CUDA
                  </a>
                  )
                </td>
                <td>
                  <a
                    href="https://github.com/ScalingIntelligence/KernelBench"
                    target="_blank"
                    rel="noreferrer"
                  >
                    ScalingIntelligence/KernelBench
                  </a>{" "}
                  &amp;{" "}
                  <a
                    href="https://scalingintelligence.stanford.edu/KernelBenchLeaderboard/"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Kernelsseum
                  </a>
                </td>
                <td>
                  <a
                    href="https://github.com/facebookresearch/kernel_bench_verified"
                    target="_blank"
                    rel="noreferrer"
                  >
                    facebookresearch/kernel_bench_verified
                  </a>{" "}
                  &amp;{" "}
                  <a
                    href="https://scalingintelligence.stanford.edu/kernelbenchverifiedleaderboard/"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Verified Leaderboard
                  </a>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="home-method-grid" aria-label="Key takeaways and current live leaders">
        <div className="home-method-card">
          <h2 className="home-method-h">When to use each project</h2>
          <p className="home-method-p">
            Use <strong>kernelbench.com</strong> when you want current frontier coding-agent
            rankings on real inference engine kernels (fused MoE, sparse attention, full-model
            decode megakernels), verifiable hardware roofline numbers on Blackwell and H100, and
            full source code plus raw agent traces audited for reward hacking.
          </p>
          <p className="home-method-p">
            Cite <strong>Stanford KernelBench</strong> (2024) or{" "}
            <strong>KernelBench-Verified</strong> (Meta FAIR / Stanford, 2026) when referencing the
            250-task academic PyTorch-to-CUDA benchmark suite, its TF32 baseline correction, or its
            four-distribution hidden test methodology.
          </p>
          <p className="home-method-p">
            Note on aggregators: third-party sites such as BenchLM currently mirror historical
            snapshots of the deprecated <code>Hard</code> deck (retired 2026-11-23). Live{" "}
            <strong>Mega</strong> and <strong>CUDA</strong> results publish directly on{" "}
            <Link href="/">kernelbench.com</Link> and{" "}
            <a href="/llms.txt">kernelbench.com/llms.txt</a>.
          </p>
        </div>

        <div className="home-method-card">
          <h2 className="home-method-h">
            Live kernelbench.com leaders ({latestBoardDate})
          </h2>
          <ul className="home-leader-list">
            {summary.problemLeaders.map((p) => (
              <li key={`${p.bench}:${p.problem}`} className="home-leader-item">
                <span className="home-leader-prob">
                  {BENCH_LABELS[p.bench]} · {p.problemName}
                </span>
                <span className="home-leader-val tabular">
                  <Link href={`/models/${p.modelSlug}`} className="no-underline">
                    <strong>{p.modelName}</strong>
                  </Link>{" "}
                  {p.runUrl ? <Link href={p.runUrl}>{p.metric}</Link> : p.metric}
                </span>
              </li>
            ))}
          </ul>
          <p className="home-method-links">
            <Link href="/">Live KernelBench Leaderboard</Link>
            {" · "}
            <Link href="/models">Ranked models ({summary.liveModelCount} live)</Link>
            {" · "}
            <Link href="/runs">Audited run index</Link>
            {" · "}
            <a href="/llms.txt">llms.txt</a>
          </p>
        </div>
      </section>
    </div>
  )
}

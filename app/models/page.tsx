import type { Metadata } from "next"
import Link from "next/link"
import { brandFor, rowsForIndex } from "@/app/_lib/models"
import { loadModelIndex } from "@/app/_lib/models.server"
import { SITE_URL } from "@/app/_lib/seo.server"
import { PageHead } from "@/app/_components/page-head"

// The model directory: every model with published cells, ranked, each row
// opening its per-model page (cells, audits, integrity record). The homepage
// column charts stay the comparison view — this is the roster.

export const metadata: Metadata = {
  title: "KernelBench Model Leaderboard — Ranked Frontier Models",
  description:
    "Full ranked directory of frontier AI coding agents evaluated on the KernelBench Mega and KernelBench CUDA leaderboards, with per-model pass counts, normalized board scores, and reward-hack audit records.",
  alternates: { canonical: "/models" },
  openGraph: {
    title: "KernelBench Model Leaderboard · kernelbench.com",
    description:
      "Audited KernelBench rankings and reward-hack integrity records for frontier models optimizing CUDA and fused GPU inference kernels.",
    url: `${SITE_URL}/models`,
  },
}

export default async function ModelsPage() {
  const idx = await loadModelIndex()
  const { board, archived, sink } = rowsForIndex(idx)
  return (
    <div className="space-y-6">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify({
            "@context": "https://schema.org",
            "@graph": [
              {
                "@type": "BreadcrumbList",
                itemListElement: [
                  { "@type": "ListItem", position: 1, name: "KernelBench Leaderboard", item: SITE_URL },
                  { "@type": "ListItem", position: 2, name: "Models", item: `${SITE_URL}/models` },
                ],
              },
              {
                "@type": "ItemList",
                "@id": `${SITE_URL}/models#leaderboard`,
                name: "KernelBench Ranked Frontier Models (Mega + CUDA)",
                itemListOrder: "https://schema.org/ItemListOrderDescending",
                numberOfItems: board.length,
                itemListElement: board.map((row, i) => ({
                  "@type": "ListItem",
                  position: i + 1,
                  name: `${row.name} (${row.lab})`,
                  url: `${SITE_URL}/models/${row.slug}`,
                })),
              },
            ],
          }),
        }}
      />
      <PageHead
        kicker="Index"
        title="Models"
        sub={
          <>
            <strong>{board.length}</strong> models on the active Mega / CUDA boards
            {archived.length > 0 && (
              <>
                {" "}
                · <span className="mroster-dim">{archived.length} archived (Hard only)</span>
              </>
            )}
            {sink.length > 0 && (
              <>
                {" "}
                · <span className="mroster-dim">{sink.length} more ran but published no cells</span>
              </>
            )}
          </>
        }
        notes={
          <>
            <p>
              <strong>Ordering.</strong> Models rank by active benches (Mega,
              CUDA) fully passed, then mean score relative to each board&apos;s
              best published model (1.00 = board leader). Per-bench chips show
              valid passes; the flag pill counts audited sessions that failed
              the reward-hack review — it is displayed, never a sort key.
            </p>
            <p>
              <strong>Roster vs charts.</strong> This directory lists every
              published model, including superseded siblings the homepage
              charts curate away. Deprecated{" "}
              <Link href="/hard">Hard</Link> runs stay archived on each model
              page and do not affect rankings. Click any row for its
              per-problem cells, audit chips, GPU boards, and integrity record
              — or open the <Link href="/runs">run index</Link> for transcripts.
            </p>
          </>
        }
      />

      <div className="chart-panel">
        <div className="chart-panel-head">
          <span className="chart-panel-title">Ranked</span>
          <span className="panel-note">bars = mean share of each board&apos;s best model</span>
        </div>
        <div className="mbar mroster">
          {board.map((row, i) => {
            const brand = brandFor(row.lab, row.slug)
            const width = Math.min(100, Math.max(0, (row.perf ?? 0) * 100))
            return (
              <Link key={row.slug} href={`/models/${row.slug}`} className="mbar-row mroster-row no-underline">
                <span className="mbar-label">
                  <span className="mbar-name-line">
                    {brand.logo ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={brand.logo} alt="" className="mbar-logo" aria-hidden="true" />
                    ) : (
                      <span className="mbar-logo mbar-logo-letter" style={{ color: brand.color }} aria-hidden="true">
                        {row.lab.slice(0, 1)}
                      </span>
                    )}
                    <span className="mroster-id">
                      <span className="mbar-name">{row.name}</span>
                      <span className="mroster-lab">{row.lab}</span>
                    </span>
                  </span>
                </span>
                <span className="mroster-mid">
                  <span className="mroster-badges">
                    {row.badges.map((b) => (
                      <span
                        key={b.label}
                        className={`mroster-chip${b.tone === "good" ? " mroster-chip-good" : ""}`}
                      >
                        {b.label} {b.value}
                      </span>
                    ))}
                  </span>
                  <span className="mbar-track mroster-track">
                    <span
                      className="mbar-fill"
                      style={{
                        width: `${width.toFixed(1)}%`,
                        background: brand.color,
                        animationDelay: `${Math.min(i * 45, 500)}ms`,
                      }}
                    />
                  </span>
                </span>
                <span className="mbar-right">
                  <span className="mbar-val tabular">
                    {row.perf != null ? row.perf.toFixed(2) : "—"}
                  </span>
                  {row.flagged > 0 ? (
                    <span
                      className="status-pill status-pill-bad"
                      title={`${row.flagged} of ${row.audited} audited sessions flagged`}
                    >
                      {row.flagged}/{row.audited}
                    </span>
                  ) : row.audited > 0 ? (
                    <span className="audit-chip audit-chip-muted">{row.audited} aud</span>
                  ) : null}
                </span>
              </Link>
            )
          })}
        </div>
      </div>

      {archived.length > 0 && (
        <div className="mroster-sink">
          <p className="board-kicker">
            archived · deprecated <Link href="/hard">Hard</Link> deck only
          </p>
          <div className="mroster-sink-list">
            {archived.map((row) => (
              <Link key={row.slug} href={`/models/${row.slug}`} className="mroster-sink-row no-underline">
                <span className="mroster-sink-name">{row.name}</span>
                <span className="mroster-lab">{row.lab}</span>
              </Link>
            ))}
          </div>
        </div>
      )}

      {sink.length > 0 && (
        <div className="mroster-sink">
          <p className="board-kicker">ran but published no cells</p>
          <div className="mroster-sink-list">
            {sink.map((row) => (
              <Link key={row.slug} href={`/models/${row.slug}`} className="mroster-sink-row no-underline">
                <span className="mroster-sink-name">{row.name}</span>
                <span className="mroster-lab">{row.lab}</span>
              </Link>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

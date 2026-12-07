import type { MetadataRoute } from "next"
import { loadAllModelIndex, RETIRED_MODEL_SLUGS } from "./_lib/models.server"
import {
  collectPublicRunEntries,
  COMPARISON_PAGE_PATH,
  COMPARISON_PAGE_UPDATED,
  HARD_DEPRECATED_DATE,
  latestModelTimestamp,
  SITE_URL,
} from "./_lib/seo.server"

export default async function sitemap(): Promise<MetadataRoute.Sitemap> {
  const idx = await loadAllModelIndex()
  const parsedDate = idx.generated ? new Date(idx.generated) : new Date()
  const siteLastMod = Number.isNaN(parsedDate.getTime()) ? new Date() : parsedDate
  const comparisonLastMod =
    siteLastMod.getTime() > COMPARISON_PAGE_UPDATED.getTime()
      ? siteLastMod
      : COMPARISON_PAGE_UPDATED

  const staticEntries: MetadataRoute.Sitemap = [
    {
      url: SITE_URL,
      lastModified: siteLastMod,
      changeFrequency: "daily",
      priority: 1.0,
    },
    {
      url: `${SITE_URL}/models`,
      lastModified: siteLastMod,
      changeFrequency: "daily",
      priority: 0.9,
    },
    {
      url: `${SITE_URL}/runs`,
      lastModified: siteLastMod,
      changeFrequency: "daily",
      priority: 0.85,
    },
    {
      url: `${SITE_URL}${COMPARISON_PAGE_PATH}`,
      lastModified: comparisonLastMod,
      changeFrequency: "weekly",
      priority: 0.85,
    },
    {
      url: `${SITE_URL}/llms.txt`,
      lastModified: siteLastMod,
      changeFrequency: "daily",
      priority: 0.75,
    },
    {
      url: `${SITE_URL}/llms-full.txt`,
      lastModified: siteLastMod,
      changeFrequency: "daily",
      priority: 0.7,
    },
    {
      url: `${SITE_URL}/hard`,
      lastModified: HARD_DEPRECATED_DATE,
      changeFrequency: "monthly",
      priority: 0.45,
    },
  ]

  const modelEntries: MetadataRoute.Sitemap = idx.models.map((m) => {
    const retired = RETIRED_MODEL_SLUGS.has(m.slug)
    return {
      url: `${SITE_URL}/models/${m.slug}`,
      lastModified: latestModelTimestamp(m, siteLastMod),
      changeFrequency: retired ? "monthly" : "weekly",
      priority: retired ? 0.5 : 0.8,
    }
  })

  const runEntries: MetadataRoute.Sitemap = collectPublicRunEntries(idx, siteLastMod).map((r) => ({
    url: `${SITE_URL}/runs/${r.gpu}/${r.runId}`,
    lastModified: r.lastModified,
    changeFrequency: r.bench === "hard" ? "yearly" : "monthly",
    priority: r.bench === "hard" ? 0.35 : 0.65,
  }))

  return [...staticEntries, ...modelEntries, ...runEntries]
}

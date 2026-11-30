# Exploratory Data Analysis Report: Google Play Store Apps

**Project:** Google Play Store Analytics (stage 03 of 4) · **Author:** Deepika Manikandan
**Data:** 9,656 unique apps (cleaned in stage 01), 8,195 with genuine user ratings · **Source notebook:** [`notebooks/03_exploratory_data_analysis.ipynb`](../notebooks/03_exploratory_data_analysis.ipynb)

**Method:** seven research questions, each answered with a visual and a non-parametric test (Mann–Whitney U, Kruskal–Wallis, Spearman ρ, χ²) reported **with an effect size**. All p-values are Holm-corrected across the 12 tests.

![EDA dashboard](figures/03_eda/11_eda_dashboard.png)

---

## Executive summary

The Google Play Store is a **winner-takes-most market**. Of 9,656 apps, the top 1% hold **49.5%** of all installs and the top 10% hold **88.1%**, while the bottom half shares **0.07%** (Gini = 0.93).

Success isn't random. Across 12 hypothesis tests (all significant after Holm correction), the factors most strongly linked to installs are:

1. **Active maintenance.** 57% of apps updated in the last month reach 1M+ installs, against 19% of apps untouched for two years (ρ = −0.33).
2. **Product depth.** Larger apps and higher version numbers go with more installs (ρ = +0.31 and +0.29). A 50–100 MB app is 4× as likely to pass 1M installs as an app under 5 MB.
3. **Free pricing.** The median free app has 100× the installs of the median paid app (rank-biserial r = −0.50, the largest effect found).
4. **Where you compete.** Category and genre explain a real share of installs (Cramér's V ≈ 0.22–0.29). Entertainment, Weather, Education and House & Home combine high demand per app with few competitors. Business and Medical are crowded with little demand per app.

**Ratings tell a different story.** They barely move with size, price or version (all effects |ρ| < 0.1). The only meaningful rating factors are update recency and genre. Quality perception and reach are driven by different things.

---

## Detailed findings

### F1. Extreme concentration (Q1)

![Lorenz curve of installs and most concentrated categories](figures/03_eda/02_market_concentration.png)
*Lorenz curve of installs and most concentrated categories*
- Gini coefficient of installs: **0.930**. The Lorenz curve stays almost flat until the 80th percentile.
- **Top 1%** of apps: 49.5% of installs. **Top 5%**: 81.7%. **Top 10%**: 88.1%. **Bottom 50%**: 0.07%.
- Even inside single categories, concentration stays high (Gini from 0.66 in Education to over 0.9 in the most concentrated ones). Every niche has its own giants.
- *Implication:* averages are misleading in this market. Medians and log scales are the right way to describe a "typical" app.

### F2. Under-served vs crowded categories (Q2)

![Category opportunity map: supply vs demand per app](figures/03_eda/03_category_opportunity_map.png)
*Category opportunity map: supply vs demand per app*
| Under-served (few apps, high demand) | Apps | Geo-mean installs | % 1M+ |
|---|---|---|---|
| Entertainment | 87 | ~2.2M | 84% |
| Education | 107 | ~505K | 58% |
| Weather | 79 | ~322K | 53% |
| House & Home | 73 | ~129K | 41% |

| Crowded (many apps, low demand) | Apps | Geo-mean installs | % 1M+ |
|---|---|---|---|
| Medical | 395 | ~1.8K | 5% |
| Business | 420 | ~2.2K | 16% |
| Lifestyle | 369 | ~12.8K | 23% |
| Family | 1,873 | ~36K | 30% |

Category is strongly linked to reaching 1M installs (χ², Cramér's V = 0.29) and to installs in general (Kruskal–Wallis ε² = 0.11, a medium effect).

### F3. Paid apps: slightly better rated, far less reached (Q3)

![Free vs paid: rating, reach and price bands](figures/03_eda/04_free_vs_paid.png)
*Free vs paid: rating, reach and price bands*
- **Ratings:** paid apps average 4.26★ vs 4.17★ for free apps. The effect is significant but **small** (r = +0.16).
- **Reach:** the median paid app has **1,000** installs vs **100,000** for free apps. This is a **medium-to-large** effect (r = −0.50), the strongest in the analysis. 55% of paid apps have 1,000 installs or fewer.
- **Price sweet spot:** among paid apps, the **$2–2.99** band has the highest median installs (10K). That's 20× the ≤$0.99 band (500). Ultra-cheap pricing doesn't buy reach. It more likely signals low-effort apps.

### F4. Category shifts ratings only slightly (Q4)

![Mean rating by category with 95% bootstrap CIs](figures/03_eda/05_rating_by_category_ci.png)
*Mean rating by category with 95% bootstrap CIs*
- Mean ratings range from **3.98★ (Dating)** to **4.36★ (Art & Design)**, but category explains only ~3% of rating variance (ε² = 0.029). Most category confidence intervals overlap.
- Users rate apps on the app itself, not on the category it sits in.

### F5. Maintenance is the strongest single signal (Q5)

![Popularity and rating by time since last update](figures/03_eda/06_update_recency.png)
*Popularity and rating by time since last update*
| Last update | % apps with 1M+ installs | Mean rating |
|---|---|---|
| ≤ 1 month | **57%** | **4.27★** |
| 1–3 months | 39% | 4.21★ |
| 3–6 months | 24% | 4.14★ |
| 6–12 months | 23% | 4.12★ |
| 1–2 years | 18% | 4.06★ |
| 2+ years | 19% | 4.05★ |

It's the **#1 factor for both installs (ρ = −0.33) and ratings (ρ = −0.18)**. The biggest drop comes within the first three months.

### F6. Size, version and audience (Q6)

![Share of 1M+ apps by size, version and content rating](figures/03_eda/07_size_version_audience.png)
*Share of 1M+ apps by size, version and content rating*
- **Size:** the share of 1M+ apps rises steadily from 14% (<5 MB) to 59% (50–100 MB), and 74% for "Varies with device" apps, which are typically big multi-build products (ρ = +0.31). Size has **no meaningful link to rating** (ρ = 0.05).
- **Version maturity:** 15% of v0.x apps vs 51% of v10+ apps are popular (ρ = +0.29). It isn't related to rating (not significant, p = 0.13).
- **Audience:** *Everyone 10+* (52%) and *Teen* (48%) apps are popular more often than *Everyone* (33%), but the effect is small (V = 0.12).
- **Name length:** descriptive names go with slightly more installs (ρ = +0.20) and slightly better ratings (+0.14).

### F7. Ranked influence (Q7)

![Key influencing factors for installs and rating](figures/03_eda/10_key_factors.png)
*Key influencing factors for installs and rating*
| Rank | Installs | strength | Rating | strength |
|---|---|---|---|---|
| 1 | Days since update (−) | 0.33 | Days since update (−) | 0.18 |
| 2 | Size (+) | 0.31 | Primary genre | 0.15 |
| 3 | Version major (+) | 0.29 | Name length (+) | 0.14 |
| 4 | Price (−) | 0.23 | Category | 0.13 |
| 5 | Primary genre | 0.23 | Type | 0.08 |

The installs ranking matches the stage 02 model's permutation importance (price, update recency, genre, size, version), so two independent methods agree. Note how much weaker all the rating associations are: **ratings are hard to explain from listing data, but installs are not.**

---

## Recommendations

**For app developers**
1. **Ship updates at least monthly.** Apps updated in the last month are 3× as likely to be popular as stale ones, and they rate better too.
2. **Launch free and monetise later.** Charging upfront cuts typical reach by 100×. If paid is unavoidable, price at **$2–3** rather than $0.99.
3. **Pick under-served categories.** Entertainment, Education, Weather and House & Home offer high demand per app with little competition. Avoid Medical and Business unless you have a distribution channel.
4. **Invest in depth, not volume.** Larger, mature, multi-version apps dominate. A thin v1.0 utility competes against thousands of others.
5. **Use descriptive names.** Longer, keyword-rich names go with more installs and slightly better ratings.

**For analysts**
- Treat installs as **log-scale, heavy-tailed** data. Report medians or geometric means, never plain averages.
- Report **effect sizes**, not only p-values. With 10K rows, even trivial effects (e.g. size vs rating) are "significant".

## Limitations
- **Observational 2018 snapshot:** associations aren't causes. Popular apps may update often *because* they're popular.
- **Installs are bands** (`1,000,000+`), so fine-grained differences within a band are invisible.
- **Survivorship:** apps already removed from the store are missing, which probably understates the share of failures.
- Imputed ratings were excluded from rating analyses (n = 8,195 genuine ratings), so results describe rated apps only.

**Next (stage 04):** a domain case study applying the full pipeline (cleaning → EDA → modeling) to one market segment.

---

## Appendix: statistical tests (Holm-corrected)

| Q | Hypothesis | Test | Effect size | Magnitude |
|---|---|---|---|---|
| Q2 | Installs differ across categories | Kruskal–Wallis | ε² = +0.114 | medium |
| Q2 | Share of 1M+ apps depends on category | χ² | V = +0.294 | small |
| Q3 | Paid apps rate differently from free apps | Mann–Whitney U | r = +0.160 | small |
| Q3 | Paid apps get fewer installs | Mann–Whitney U | r = -0.498 | medium |
| Q4 | Ratings differ across categories | Kruskal–Wallis | ε² = +0.030 | small |
| Q5 | Days since update vs installs | Spearman | ρ = -0.332 | medium |
| Q5 | Days since update vs rating | Spearman | ρ = -0.182 | small |
| Q6 | App size vs installs | Spearman | ρ = +0.310 | medium |
| Q6 | App size vs rating | Spearman | ρ = +0.050 | negligible |
| Q6 | Major version vs installs | Spearman | ρ = +0.285 | small |
| Q6 | Content rating vs 1M+ installs | χ² | V = +0.121 | small |
| Q6 | Name length vs installs | Spearman | ρ = +0.198 | small |

All 12 tests have Holm-adjusted p < 0.05. Effect-size conventions: |r|, |ρ|, V: 0.1 small / 0.3 medium / 0.5 large; ε²: 0.01 / 0.08 / 0.26.

*This report is generated from `reports/metrics/03_eda.json`, so the appendix always matches the notebook output.*

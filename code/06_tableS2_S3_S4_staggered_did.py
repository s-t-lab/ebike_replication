"""Tables S2, S3 (log daily VMT) and S4: Callaway and Sant'Anna (2021) staggered DiD, simple aggregated ATT.
Part A uses did_components.csv. The ATT is linear in daily VMT, so it equals the sum of participants' contributions.
  SEs use participants' influence-function values: `se` is the multiplier bootstrap (Mammen weights, interquartile
  range) used by the R package did; `se_analytic` is the square root of the summed squared influence values.
Part B independently re-estimates the main $300 and $1,200 models from published study group x day averages. Cells and
  notification cohorts with fewer than 10 participants are withheld, so these estimates differ somewhat from part A."""
import numpy as np, pandas as pd
from common import *
c = load('did_components.csv'); rng = np.random.default_rng(12345); q5 = np.sqrt(5); rows = []
for (table, tier, sample), s in c.groupby(['table', 'tier', 'sample'], sort=False):
    f = s.influence.values; V = np.where(rng.random((10000, len(f))) < (q5 + 1) / (2 * q5), (1 - q5) / 2, (1 + q5) / 2)
    b = V @ f; rows.append(dict(table=table, tier=tier, sample=sample, att=s.att_contribution.sum(),
                                se=(np.percentile(b, 75) - np.percentile(b, 25)) / 1.3489795, se_analytic=np.sqrt((f ** 2).sum()), n_participants=len(s)))
save(pd.DataFrame(rows), 'tableS2_S3_S4.csv')

d = load('cohort_day_averages.csv'); size = {}; rows = []
for tier in TIERS:
    x = d[d.tier == tier]; N = x.pivot(index='cohort', columns='date', values='n_participants').fillna(0); M = x.pivot(index='cohort', columns='date', values='mean_daily_vmt').fillna(0)
    days = N.columns; num = den = 0
    for g in [k for k in N.index if k != 'control']:
        base = days[days < g][-1]; w = N.loc[g].max()     # cohort size approximated by its peak daily count
        for t in days[days >= g]:
            comp = [k for k in N.index if k == 'control' or (k > t and k != g)]
            if min(N.at[g, t], N.at[g, base], N.loc[comp, t].sum(), N.loc[comp, base].sum()) == 0: continue
            pool = lambda day: (N.loc[comp, day] * M.loc[comp, day]).sum() / N.loc[comp, day].sum()
            num += w * (M.at[g, t] - M.at[g, base] - pool(t) + pool(base)); den += w
    rows.append(dict(tier=tier, att_from_published_averages=num / den))
save(pd.DataFrame(rows), 'tableS2_check_from_averages.csv')

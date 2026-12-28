"""Table 6 (main ANCOVA) and Table S8 (common calendar windows; share of zero-VMT days)."""
import pandas as pd
from scipy import stats
from common import *
d = travel(); d['post_zero_share'] = d.post_zero_days / d.post_days; z = stats.norm.ppf(.975) + stats.norm.ppf(.8); r6, r8 = [], []
for t in TIERS:
    r, m, s = effect(d[d.tier == t], 'post_vmt', 'pre_vmt')
    r6.append(dict(tier=t, **r, mde_80=z * r['se'], corr_pre_post=s.pre_vmt.corr(s.post_vmt)))
save(pd.DataFrame(r6), 'table6.csv')
for name, y, x, k in [('main: individual notification cutoff', 'post_vmt', 'pre_vmt', 1),
                      ('common cutoff: April 23', 'post_vmt_from_apr23', 'pre_vmt_before_apr23', 1),
                      ('common windows: pre < Apr 23, post > May 15', 'post_vmt_after_may15', 'pre_vmt_before_apr23', 1),
                      ('share of observed days with zero VMT (pp)', 'post_zero_share', 'pre_zero_share', 100)]:
    for t in TIERS: r8.append(dict(specification=name, tier=t, **effect(d[d.tier == t], y, x, k)[0]))
save(pd.DataFrame(r8), 'tableS8.csv')

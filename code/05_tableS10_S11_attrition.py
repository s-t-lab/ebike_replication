"""Tables S10 (retention by study group) and S11 (baseline VMT of retained vs attrited participants)."""
import pandas as pd
from scipy import stats
from common import *
d = travel(); d = d[d.active_early == 1]; r10, r11 = [], []
for t in TIERS:
    x = d[d.tier == t]; p = stats.chi2_contingency(pd.crosstab(x.rebate_offer, x.active_late))[1]
    for k in (1, 0): y = x[x.rebate_offer == k]; r10.append(dict(tier=t, rebate_offer=k, active_early=len(y), retained=y.active_late.sum(), retention=y.active_late.mean(), chi2_p=p))
save(pd.DataFrame(r10), 'tableS10.csv')
for lab, x in [('All', d), ('$300', d[d.tier == 300]), ('$1,200', d[d.tier == 1200])]:
    a, b = [x[x.active_late == k].pre_vmt.dropna() for k in (1, 0)]
    r11.append(dict(group=lab, n_retained=len(a), n_attrited=len(b), retained_mean=a.mean(), attrited_mean=b.mean(), difference=a.mean() - b.mean(), p=stats.ttest_ind(a, b, equal_var=False)[1]))
save(pd.DataFrame(r11), 'tableS11.csv')

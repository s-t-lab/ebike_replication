"""Tables 4 and 5. Induced share s = (pT - pC) / pT among monthly-survey respondents; 95% CI by parametric bootstrap
(independent binomials, B = 10,000, seed 42, $300 tier first)."""
import numpy as np, pandas as pd
from common import *
c = load('purchase_counts.csv'); save(c, 'table4.csv'); c = c.set_index(['tier', 'rebate_offer'])
np.random.seed(42); rows = []
for tier in TIERS:
    (nT, aT), (nC, aC) = [c.loc[(tier, k), ['completed_monthly_survey', 'reported_purchase_in_survey']] for k in (1, 0)]
    pT, pC = aT / nT, aC / nC; sb = []
    for _ in range(10000):
        a, b = np.random.binomial(nT, pT), np.random.binomial(nC, pC)
        if a > 0: sb.append((a / nT - b / nC) / (a / nT))
    rows.append(dict(tier=tier, surveys=nT + nC, share_treat=pT, share_control=pC, induced_share=(pT - pC) / pT,
                     ci_low=np.percentile(sb, 2.5), ci_high=np.percentile(sb, 97.5)))
save(pd.DataFrame(rows), 'table5.csv')

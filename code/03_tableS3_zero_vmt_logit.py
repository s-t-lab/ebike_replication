"""Table S3, first part: logit for P(daily VMT = 0), post-notification days, SEs clustered by participant.
The only regressor is constant within participant, so each participant's day counts are sufficient for the
participant-day logit and its cluster-robust variance (one row per cluster)."""
import numpy as np, pandas as pd
from common import *
d = travel().dropna(subset=['post_days']); rows = []
for t in TIERS:
    s = d[d.tier == t]; X = np.column_stack([np.ones(len(s)), s.rebate_offer]); y, n = s.post_zero_days.values, s.post_days.values
    p = np.array([y[s.rebate_offer == k].sum() / n[s.rebate_offer == k].sum() for k in (0, 1)]); lo = np.log(p / (1 - p))
    f = p[s.rebate_offer.values]; bread = np.linalg.inv(X.T @ (X * (n * f * (1 - f))[:, None])); u = X * (y - n * f)[:, None]
    G, N = len(s), n.sum(); se = np.sqrt(np.diag(bread @ (u.T @ u) @ bread) * G / (G - 1) * (N - 1) / (N - 2))
    rows.append(dict(tier=t, intercept=lo[0], se_intercept=se[0], rebate_offer=lo[1] - lo[0], se_rebate_offer=se[1], n_days=int(N)))
save(pd.DataFrame(rows), 'tableS3_logit.csv')

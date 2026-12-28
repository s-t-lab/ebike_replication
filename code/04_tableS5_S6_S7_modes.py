"""Table S5 (car mode share), Table S6 (daily miles by mode, and unclassified miles by speed) and Table S7 (car mode
share after reallocating unclassified trips by speed)."""
import pandas as pd
from common import *
d = travel(); r5, r6, r7 = [], [], []
for y in ['post_car_share_distance', 'post_car_share_trips']:
    for t in TIERS:
        r, m, s = effect(d[d.tier == t], y); r5.append(dict(outcome=y, tier=t, intercept=m.params['Intercept'], se_intercept=m.bse['Intercept'], **r))
save(pd.DataFrame(r5), 'tableS5.csv')
d['all_non_car'] = d[['post_bike_miles', 'post_walk_miles', 'post_transit_miles', 'post_unknown_miles']].sum(axis=1, min_count=4)
d['total_surface'] = d.post_vmt + d.all_non_car
for y in ['post_vmt', 'post_bike_miles', 'post_walk_miles', 'post_transit_miles', 'post_unknown_miles', 'all_non_car', 'total_surface',
          'post_unknown_le20mph_miles', 'post_unknown_20_80mph_miles', 'post_unknown_error_miles']:
    for t in TIERS: r6.append(dict(outcome=y, tier=t, **effect(d[d.tier == t], y)[0]))
save(pd.DataFrame(r6), 'tableS6.csv')
for sc in ['original', 'cut12', 'cut20']:
    for t in TIERS:
        x = d[d.tier == t]; a, b = effect(x, f'post_share_{sc}', None, 100)[0], effect(x, f'post_share_{sc}', f'pre_share_{sc}', 100)[0]
        r7.append(dict(scenario=sc, tier=t, post_only_pp=a['coef'], post_only_se=a['se'], post_only_p=a['p'], baseline_adj_pp=b['coef'],
                       baseline_adj_se=b['se'], baseline_adj_p=b['p'], n_post=a['n_treat'] + a['n_control'], n_ancova=b['n_treat'] + b['n_control']))
save(pd.DataFrame(r7), 'tableS7.csv')

"""Builds every file in ../data from the restricted participant- and trip-level data, which are NOT public.
Included so readers can see exactly how the public files were derived.
Usage: RESTRICTED_DATA=/path/to/restricted python3 make_public_data.py
Restricted inputs: participants.csv, trips.csv.gz, daily_vmt.csv, mode_share_distance.csv, mode_share_trips.csv.

Disclosure controls: no participant IDs; rows randomly ordered with an unrecorded order; no dates, trips, purchase
or survey responses on participant rows; miles and shares rounded to 0.001; purchases published only as
counts by study group; study group x day averages only for cells and notification cohorts of at least 10 people."""
import os, secrets, numpy as np, pandas as pd
from did import did
R = os.environ['RESTRICTED_DATA']; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
MIN_N = 10; START, LAST = pd.Timestamp('2025-04-23'), pd.Timestamp('2025-05-15')
rng = np.random.default_rng(secrets.randbits(128))
shuffle = lambda d: d.iloc[rng.permutation(len(d))].reset_index(drop=True)
write = lambda d, f: d.to_csv(os.path.join(OUT, f), index=False)
p = pd.read_csv(f'{R}/participants.csv', parse_dates=['notification_date'])
p['notif'] = p.notification_date.fillna(START)
trips = pd.read_csv(f'{R}/trips.csv.gz', parse_dates=['trip_date'])
daily = pd.read_csv(f'{R}/daily_vmt.csv', parse_dates=['trip_date'])
key = p[['pid', 'notif', 'rebate_offer', 'tier']]
arms = ['tier', 'rebate_offer']

# ---------- purchase counts (Tables 4, 5)
p['in_sample'] = p.pid.isin(daily.pid); resp = p.monthly_survey_respondent == 1
cnt = p.groupby(arms).agg(analysis_sample=('in_sample', 'sum'), completed_monthly_survey=('monthly_survey_respondent', 'sum'),
                          purchase_survey_or_redemption=('ebike_purchase', 'sum'))
cnt.insert(2, 'reported_purchase_in_survey', p[resp].groupby(arms).ebike_purchase.sum()); write(cnt.reset_index(), 'purchase_counts.csv')

# ---------- participant travel summary (Tables 6, S3 logit, S5-S8, S10, S11)
v = daily.merge(p[['pid', 'notif']], on='pid'); v['zero'] = (v.daily_miles == 0).astype(float)
s = key[key.pid.isin(daily.pid)].set_index('pid')[arms].copy()
avg = lambda m, c: v[m].groupby('pid')[c].mean()
pre, post = v.trip_date < v.notif, v.trip_date >= v.notif
s['pre_vmt'], s['post_vmt'] = avg(pre, 'daily_miles'), avg(post, 'daily_miles')
s['pre_vmt_before_apr23'], s['post_vmt_from_apr23'] = avg(v.trip_date < START, 'daily_miles'), avg(v.trip_date >= START, 'daily_miles')
s['post_vmt_after_may15'] = avg(v.trip_date > LAST, 'daily_miles')
s['pre_zero_share'] = avg(pre, 'zero')
s['post_days'] = v[post].groupby('pid').size(); s['post_zero_days'] = v[post].groupby('pid').zero.sum()
act = lambda a, b: s.index.isin(v.loc[(v.trip_date >= a) & (v.trip_date <= b), 'pid'])
s['active_early'] = act('2025-04-23', '2025-05-06').astype(int); s['active_late'] = act('2025-10-14', '2025-10-27').astype(int)
base = {'CAR': 'car', 'BICYCLING': 'bike', 'WALKING': 'walk', 'BUS': 'transit', 'LIGHT_RAIL': 'transit', 'SUBWAY': 'transit',
        'TRAIN': 'transit', 'TRAM': 'transit', 'UNKNOWN': 'unknown', 'INVALID': 'unknown', 'AIR_OR_HSR': 'air'}
err = (trips.speed_mph > 80) | (trips.distance_miles > 400)
t = trips[~((trips.mode_predicted == 'CAR') & err)].merge(key, on='pid')
t['cat'] = t.mode_predicted.map(base); t['err'] = (t.speed_mph > 80) | (t.distance_miles > 400); t['post'] = t.trip_date >= t.notif
nd = s.post_days; tp = t[t.post]
permile = lambda m: (tp[m].groupby('pid').distance_miles.sum().reindex(nd.dropna().index, fill_value=0) / nd)
for c in ['bike', 'walk', 'transit', 'unknown']: s[f'post_{c}_miles'] = permile(tp.cat == c)
u = tp.cat == 'unknown'
s['post_unknown_le20mph_miles'] = permile(u & ~tp.err & (tp.speed_mph <= 20)); s['post_unknown_20_80mph_miles'] = permile(u & ~tp.err & (tp.speed_mph > 20))
s['post_unknown_error_miles'] = permile(u & tp.err)
for kind, col in [('distance', 'mode_share'), ('trips', 'mode_share_trips')]:
    m = pd.read_csv(f'{R}/mode_share_{kind}.csv'); m = m[(m.period_notification == 'post-notification') & (m.mode_predicted == 'CAR')]
    s[f'post_car_share_{kind}'] = m.set_index('pid')[col]
split = []
for name, cut in [('original', None), ('cut12', 12), ('cut20', 20)]:
    c = t.cat.copy()
    if cut:
        k = c == 'unknown'; new = np.select([t.err, t.speed_mph > cut, t.speed_mph >= 3], ['error', 'car', 'bike'], 'walk'); c[k] = new[k]
        z = t[k].groupby(c[k]).distance_miles.sum(); split += [(f'share of unknown/invalid miles assigned to {a}, {cut} mph cutoff', b) for a, b in (z / z.sum()).items()]
    x = t.assign(c=c)[~c.isin(['air', 'error'])]; tot = x.groupby(['pid', 'post']).distance_miles.sum()
    sh = (x[x.c == 'car'].groupby(['pid', 'post']).distance_miles.sum().reindex(tot.index, fill_value=0) / tot).unstack()
    s[f'pre_share_{name}'], s[f'post_share_{name}'] = sh[False], sh[True]
for c in s.columns[2:]: s[c] = s[c].astype('Int64') if c in ('post_days', 'post_zero_days', 'active_early', 'active_late') else s[c].round(3)
write(shuffle(s), 'participant_travel_summary.csv')

# ---------- staggered DiD (Tables S2, S3 log part, S4)
E0 = pd.Timestamp('1970-01-01')
D = daily.merge(p[['pid', 'notif', 'rebate_offer', 'tier', 'bikescore_gt70']], on='pid')
D['g'] = np.where(D.rebate_offer == 1, (D.notif - E0).dt.days, 0); D['t'] = (D.trip_date - E0).dt.days; D['y'] = D.daily_miles
def specs(d):
    yield 'S2', 'all days', d
    for cap in (100, 200, 300, 400, 500): yield 'S2', f'daily VMT < {cap}', d[d.y < cap]
    z = d[d.y > 0].copy(); z['y'] = np.log(z.y); yield 'S3', 'log daily VMT, positive days', z
    yield 'S4', 'Bike Score > 70', d[d.bikescore_gt70 == 1]
parts = []
for tier in (300, 1200):
    for table, spec, d in specs(D[D.tier == tier]):
        _, _, contrib, infl = did(d.g.values, d.t.values, d.y.values, d.pid.values)
        parts.append(shuffle(pd.DataFrame(dict(table=table, tier=tier, sample=spec, att_contribution=contrib, influence=infl))))
write(pd.concat(parts).round({'att_contribution': 6, 'influence': 6}), 'did_components.csv')
size = p[p.pid.isin(daily.pid)].assign(g=lambda x: x.notif.where(x.rebate_offer == 1)).groupby(['tier', 'g']).size()
c = D.assign(cohort=np.where(D.g == 0, 'control', D.notif.dt.strftime('%Y-%m-%d'))).groupby(['tier', 'cohort', 'trip_date']).y.agg(['size', 'mean']).reset_index()
c.columns = ['tier', 'cohort', 'date', 'n_participants', 'mean_daily_vmt']
big = {(a, b.strftime('%Y-%m-%d')) for (a, b), n in size.items() if n >= MIN_N}
c = c[(c.n_participants >= MIN_N) & [(k == 'control') or ((a, k) in big) for a, k in zip(c.tier, c.cohort)]]
write(c.round({'mean_daily_vmt': 2}), 'cohort_day_averages.csv')

# ---------- misclassification simulation (Table S9): 500 draws; SEs use the multiplier bootstrap of the R did package
def boot_se(infl, r, B=1000):
    q5 = np.sqrt(5); V = np.where(r.random((B, len(infl))) < (q5 + 1) / (2 * q5), (1 - q5) / 2, (1 + q5) / 2)
    b = V @ infl; return np.subtract(*np.percentile(b, [75, 25])) / 1.3489795
days = trips[['pid', 'trip_date']].drop_duplicates().reset_index(drop=True); days['i'] = np.arange(len(days))
car = trips[(trips.mode_predicted == 'CAR') & ~err].merge(days, on=['pid', 'trip_date'])
P = days.merge(D[['pid', 'g', 'tier']].drop_duplicates('pid'), on='pid'); P['t'] = (P.trip_date - E0).dt.days
r = np.random.default_rng(20251228); sims = []
for b in range(int(os.environ.get('SIMS', 500))):
    w = car.distance_miles.values.copy(); w[r.choice(len(w), int(.026 * len(w)), replace=False)] = 0
    y = np.bincount(car.i, w, minlength=len(days))[P.i.values]
    for tier in (300, 1200):
        m = (P.tier == tier).values; q = P[m]; a, _, _, inf = did(q.g.values, q.t.values, y[m], q.pid.values)
        sims.append((b + 1, tier, round(a, 4), round(boot_se(inf, r), 4)))
write(pd.DataFrame(sims, columns=['simulation', 'tier', 'att', 'se']), 'misclassification_simulations.csv')

# ---------- pooled descriptive statistics (Data section, SI text)
one = trips.drop_duplicates('trip_id'); isc = trips.mode_predicted == 'CAR'; ncar = trips[isc]
lab = one[one.mode_confirmed == 'e-bike'].mode_predicted.value_counts(); val = one[(one.mode_predicted == 'CAR') & one.mode_confirmed.notna()].mode_confirmed
span = trips.groupby('trip_id').agg(n=('pid', 'size'), m=('mode_predicted', 'first')); q = daily.daily_miles
rows = [('trips detected', len(one)), ('trips predicted as car', int((one.mode_predicted == 'CAR').sum())),
        ('car trips removed: > 80 mph', int((ncar.speed_mph > 80).sum())), ('car trips removed: > 400 miles only', int(((ncar.distance_miles > 400) & ~(ncar.speed_mph > 80)).sum())),
        ('trips longer than 24 hours', int((span.n > 1).sum())),
        ('participant-days', len(daily)), ('participants', daily.pid.nunique()), ('mean daily VMT', round(q.mean(), 2)),
        ('25th percentile daily VMT', round(q.quantile(.25), 1)), ('median daily VMT', round(q.median(), 1)), ('75th percentile daily VMT', round(q.quantile(.75), 1)),
        ('participant-validated trips predicted as car', len(val)), ('of which corrected to bike, e-bike or bikeshare', int(val.isin(['bike', 'e-bike', 'bikeshare']).sum())),
        ('participant-labeled e-bike trips', int(lab.sum()))]
rows += [(f'share of labeled e-bike trips predicted as {k}', round(n / lab.sum(), 3)) for k, n in lab.items() if n >= MIN_N] + [(a, round(b, 3)) for a, b in split]
write(pd.DataFrame(rows, columns=['statistic', 'value']), 'descriptive_statistics.csv')
print('done')

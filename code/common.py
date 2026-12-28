"""Shared paths and helpers. All inputs are the aggregated, de-identified files in ../data."""
import os, sys, pandas as pd, statsmodels.formula.api as smf
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data'); OUT = os.path.join(HERE, '..', 'output')
os.makedirs(OUT, exist_ok=True); pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
TIERS = (300, 1200)
def load(name): return pd.read_csv(os.path.join(DATA, name))
def travel(): return load('participant_travel_summary.csv')
def save(df, name, digits=3):
    df.to_csv(os.path.join(OUT, name), index=False); print(f'\n{name}\n', df.round(digits).to_string(index=False))
def effect(d, y, control=None, k=1):
    """OLS of y on rebate offer (plus an optional baseline control), HC1 robust SEs. k rescales the estimate."""
    s = d.dropna(subset=[y] + ([control] if control else []))
    m = smf.ols(f'{y} ~ rebate_offer' + (f' + {control}' if control else ''), data=s).fit(cov_type='HC1')
    lo, hi = m.conf_int().loc['rebate_offer']
    return dict(coef=k * m.params['rebate_offer'], se=k * m.bse['rebate_offer'], ci_low=k * lo, ci_high=k * hi, p=m.pvalues['rebate_offer'],
                n_treat=int((s.rebate_offer == 1).sum()), n_control=int((s.rebate_offer == 0).sum())), m, s

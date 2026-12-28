"""Table S9: mean ATT and SE over 500 simulations in which a random 2.6% of predicted car trips are set to zero miles.
The simulations need trip-level data (see restricted/make_public_data.py); this script summarizes their results."""
from common import *
s = load('misclassification_simulations.csv')
save(s.groupby('tier').agg(simulations=('att', 'size'), mean_att=('att', 'mean'), mean_se=('se', 'mean'), sd_att=('att', 'std')).reset_index(), 'tableS9.csv')

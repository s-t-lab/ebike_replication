# Replication package

Data and code for **"Do E-Bike Rebates Reduce Vehicle Travel? Causal Evidence from a Randomized Incentive Program in
the US"** (Singh, Malarkey, MacArthur, MacKenzie).

Applicants to Washington State's 2025 e-bike rebate program were randomly selected (or not) for a $300 or
income-qualified $1,200 rebate, and participants recorded their travel with the OpenPATH smartphone app from April to
October 2025.

## Run

```
pip install -r requirements.txt
bash code/run_all.sh
```

Takes under a minute. Results are written to `output/`, which already holds the authors' run.

## Data

The public files contain summaries only. They have no participant IDs, trips, trip dates or times, locations,
demographics, or individual purchase or survey records. Rows in the participant-level files are in random order and
cannot be linked across files by an identifier. Miles and shares are rounded to 0.001.

| File | One row per | Contents |
|---|---|---|
| `purchase_counts.csv` | study group | Participants, survey respondents and e-bike purchasers |
| `participant_travel_summary.csv` | participant (1,288) | Rebate tier, rebate offer, and average travel before and after notification (columns below) |
| `did_components.csv` | participant x model | Each participant's additive contribution to the staggered DiD estimate, and influence-function value (for SEs) |
| `cohort_day_averages.csv` | notification cohort x day | Participants observed and mean daily car miles. Cells and cohorts with fewer than 10 participants are withheld |
| `misclassification_simulations.csv` | simulation x tier | Estimate and SE from each of 500 simulations |
| `descriptive_statistics.csv` | statistic | Pooled trip counts and daily VMT distribution |

`participant_travel_summary.csv` columns. "Pre" and "post" are before, and on or after, the participant's notification
date (April 23, 2025 for controls). Averages are over days with at least one recorded trip. Car miles exclude trips
averaging more than 80 mph or longer than 400 miles.

| Column | Meaning |
|---|---|
| `tier`, `rebate_offer` | $300 or $1,200 tier; 1 = randomly selected for a rebate |
| `pre_vmt`, `post_vmt` | Mean daily car miles |
| `pre_vmt_before_apr23`, `post_vmt_from_apr23`, `post_vmt_after_may15` | Same, using common calendar windows |
| `pre_zero_share`, `post_days`, `post_zero_days` | Share of pre days with zero car miles; number of post days; number with zero car miles |
| `active_early`, `active_late` | Recorded a trip April 23-May 6; October 14-27 |
| `post_bike_miles`, `post_walk_miles`, `post_transit_miles`, `post_unknown_miles` | Mean daily miles by mode |
| `post_unknown_le20mph_miles`, `post_unknown_20_80mph_miles`, `post_unknown_error_miles` | Unknown/invalid miles by trip speed (error: > 80 mph or > 400 miles) |
| `post_car_share_distance`, `post_car_share_trips` | Car mode share by distance and by number of trips |
| `pre_share_*`, `post_share_*` | Car share of surface miles: original classification, and unknown trips reallocated by speed with 12 or 20 mph e-bike cutoffs |

Days are defined in UTC.

## Code

| Script (`code/`) | Reproduces |
|---|---|
| `01_table4_table5_purchases.py` | Tables 4, 5 |
| `02_table6_tableS8_ancova.py` | Tables 6, S8 |
| `03_tableS3_zero_vmt_logit.py` | Table S3 (zero-VMT logit) |
| `04_tableS5_S6_S7_modes.py` | Tables S5, S6, S7 |
| `05_tableS10_S11_attrition.py` | Tables S10, S11 |
| `06_tableS2_S3_S4_staggered_did.py` | Tables S2, S3 (log daily VMT), S4 |
| `07_tableS9_misclassification.py` | Table S9 |

`restricted/make_public_data.py` shows how every public file was built from the restricted trip-level data; it cannot
be run without them. `restricted/did.py` is the staggered DiD estimator. Its point estimates match the R package `did`
(version 2.1.2) to three decimals for all 16 models.

### What the public data cannot do

* **Staggered DiD (S2-S4):** estimates and SEs are reconstructed from participants' contributions, not re-estimated
  from daily data. Script 06 also re-estimates the main models from published cohort averages; those differ from the
  exact estimates because small cohorts are withheld.
* **Misclassification (S9):** the simulations need trip-level data, so only their results are provided.
* **Not included:** Table 3, the covariate balance checks, the figures, and the bike-network overlap check.

Requests for restricted data should be directed to the corresponding author.

## License

MIT (see `LICENSE`).

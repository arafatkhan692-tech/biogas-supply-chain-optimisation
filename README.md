# Optimisation of a Livestock-Based Biogas Supply Chain Network

**Authors:** Md Yeaseer Arafat Khan and Sam Wiwatanapataphee

## Revised paper and supporting analysis

The study compares stand-alone lagoons (A), a reconstructed pipeline hub (B), shared lagoons (C_CL) and flexible manure haulage (C) for 21 California dairies. Only C_CL and C optimize haulage decisions. Net cost is cost minus revenue. Base annual net costs in US$ millions are −15.64, −24.70, −24.45 and −29.42 respectively. The assumed CM/CL yield ratio of 1.30 is a scenario, with substantial regional confounding in the regression.

The supplementary analysis package includes the raw and processed data, source, numeric results and figures. 

## Reproduce

Python 3.12.3 was used. Run from the project root in an activated environment. The exact installed versions are listed in `requirements-tested.txt`. Use `requirements.txt` for compatible alternatives.

```bash
python -m pip install -r requirements-tested.txt
JOBS=4 bash run_all.sh
```

Run in a separate copy to preserve the distributed results. The full pipeline overwrites derived data, tables and figures. It launches multiple independent, single-threaded HiGHS solves. Allow over an hour on modest hardware. The reported batch used eight workers for the 80 stochastic fits and five for deterministic checks. The default is four workers. Set JOBS=1 on a memory-constrained machine. Training has an 85-second limit per fit, so incumbents and bounds depend on hardware, solver version and load. The saved files are the numerical record of the reported run. Only set RESUME_SAME_RUN=1 to continue an interrupted s07 batch with identical inputs, code, solver and settings. The notebook under `notebooks/` has an optional full run.

To recompute summaries and redraw the risk figure from archived solutions, run the following commands without re-solving the MILPs.

```bash
python src/s08_evaluate.py
python src/s09_reference.py
python src/s05_stochastic_figures.py
python src/s10_tables.py
python src/s11_yield_figure.py
```


## Files and units

| Code in src | Outputs under results/tables unless indicated |
|---|---|
| s01_preprocess_eda | Correct the Hanford transposition in memory, save cleaned CSV and local pickle data, descriptive statistics and cluster membership |
| s02_regression | reg_stats.json, regression_checks.csv, technology_by_CA.csv, cv_metrics.csv, m2_summary.txt and M1/M2 residuals |
| instance, baselines, model, scenarios | Case data, fixed benchmarks, Pyomo network, measurement and sampling assumptions |
| s03_deterministic | det_results.json, det_sweeps.json, det_tornado.json, farm IDs, network and sweep plots |
| s04_stochastic rp and ws | stoch_ckpt.json with expected-value, risk-neutral and wait-and-see solves in US$/yr |
| s06_sensitivity and s06b_checks | sensitivity.csv and alternative_checks.csv in US$/yr. Gas is m³/yr, supply t/yr and distances km |
| s07_sampling | Sparse equivalent MILP, one training record per size, seed, risk weight, shock probability, residual source and floor in sampling/ |
| s08_evaluate | Independent dispatch checks, sampling.csv, site_frequency.csv and stability.csv. Scores and bounds in US$M/yr. Blank test scores mean at least one infeasible test draw |
| s09_reference and s05_stochastic_figures | reference.csv, reference_draws.csv and results/figures/fig_stochastic.pdf. The RP row uses the separately timed Pyomo incumbent |
| s10_tables | LaTeX table bodies included in supplement.tex |
| s11_yield_figure | Regression intervals and the economic switching range from det_sweeps.json in results/figures/fig_yield_ratio.pdf |

The [EPA AgSTAR Livestock Anaerobic Digester Database](https://www.epa.gov/agstar/livestock-anaerobic-digester-database) workbook is retained under data/raw. The second input is the State and Heating Degree Days columns of [EIA SEDS Table F51 for 2024](https://www.eia.gov/state/seds/data.php?incfile=%2Fstate%2Fseds%2Fsep_fuel%2Fhtml%2Ffuel_other.html&sid=AL). The latter provides a population-weighted state proxy only. Farm positions are synthetic. The core calibration uses 12 nearby dairies with an 11-dairy check. The all-farm pipe length is reconstructed. Prices, cost components and policy loss probabilities are scenarios. See the supplement for source links, conventions and limitations.

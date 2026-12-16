# Jackknife Empirical Likelihood Inference for the QTEG Distribution

Code and saved results for the paper

> **Jackknife Empirical Likelihood Inference for the Quadratic-Transformed Exponential-Gamma Distribution: Parameters, Survival Probabilities and Model Misspecification**
> Taiwo Michael Ayeni and Yichuan Zhao
> Department of Mathematics and Statistics, Georgia State University

| Field | Details |
|---|---|
| Status | Manuscript in preparation |
| Journal | To be added on acceptance |
| DOI | To be added on publication |

## Overview

The paper develops jackknife empirical likelihood (JEL) procedures for marginal and joint inference on the parameters of the Quadratic-Transformed Exponential-Gamma (QTEG) distribution, and for inference on its survival probabilities. The procedures are standard JEL, balanced augmented JEL (BAJEL), variance-calibrated JEL (VCJEL), their log-scale versions, and tail-matched log–log intervals for survival probabilities. They are compared with Wald, profile likelihood, profile empirical likelihood and bootstrap intervals in eleven simulation designs, four of them misspecified, and applied to four real datasets.

This repository contains every script used for the numerical results, together with the saved output from which the tables and figures were produced. The simulations were run on the Georgia State University ARCTIC cluster (SLURM, one core per task, single-threaded linear algebra).

## Repository structure

```
code/
  1_main_study_v9/                    main simulation (Sc. 1-9) and real-data analysis
    QTEG_JEL_Arctic_v9.py             simulation, real-data analysis, bootstrap goodness-of-fit tests
    qteg_jel_array_v9.sh              SLURM array, 54 blocks (9 designs x 6 sample sizes)
    QTEG_JEL_sens_ll_v9.py            sensitivity to the augmentation constant s and the VCJEL floor
    qteg_sens_ll_v9.sh                SLURM array for the sensitivity run
    QTEG_JEL_plot_results_v9.py       Figures 1 and 2 of the paper
    extract_block_cpu.py              CPU model and run time per block, for the timing table
  2_misspecification_and_comparators/ additional designs, comparator methods and interval scores
    QTEG_JEL_Arctic_v10.py            Sc. 6, 7, 10, 11, with coverage of the actual survival probability
    qteg_jel_array_v10.sh             SLURM array, 24 blocks
    polygon_check_v10.py              joint-region area with 36, 72 and 144 boundary points
    QTEG_JEL_compare_v11.py           comparator study (profile LR, profile EL, bootstrap, ...)
    qteg_compare_array_v11.sh         SLURM array, 44 blocks
    QTEG_JEL_compare_analysis_v11.py  comparator tables and coverage figures (supplement)
    QTEG_JEL_realdata_compare_v11.py  comparator and Clopper-Pearson intervals for the four datasets
    QTEG_JEL_iscore_v11.py            interval scores and one-sided miss rates
    qteg_iscore_array_v11.sh          SLURM array, 66 blocks
    merge_iscore_v11.py               merges the interval-score blocks
    QTEG_JEL_variance_ratio_v11.py    variance ratio r = sigma_mod/sigma_tau and implied NA coverage limit
  3_tables/
    make_tables_v11.py                coverage, length, joint-region, timing and real-data tables
    make_iscore_tables_v11.py         interval-score and one-sided miss-rate tables
    make_variance_ratio_table_v11.py  variance-ratio table (Section 8.3)
saved_results/                        merged output used for the paper (see below)
```

All scripts in `2_misspecification_and_comparators/` import `QTEG_JEL_Arctic_v10.py`, so they must be run from that folder. `QTEG_JEL_Arctic_v10.py` extends the v9 code with the new designs and the actual-survival targets; with the same seeds it reproduces the v9 results for Sc. 6 and 7 exactly.

## Requirements

Python 3 with numpy, scipy, pandas and matplotlib:

```
pip install -r requirements.txt
```

## Reproducing the results

Every replication uses the seed `[20261027, scenario, n, replication]`, so all scripts analyse identical datasets. Each block runs 5,000 replications for one design and one sample size. Before submitting the SLURM scripts, set `--account` and `--partition` for your cluster and, if needed, the conda environment (`QTEG_ENV`) and the `module load` line. Every Python script also runs without SLURM, for example `python QTEG_JEL_Arctic_v9.py --block 7`, and `--list` shows the design and sample size of each block.

Main study (from `code/1_main_study_v9/`, about 60 CPU hours in total):

```
sbatch qteg_jel_array_v9.sh
sbatch qteg_sens_ll_v9.sh
python QTEG_JEL_Arctic_v9.py --merge
python QTEG_JEL_Arctic_v9.py --realdata
python QTEG_JEL_sens_ll_v9.py --merge
python extract_block_cpu.py logs results
python QTEG_JEL_plot_results_v9.py --paper
```

Additional designs, comparators and interval scores (from `code/2_misspecification_and_comparators/`; the comparator blocks take about 2-3 hours each):

```
sbatch qteg_jel_array_v10.sh
sbatch qteg_compare_array_v11.sh
sbatch qteg_iscore_array_v11.sh
python QTEG_JEL_Arctic_v10.py --merge
python QTEG_JEL_compare_analysis_v11.py
python QTEG_JEL_realdata_compare_v11.py
python merge_iscore_v11.py results
python QTEG_JEL_variance_ratio_v11.py
```

`QTEG_JEL_variance_ratio_v11.py` takes a few seconds; it estimates r from 4,000,000 seeded draws of each misspecified design and reads the simulated NA coverage from `saved_results/QTEG_JEL_v10_results.csv`.

Tables (from `code/3_tables/`), using the saved output or a new run:

```
python make_tables_v11.py ../../saved_results tables
python make_iscore_tables_v11.py ../../saved_results tables
python make_variance_ratio_table_v11.py ../../saved_results tables
```

Run with the files in `saved_results/`, these scripts reproduce the corresponding LaTeX tables of the paper and its Supplementary Material exactly. Each script's header lists its options and outputs.

## Saved results

| File | Content |
|---|---|
| `QTEG_JEL_v9_results.csv` | coverage, average length and region area, Sc. 1-9, three nominal levels |
| `QTEG_JEL_v10_results.csv` | Sc. 6, 7, 10, 11, including coverage of the actual survival probability (`_pop` columns) |
| `QTEG_JEL_v9_timing.csv`, `QTEG_JEL_v10_timing.csv`, `QTEG_JEL_v9_block_cpu.csv` | computation times |
| `QTEG_JEL_v9_sens_ll.csv` | sensitivity to the augmentation constant and the VCJEL floor |
| `QTEG_JEL_v9_realdata.json` | real-data intervals, diagnostics and goodness-of-fit tests |
| `QTEG_JEL_v11_compare_summary.csv`, `..._joint.csv`, `..._paired.csv` | comparator study, with paired Monte Carlo standard errors |
| `QTEG_JEL_v11_realdata_compare.csv` | comparator and Clopper-Pearson intervals for the four datasets |
| `QTEG_JEL_v11_iscore.csv`, `QTEG_JEL_v11_iscore_summary.csv` | interval scores and one-sided miss rates |
| `QTEG_JEL_v11_variance_ratio.csv` | variance ratio r, implied limiting NA coverage and simulated NA coverage at n = 200 |

The main-text tables of the paper show selected sample sizes, and some average over Sc. 1-3; the complete results are in the tables produced by the scripts above. Where results are averaged over Sc. 1-3, coverage is the mean of the three coverages and the relative length is the mean of the three scenario-specific ratios of average length to that of the Wald interval (NA).

## Data

The four datasets are publicly available and are included in `QTEG_JEL_Arctic_v9.py` and `QTEG_JEL_Arctic_v10.py`:

- DS1: bladder cancer remission times, Lee and Wang (2003);
- DS2: air-conditioning failure intervals of Boeing 720 aircraft, Proschan (1963);
- DS3: malignant melanoma tumour thickness, Andersen et al. (1993);
- DS4: survival times of guinea pigs infected with tubercle bacilli, Bjerkedal (1960).

## Citation

If you use this code, please cite the paper; the full reference will be added on publication.

## Licence

MIT; see [LICENSE](LICENSE).

## Contact

Taiwo Michael Ayeni (tayeni2@gsu.edu), Department of Mathematics and Statistics, Georgia State University.

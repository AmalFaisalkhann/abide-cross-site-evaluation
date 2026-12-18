# Cross-site generalization of machine learning classification of autism (ABIDE I)

Code, analysis plan and results for a study of how well a machine learning classifier that separates autistic from typical-control participants from resting-state fMRI connectivity performs on **institutions it has never seen**, compared with a random test group of the same size and diagnostic mix, and whether harmonizing scanner effects with ComBat changes this.

**Status:** research code accompanying a manuscript in preparation. This is **not** a clinical tool: accuracy was about 66%, far from what diagnostic use would require.

## Main findings (ABIDE I, 856 participants, 17 institutions)

| Question | Result |
|---|---|
| Always predict "control" (baseline) | 53.5% accuracy |
| Random 80/20 splits (50 repeats) | 67.2% |
| **Unseen institution (leave-one-institution-out, primary)** | **66.2%** (95% CI 62.1 to 69.6, bootstrap over institutions) |
| Size-matched random holdout | about 66.9% |
| H1: unseen minus matched holdout | -0.7 points (95% CI -4.8 to +2.6): no detectable drop |
| Unseen institution with ComBat | 65.8% (95% CI 61.0 to 69.2) |
| H2: effect of ComBat on unseen-institution accuracy | -0.5 points (95% CI -2.4 to +1.4): no detectable effect |
| Can the institution be identified from the features? | 87.3% before ComBat, 7.5% after (chance 19.9%) |

Per-institution accuracy varied widely (52% to 78%), but most institutions are small, so much of this is sampling noise. See `results/` and `figures/` for all numbers, and the manuscript for interpretation and limitations.

## Repository contents

| Folder or file | What it is |
|---|---|
| `analysis_plan.md` | The analysis plan, frozen on 8 December 2026 before any model was run, with a dated addendum listing what was added afterwards |
| `notebooks/01_abide_data_setup.ipynb` | Downloads the preprocessed ABIDE I data and builds the 19,900 connectivity features per person |
| `notebooks/02_evaluation.ipynb` | Random split, leave-one-institution-out, size-matched holdout, and diagnostics |
| `notebooks/03_combat_harmonization.ipynb` | ComBat harmonization (own implementation, checked against `neuroCombat`) and its evaluation |
| `scripts/confound_baseline.py` | Exploratory baseline that predicts diagnosis from age, sex and head motion only |
| `scripts/make_figures.py` | Rebuilds every figure and table from the files in `results/` (runs no models) |
| `results/` | The saved outputs of the full runs, plus the subject table |
| `figures/` | Figures (PDF and PNG) and tables (CSV) for the paper |
| `requirements.txt` | Package versions used |

## How to reproduce

The notebooks were run in Google Colab in December 2026. Colab pins pandas 2.2.3, so notebook 1 installs `nilearn==0.13.1` and `pandas==2.2.3`; after that cell, use Runtime > Restart session and run all cells.

1. **Notebook 1.** Run all cells. It downloads the data (this can take a long time) and writes `abide_cc200_corr.npz`, `abide_subjects_table.csv` and `abide_site_summary.csv`. The large `.npz` file is not stored in this repository.
2. **Notebook 2.** Put the files from step 1 where the notebook can read them (set `DATA_DIR` in the settings cell). Run once with `QUICK_TEST = True` to check for errors, then once with `QUICK_TEST = False`. The full run can take over an hour.
3. **Notebook 3.** Needs the files from step 1 and the notebook 2 result files in the same folder. Same quick-test-then-full-run routine. The full run can take over an hour.
4. **Figures and tables.** `python scripts/make_figures.py results figures`

Quick-test results are for checking the code only and must never be used for reporting. The scripts refuse to build figures from them.

## Data

The ABIDE data are **not** redistributed here. Notebook 1 retrieves them with `nilearn.datasets.fetch_abide_pcp` from the Preprocessed Connectomes Project (C-PAC pipeline, band-pass filtered, no global signal regression, quality-checked subjects, Craddock 200-region atlas).

- ABIDE I: Di Martino et al. (2014), Molecular Psychiatry 19:659-667. Each contributing site had local ethics approval or a waiver to share anonymized data.
- `results/abide_subjects_table.csv` is derived from the public ABIDE phenotypic file (subject ID, site, diagnosis, sex, age, IQ, head motion, scan length). It contains no images.
- Please follow the ABIDE and Preprocessed Connectomes Project terms of use and acknowledgement requirements, and do not attempt to identify participants.

## Software

Python 3.13 on Google Colab, nilearn 0.13.1, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, SciPy 1.16.3. Random seed 20261208.

## Use of AI assistance

The study design, analysis code, figures and first drafts of the manuscript were developed with the assistance of an AI model (Claude, Anthropic). The author ran the analyses, checked the reported numbers against the output files, and is responsible for the content.

## License and citation

Code is released under the MIT License (see `LICENSE`). Citation details will be added when the manuscript is available.

Author: [YOUR FULL NAME] (GitHub: AmalFaisalkhann)

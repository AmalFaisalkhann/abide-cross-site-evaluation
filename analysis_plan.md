# Analysis Plan: Cross-Site Generalization of Machine Learning Autism Classification on ABIDE

Draft v1, 8 December 2026. Written before any classification model was run. Only the data download and feature building (Notebook 1) had been completed.

## 1. Research question
When a machine learning model is trained to tell autistic people from typical controls using resting-state fMRI connectivity, how much does its accuracy fall when it is tested on an institution it has never seen, compared with a random test group of the same size and class mix?

Hypotheses, stated before seeing results:
- H1: accuracy on an unseen institution is lower than accuracy on a size-matched random holdout. A null result (no difference) will be reported with equal prominence.
- H2: harmonizing scanner effects with ComBat, fitted on training data only, changes unseen-institution accuracy. The direction is not specified in advance.
- Secondary: the connectivity features contain enough information to identify which institution a scan came from (a possible site shortcut).

## 2. Data
- ABIDE I, preprocessed data from the Preprocessed Connectomes Project: C-PAC pipeline, band-pass filtering on, no global signal regression, quality-checked subjects only, Craddock 200-region atlas.
- Features: plain Pearson correlation between all region pairs, Fisher z-transformed, upper triangle only (19,900 features per person).
- Final sample: 856 people (398 autism, 458 typical controls) from 20 site datasets. People with invalid (non-finite) features were excluded. No other exclusions in the main analysis.
- The 20 site datasets are merged into 17 institutions (UM_1 and UM_2, LEUVEN_1 and LEUVEN_2, UCLA_1 and UCLA_2), because the same institution should not appear in both training and test data.
- Majority-class baseline (always predict control): 53.5%.

## 3. Model
- Features are standardized inside each training set only.
- Primary model: linear support vector machine with L2 penalty, C = 1, squared hinge loss. No hyperparameter tuning.
- Robustness check: L2-penalized logistic regression, C = 1.
- No deep learning models (cost and complexity). This is listed as a limitation.

## 4. Evaluation schemes
- A. Repeated random split: 50 stratified 80/20 splits, stratified by institution and diagnosis.
- B. Leave-one-institution-out (primary): train on 16 institutions, test on the 17th, repeated for every institution.
- C. Size-matched random holdout: for each institution, draw a random test group with the same number of autism and control participants from all institutions, train on the rest, and repeat 20 times.

## 5. Outcomes
- Primary outcome: pooled accuracy across all 856 people under B, where each person is predicted by a model that never saw their institution.
- Primary comparison: accuracy under B minus accuracy under C, averaged over institutions weighted by institution size.
- Secondary outcomes: balanced accuracy, sensitivity (autism recall), specificity, and AUC, per institution and pooled. Institutions with fewer than 30 people are flagged as unreliable. No institution is dropped.

## 6. Uncertainty
- Main interval: bootstrap over institutions (2,000 resamples). The person-level bootstrap interval is also reported for reference.
- A difference smaller than its own interval will not be described as an effect.
- A permutation test on the final model is planned for the later analysis stage.

## 7. Diagnostics
- Site predictability: predict institution from the features with 5-fold cross-validation, compared with the largest-class chance rate (19.9%).
- Motion-only classifier: predict diagnosis from mean framewise displacement alone under leave-one-institution-out.

## 8. Sensitivity analyses
- All 20 site datasets treated as separate sites.
- Exclude people with mean framewise displacement above 0.5 mm (10 people). This cutoff is fixed now, before results.
- Logistic regression in place of the SVM.

## 9. Harmonization (Notebook 3)
- ComBat with age and sex as covariates. Diagnosis is never used as a covariate, because it is unknown for test people.
- Parameters are fitted on training data. For a held-out institution, its site parameters are estimated from its unlabeled features only. This is a disclosed compromise.
- Compared with the no-harmonization arm under schemes A, B and C.

## 10. Rules
- Seeds are fixed and package versions are logged for every run.
- This plan is frozen. Any later change is recorded as a dated note, and both versions of the result are reported.
- Results from trial runs (quick tests) are never used in the paper.
- No result is chosen as the best of several runs.

## 11. Known limitations
- ABIDE is mostly male (83.6%), mostly young, and mostly people with average or above-average IQ, so results may not generalize.
- Several institutions are small. Accuracy near 65% is far from clinical diagnostic use, and the positive predictive value at real-world prevalence is low.
- Only one atlas, one connectivity measure, and one preprocessing pipeline are used.
- Observational data: no claims about causes.

## Addendum 1 (9 December 2026): additions made after results were seen
The original plan above is unchanged. This note records everything that was added or clarified after the Notebook 2 and Notebook 3 results were seen.
- No pre-specified analysis was changed, dropped or re-run. Every full run was done once, after a quick test, and quick-test numbers were not used.
- Exploratory analyses added after the Notebook 2 results were seen: (1) the spread across institutions of per-institution sensitivity and specificity, and the mean absolute gap between them, with and without ComBat; (2) institution identification after ComBat, with ComBat fitted inside each training fold.
- Descriptive analyses added in the figure script: a comparison of the autism and control groups on age, sex, IQ and head motion (Table 4), and the 95% interval for pooled accuracy with ComBat, computed by the same bootstrap over institutions from the per-institution counts.
- ComBat implementation: our own implementation of parametric empirical-Bayes ComBat, checked against neuroCombat 0.2.12 (maximum difference 4e-14 on synthetic data). For a held-out unseen institution, its additive and multiplicative effects are estimated from its own unlabeled features, with covariate effects, grand mean and pooled variance from the training institutions and priors averaged over the training institutions.
- Still pending from the original plan: the permutation test on the final model.

## Addendum 2 (December 2026): confound-only baseline
- Added after the Notebook 3 results were seen, prompted by a recent preprint in which a model using only age, sex, brain volume and site outperformed brain-based models (Akar et al., 2026). This is exploratory.
- A logistic regression using only age, sex and mean framewise displacement (no brain connectivity) was evaluated under leave-one-institution-out, and under the same 50 random 80/20 splits with and without institution indicators. Script: scripts/confound_baseline.py; output: results/confound_baseline.json.
- No pre-specified analysis was changed.

# Planned notebooks

00_environment_check.ipynb is executed and verified on synthetic data only. The project notebooks below are outlines for future implementation, not completed experiments.

| Notebook | Content |
|---|---|
| 00_project_overview.ipynb | Problem, objectives, source, dictionary, model families, reproducibility |
| 01_eda_and_quality.ipynb | Distributions, class imbalance, quality, -1 sentinels, class balance and source limitations, duplicates |
| 02_preprocessing.ipynb | Cleaning, encoding, scaling, outliers, engineering, imbalance comparisons |
| 03_feature_selection.ipynb | Filters, wrappers, RFE, embedded selection, PCA, stability and cost |
| 04_logistic_regression.ipynb | Baseline, regularization, solvers, interpretation, tuning |
| 05_support_vector_machines.ipynb | Linear/kernels, scaling, support vectors, tuning, calibration |
| 06_decision_trees.ipynb | Structure, criteria, pruning, interpretation, stability |
| 07_final_comparison.ipynb | Frozen finalists, one test evaluation, explanations, winner, limitations |
| 08_prediction_and_export.ipynb | Save/load full pipeline, new-record and batch prediction |
| 09_extended_demonstrations.ipynb | Synthetic geometry, leakage traps, XOR, noise probes, unsupported-data examples |

Every section: objective → short explanation → code → result → interpretation → decision. Use shared reusable code for final pipelines when implemented; do not copy diverging preprocessing across notebooks.

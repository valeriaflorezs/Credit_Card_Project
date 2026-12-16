# Credit Card Default Risk

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Conda](https://img.shields.io/badge/Environment-Conda-44A833?style=for-the-badge&logo=anaconda&logoColor=white)](https://www.anaconda.com/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24266557.svg)](https://doi.org/10.5281/zenodo.24266557)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

**English** · [Español](README.es.md)

End-to-end machine learning project that predicts whether a credit card client will default on next month's payment. It covers ETL and EDA, a factorial benchmark of 112 model configurations under nested cross-validation, statistical comparison of the results, interpretability (SHAP and LIME), an original model built from scratch (**CS-FOF**, a cost-sensitive Fisher oblique forest) and an interactive dashboard deployed on Render.

**Live dashboard:** <https://dash-credit-kv.onrender.com> · dashboard source: [KathBarrera/dash_credit_kv](https://github.com/KathBarrera/dash_credit_kv)

Final project for the Machine Learning course at Universidad del Norte (Barranquilla, Colombia).

---

## Highlights

- **Factorial experimental design:** 7 models × 4 class-balancing techniques × 4 hyperparameter search methods = **112 combinations**, all evaluated with **nested cross-validation (5 outer × 5 inner folds)** on the same folds.
- **Original model (CS-FOF):** a random forest whose nodes can split on a linear combination of features, using a cost-weighted Fisher discriminant direction. Implemented from scratch in NumPy (`src/original_model.py`), covered by unit tests and documented in a [model card](MODEL_CARD.md) (in Spanish).
- **Statistical rigor:** Friedman/Nemenyi, Nadeau–Bengio corrected t-test with Holm adjustment, Wilcoxon, DeLong and McNemar tests, plus bootstrap confidence intervals.
- **Interpretability:** SHAP across all 5 folds, LIME vs. SHAP agreement, and exact Shapley values per feature group in the dashboard.
- **Reproducibility:** pinned dependencies, serialized model artifacts with metadata, CI that runs the test suite on every push, a Jupyter Book report and a Zenodo DOI.

## Results

Best combination per model under nested 5 × 5 cross-validation (F1 of the default class, the primary metric):

| Model (best combination) | F1 (default class) | ROC-AUC |
|---|---|---|
| **CS-FOF** (class weights, random search) | **0.5479 ± 0.0054** | **0.7847** |
| XGBoost (class weights, Optuna) | 0.5466 ± 0.0091 | 0.7828 |
| Random Forest (class weights, random search) | 0.5452 ± 0.0077 | 0.7831 |

What the results show, and what they do not:

- Class balancing lifts minority-class F1 from about **0.38** (logistic regression, no balancing) to **0.52–0.55**. Most of that gain comes from shifting the decision threshold; ROC-AUC barely changes across balancing techniques.
- CS-FOF has the highest mean F1 and ROC-AUC and the lowest fold-to-fold variability of the top three models. It is significantly better than SVM, KNN, decision tree, logistic regression and Naive Bayes, but **not** significantly better than XGBoost or Random Forest.
- On other credit datasets it stays competitive on German and Australian data, but XGBoost clearly beats it on the highly imbalanced Polish bankruptcy dataset (4 % positives).
- A stacking ensemble built around CS-FOF (**HIB**) reached F1 0.5505 vs. 0.5468 for XGBoost on new seeds (25 folds). The gain is small, and the Nadeau–Bengio test does not confirm it.
- CS-FOF's raw probabilities are the best calibrated of the top three (Brier 0.168, ECE 0.180). Isotonic recalibration brings ECE down to 0.003 for every model.

Full analysis, limitations and future work are in [`conclusiones.md`](conclusiones.md) and the notebooks (in Spanish).

![SHAP feature importance across the 5 folds](results/figures/shap_importance_by_fold.png)

## Architecture

```mermaid
flowchart LR
    A["UCI dataset<br/>Default of Credit Card Clients"] --> B["ETL + EDA<br/>notebooks/00_eda"]
    B --> C["Preprocessing inside each fold<br/>src/preprocessing.py"]
    C --> D["Nested CV 5 × 5<br/>src/nested_cv.py"]
    D --> E["112 combinations<br/>models × balancing × search"]
    D --> F["CS-FOF / HIB<br/>src/original_model.py"]
    E & F --> G["Statistical comparison<br/>src/stats_comparison.py"]
    G --> H["Serialized artifacts<br/>artifacts/*.joblib"]
    H --> I["Dash dashboard<br/>(Render)"]
```

| Factor | Levels |
|---|---|
| Models | Logistic regression, decision tree, Random Forest, XGBoost, SVM, KNN, Naive Bayes (plus CS-FOF, LightGBM and CatBoost as references) |
| Balancing | None, SMOTE, ADASYN, class weights |
| Hyperparameter search | Grid search, random search, Bayesian optimization (Optuna, TPE), genetic algorithm (DEAP) |

Five models run locally on CPU (80 combinations); SVM and KNN run on Google Colab with a T4 GPU (32 combinations). Comparability between both environments is checked in `notebooks/08_tabla_maestra_svm.ipynb`.

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI Machine Learning Repository): clients of a Taiwanese bank, April–September 2005. After removing 35 exact duplicates the working set has 29,965 rows and 21 columns, with about 22 % defaults. See [`DATA_STATEMENT.md`](DATA_STATEMENT.md). Raw and processed data are not versioned.

## Tech stack

Python 3.13 · pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · LightGBM · CatBoost · Optuna · DEAP · SHAP · LIME · SciPy · statsmodels · scikit-posthocs · Matplotlib · Seaborn · Plotly · Jupyter Book · pytest · GitHub Actions. Dashboard: Dash + Plotly, served with gunicorn on Render.

## Repository structure

```text
Credit_Card_Project/
├── artifacts/        # Serialized models (joblib) and their metadata
├── data/processed/   # Processed datasets (not versioned)
├── experiments/      # Design, confirmatory protocols and final statistical comparison
├── logs/             # Execution logs (heavier ones as .log.gz)
├── notebooks/        # EDA, baseline, experiments, analysis, interpretability, CS-FOF
├── results/          # Master tables, metrics and figures
├── src/              # Reusable modules (pipeline, models, CV, optimization, stats)
├── tests/            # pytest suite for CS-FOF and the artifacts
├── MODEL_CARD.md     # CS-FOF model card
├── _config.yml, _toc.yml   # Jupyter Book configuration
└── requirements.txt
```

## Notebooks

| Notebook | Content |
|---|---|
| `00_eda.ipynb` | EDA and construction of `data/processed/dataset_final.csv` |
| `01_baseline_logistic.ipynb` | Baseline: logistic regression with an 80/20 split |
| `02_setup_check.ipynb`, `03_pipeline_dev.ipynb` | Environment check and pipeline development (synthetic data) |
| `04_run_experiments.ipynb` | Nested 5 × 5 validation of the 112 combinations |
| `05_results_analysis.ipynb` | Results table, ROC-AUC/PR-AUC, Friedman/Nemenyi, DeLong, calibration and complexity |
| `06_interpretability.ipynb` | SHAP (XGBoost and Random Forest) and LIME vs. SHAP |
| `08_tabla_maestra_svm.ipynb` | Consolidated master table and SVM comparability |
| `09_anytime_multifidelidad.ipynb` | Anytime curves of the four optimizers and comparison with Hyperband |
| `10_modelo_original_cs_fof.ipynb` | CS-FOF, LightGBM and CatBoost vs. the best of the 112 combinations |
| `12_colab_5x5.ipynb` | SVM and KNN runs on Colab GPU |

## Getting started

Requires [Anaconda or Miniconda](https://www.anaconda.com/download).

```bash
conda create --name creditcard python=3.13 -y
conda activate creditcard
pip install -r requirements.txt
python -m pytest tests/ -q
```

Rebuild the main result tables from the repository root:

```bash
python -m src.master_table
python -m src.build_master_table_e3   # joins the 112 combinations with CS-FOF, LightGBM and CatBoost
python -m src.svm_comparability
python -m src.anytime_study --models logistic_regression decision_tree xgboost --folds 0 1 2
python -m src.interpretability_multi
```

## Citation

If you use this software or its results, please cite it with the metadata in [`CITATION.cff`](CITATION.cff) (DOI [10.5281/zenodo.24266557](https://doi.org/10.5281/zenodo.24266557)).

## Authors

- **Valeria Florez Sarmiento** · [GitHub](https://github.com/valeriaflorezs)
- **Katherin Barrera López** · [GitHub](https://github.com/KathBarrera)

Released under the [MIT License](LICENSE).

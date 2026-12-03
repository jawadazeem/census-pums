# Census Washington Workforce

The backend loads and cleans the Washington ACS person file once. The Dash frontend imports the Python functions directly inside callbacks.

```text
backend/
  classification.py
  clustering.py
  data.py
  modeling.py
  plots.py
  statistics.py
  services.py
```

## Setup

Activate the Conda environment you already use, then install the backend packages:

```bash
conda activate YOUR_ENVIRONMENT
conda install -c conda-forge pandas numpy scipy scikit-learn statsmodels matplotlib
python scripts/extract_data.py
```

For the complete analysis, run:

```bash
python -m backend
```

Use `python -m backend --quick` for cleaning and initial statistics only.

The backend covers descriptive statistics, covariance and correlation, normality checks, t-tests and F-tests, outliers, regression, VIF, PCA, classification, and clustering. It also saves Q-Q and PCA variance figures for the report.

The frontend should import `load_dashboard_data()`, `filter_workers()`, and the analysis functions from `backend.services`. CSV or JSON result files are not used between the backend and Dash.

`PWGTP` is used for population summaries. The hypothesis tests and models treat the ACS respondent rows as an unweighted sample, so their results describe associations rather than causal effects. Classification predicts whether a worker is above the ACS-weighted median wage, and wage itself is not included as a classifier input. Classification and clustering use reproducible 10,000-row samples because k-nearest neighbors and silhouette calculations become expensive on all 180,301 rows.

Classification compares logistic regression, KNN, and LDA. Clustering uses k-means and returns elbow values, silhouette scores, and cluster profiles. The selected k is the candidate with the highest silhouette score.

The dataset is stored as three archive parts under `data/raw/`. `extract_data.py` joins them, verifies the archive, and restores the original CSV.

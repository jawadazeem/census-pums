from __future__ import annotations

import argparse
from pathlib import Path

from backend.classification import run_classification
from backend.clustering import run_clustering
from backend.data import (
    DEFAULT_INPUT,
    clean_person_data,
    descriptive_tables,
    load_source,
    validate_input_file,
)
from backend.modeling import (
    calculate_vif,
    compare_outlier_sensitivity,
    flag_outliers,
    run_pca_svd,
    run_regression,
)
from backend.plots import save_pca_variance_plot, save_wage_qq_plot
from backend.statistics import covariance_and_correlation, hypothesis_tests, normality_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Washington workforce backend analysis.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--plots-dir", type=Path, default=Path("figures"))
    parser.add_argument("--quick", action="store_true", help="Run cleaning and initial statistics only.")
    args = parser.parse_args()

    print("Washington Workforce Backend")
    print("----------------------------")
    print("[1/7] Validating and cleaning the ACS person file...")
    metadata = validate_input_file(args.input)
    workers, audit = clean_person_data(load_source(metadata))
    print(f"      Raw records: {metadata['raw_rows']:,}")
    print(f"      Employed respondents age 16+: {len(workers):,}")
    print(f"      Weighted population: {audit['weighted_population']:,}")
    print(f"      Work-from-home records preserved: {audit['work_from_home_records']:,}")

    print("[2/7] Calculating descriptive and statistical results...")
    numeric, _ = descriptive_tables(workers)
    wage = numeric.set_index("variable").loc["WAGP"]
    _, correlation = covariance_and_correlation(workers)
    normality, _ = normality_results(workers, random_state=3654)
    tests = hypothesis_tests(workers)
    print(f"      Weighted mean wage: ${wage['weighted_mean']:,.2f}")
    print(f"      Weighted median wage: ${wage['weighted_median']:,.2f}")
    print(f"      Wage-hours correlation: {correlation.loc['WAGP', 'WKHP']:.2f}")
    print(f"      Normality tests produced: {len(normality)}")
    print(tests[["test", "statistic", "p_value", "conclusion_alpha_0_05"]].to_string(index=False))
    save_wage_qq_plot(workers, args.plots_dir / "wage_qq.png")

    print("[3/7] Flagging outliers...")
    outliers = flag_outliers(workers)
    print(outliers["rules"].to_string(index=False))

    if args.quick:
        print(f"Quick run complete. Saved {args.plots_dir / 'wage_qq.png'}")
        return

    print("[4/7] Running regression and sensitivity checks...")
    regression = run_regression(workers)
    print(regression["metrics"].to_string(index=False))
    print(compare_outlier_sensitivity(workers).to_string(index=False))
    print("VIF:")
    print(calculate_vif(workers).to_string(index=False))

    print("[5/7] Running PCA and SVD...")
    pca = run_pca_svd(workers)
    print(pca["components"].to_string(index=False))
    save_pca_variance_plot(pca, args.plots_dir / "pca_variance.png")

    print("[6/7] Comparing classification models...")
    classification = run_classification(workers)
    print(classification["metrics"].to_string(index=False))

    print("[7/7] Comparing k-means and Gaussian-mixture clustering...")
    clustering = run_clustering(workers)
    print(clustering["comparison"].to_string(index=False))
    print("Backend analysis complete. Dash can import functions from backend.services.")
    print(f"Diagnostic plots saved under {args.plots_dir}")


if __name__ == "__main__":
    main()

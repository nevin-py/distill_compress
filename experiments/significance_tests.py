"""
Statistical Significance Tests for Model Comparison.

Implements:
1. Paired t-tests between models
2. Bootstrap confidence intervals
3. McNemar's test for classifier comparison
4. Effect size (Cohen's d)

Generates publication-ready statistical analysis.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import itertools

import numpy as np
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, mannwhitneyu
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class StatisticalResult:
    """Result of a statistical test."""
    test_name: str
    model_a: str
    model_b: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    significant_at_05: bool = False
    significant_at_01: bool = False


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def bootstrap_ci(
    data: np.ndarray,
    statistic_func=np.mean,
    n_bootstrap: int = 10000,
    confidence: float = 0.95
) -> Tuple[float, float]:
    """Calculate bootstrap confidence interval."""
    bootstrap_stats = []
    n = len(data)
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        bootstrap_stats.append(statistic_func(sample))
    
    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_stats, alpha * 100)
    upper = np.percentile(bootstrap_stats, (1 - alpha) * 100)
    
    return lower, upper


def paired_bootstrap_test(
    x: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 10000
) -> float:
    """Bootstrap test for paired samples. Returns p-value."""
    observed_diff = np.mean(x) - np.mean(y)
    
    # Under null hypothesis, the difference has mean 0
    # Shift differences to be centered at 0
    diff = x - y
    centered_diff = diff - np.mean(diff)
    
    count = 0
    for _ in range(n_bootstrap):
        sample = np.random.choice(centered_diff, size=len(diff), replace=True)
        if np.abs(np.mean(sample)) >= np.abs(observed_diff):
            count += 1
    
    return count / n_bootstrap


def mcnemar_test(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    labels: np.ndarray
) -> Tuple[float, float]:
    """
    McNemar's test for comparing classifiers.
    
    Returns (chi2_statistic, p_value)
    """
    correct_a = (predictions_a == labels)
    correct_b = (predictions_b == labels)
    
    # Create contingency table
    # b01: A wrong, B correct
    # b10: A correct, B wrong
    b01 = np.sum(~correct_a & correct_b)
    b10 = np.sum(correct_a & ~correct_b)
    
    # McNemar statistic with continuity correction
    if b01 + b10 == 0:
        return 0.0, 1.0
    
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)
    
    return chi2, p_value


def run_paired_tests(
    results_a: List[float],
    results_b: List[float],
    model_a: str,
    model_b: str
) -> List[StatisticalResult]:
    """Run comprehensive paired statistical tests."""
    a = np.array(results_a)
    b = np.array(results_b)
    
    tests = []
    
    # 1. Paired t-test
    t_stat, t_pval = ttest_rel(a, b)
    tests.append(StatisticalResult(
        test_name="Paired t-test",
        model_a=model_a,
        model_b=model_b,
        statistic=t_stat,
        p_value=t_pval,
        effect_size=cohens_d(a, b),
        significant_at_05=t_pval < 0.05,
        significant_at_01=t_pval < 0.01
    ))
    
    # 2. Wilcoxon signed-rank test (non-parametric)
    if len(a) >= 5:  # Need enough samples
        try:
            w_stat, w_pval = wilcoxon(a, b)
            tests.append(StatisticalResult(
                test_name="Wilcoxon signed-rank",
                model_a=model_a,
                model_b=model_b,
                statistic=w_stat,
                p_value=w_pval,
                significant_at_05=w_pval < 0.05,
                significant_at_01=w_pval < 0.01
            ))
        except ValueError:
            pass  # All differences are zero
    
    # 3. Bootstrap test
    boot_pval = paired_bootstrap_test(a, b)
    diff_ci = bootstrap_ci(a - b)
    tests.append(StatisticalResult(
        test_name="Bootstrap (10k samples)",
        model_a=model_a,
        model_b=model_b,
        statistic=np.mean(a) - np.mean(b),
        p_value=boot_pval,
        ci_lower=diff_ci[0],
        ci_upper=diff_ci[1],
        significant_at_05=boot_pval < 0.05,
        significant_at_01=boot_pval < 0.01
    ))
    
    return tests


def generate_significance_latex(
    all_tests: Dict[str, List[StatisticalResult]],
    output_path: str
):
    """Generate LaTeX table for statistical significance."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Statistical significance tests comparing KAN with baselines. "
        r"Effect size (Cohen's d): small ($|d|<0.2$), medium ($0.2 \leq |d| < 0.8$), large ($|d| \geq 0.8$). "
        r"$^{*}$: $p < 0.05$, $^{**}$: $p < 0.01$.}",
        r"\label{tab:significance}",
        r"\small",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Dataset & Comparison & t-stat & p-value & Cohen's d & 95\% CI (diff) \\",
        r"\midrule"
    ]
    
    for dataset, tests in all_tests.items():
        first = True
        for test in tests:
            if test.test_name != "Paired t-test":
                continue
            
            # Find corresponding bootstrap for CI
            boot_test = next((t for t in tests if t.test_name.startswith("Bootstrap") 
                            and t.model_a == test.model_a and t.model_b == test.model_b), None)
            
            ds_col = dataset.upper() if first else ""
            first = False
            
            sig_marker = ""
            if test.significant_at_01:
                sig_marker = "$^{**}$"
            elif test.significant_at_05:
                sig_marker = "$^{*}$"
            
            comparison = f"{test.model_a} vs {test.model_b}"
            t_stat = f"{test.statistic:.3f}"
            p_val = f"{test.p_value:.4f}{sig_marker}"
            effect = f"{test.effect_size:.3f}" if test.effect_size else "-"
            
            if boot_test and boot_test.ci_lower is not None:
                ci_str = f"[{boot_test.ci_lower*100:.2f}, {boot_test.ci_upper*100:.2f}]"
            else:
                ci_str = "-"
            
            lines.append(f"{ds_col} & {comparison} & {t_stat} & {p_val} & {effect} & {ci_str} \\\\")
        
        lines.append(r"\midrule")
    
    lines[-1] = r"\bottomrule"
    
    lines.extend([
        r"\end{tabular}",
        r"\end{table*}"
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def analyze_results_file(results_path: str) -> Dict:
    """Load and analyze results from aggregated JSON."""
    with open(results_path) as f:
        results = json.load(f)
    
    # Group by dataset
    by_dataset = {}
    for key, data in results.items():
        dataset = data['dataset']
        if dataset not in by_dataset:
            by_dataset[dataset] = {}
        by_dataset[dataset][data['model']] = data
    
    return by_dataset


def run_all_significance_tests(results_by_dataset: Dict, reference_model: str = 'kan') -> Dict:
    """Run significance tests for all dataset-model combinations."""
    all_tests = {}
    
    for dataset, models in results_by_dataset.items():
        if reference_model not in models:
            continue
        
        ref_data = models[reference_model]
        ref_results = ref_data.get('individual_accuracies', 
                                    [ref_data['accuracy_mean']] * 3)
        
        dataset_tests = []
        
        for model_name, model_data in models.items():
            if model_name == reference_model:
                continue
            
            other_results = model_data.get('individual_accuracies',
                                           [model_data['accuracy_mean']] * 3)
            
            tests = run_paired_tests(ref_results, other_results, reference_model, model_name)
            dataset_tests.extend(tests)
        
        all_tests[dataset] = dataset_tests
    
    return all_tests


def main():
    parser = argparse.ArgumentParser(description='Statistical Significance Analysis')
    parser.add_argument('--results-file', type=str, required=True,
                       help='Path to aggregated results JSON')
    parser.add_argument('--output-dir', type=str, default='results/stats',
                       help='Output directory')
    parser.add_argument('--reference-model', type=str, default='kan',
                       help='Reference model for comparisons')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    print("Loading results...")
    results_by_dataset = analyze_results_file(args.results_file)
    
    # Run tests
    print("Running significance tests...")
    all_tests = run_all_significance_tests(results_by_dataset, args.reference_model)
    
    # Save results
    tests_serializable = {
        dataset: [{
            'test_name': t.test_name,
            'model_a': t.model_a,
            'model_b': t.model_b,
            'statistic': float(t.statistic) if t.statistic is not None else None,
            'p_value': float(t.p_value) if t.p_value is not None else None,
            'effect_size': float(t.effect_size) if t.effect_size is not None else None,
            'ci_lower': float(t.ci_lower) if t.ci_lower is not None else None,
            'ci_upper': float(t.ci_upper) if t.ci_upper is not None else None,
            'significant_05': bool(t.significant_at_05),
            'significant_01': bool(t.significant_at_01)
        } for t in tests]
        for dataset, tests in all_tests.items()
    }
    
    with open(os.path.join(args.output_dir, 'significance_tests.json'), 'w') as f:
        json.dump(tests_serializable, f, indent=2)
    
    generate_significance_latex(all_tests, os.path.join(args.output_dir, 'significance_table.tex'))
    
    # Print summary
    print("\n" + "=" * 60)
    print("STATISTICAL SIGNIFICANCE SUMMARY")
    print("=" * 60)
    
    for dataset, tests in all_tests.items():
        print(f"\n{dataset.upper()}:")
        for t in tests:
            if t.test_name == "Paired t-test":
                sig = "**" if t.significant_at_01 else ("*" if t.significant_at_05 else "ns")
                print(f"  {t.model_a} vs {t.model_b}: t={t.statistic:.3f}, p={t.p_value:.4f} ({sig}), d={t.effect_size:.3f}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Main Experiment Runner for KAN Knowledge Distillation.

This script runs the complete evaluation suite with academic rigor:
1. Multi-dataset evaluation (IMDB, SST-2, Yelp, Amazon, Rotten Tomatoes)
2. Multiple baselines (DistilBERT, TinyBERT, MobileBERT, Simple MLP)
3. Our KAN models (TinyKAN, TinyKANv2)
4. Statistical significance (3-5 seeds)
5. Inference benchmarking

Usage:
    # Full evaluation (recommended for paper)
    python run_experiments.py --full
    
    # Quick test run
    python run_experiments.py --quick
    
    # Custom configuration
    python run_experiments.py --seeds 5 --epochs 15 --datasets imdb sst2 yelp amazon
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_command(cmd: list, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60 + '\n')
    
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='Run Complete Evaluation Suite')
    
    # Presets
    parser.add_argument('--full', action='store_true', 
                       help='Full evaluation for paper (5 seeds, all datasets, all models)')
    parser.add_argument('--quick', action='store_true',
                       help='Quick test run (1 seed, 2 datasets, 2 epochs)')
    
    # Custom configuration
    parser.add_argument('--seeds', type=int, default=3, help='Number of random seeds')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--datasets', nargs='+', 
                       default=['imdb', 'sst2', 'rotten_tomatoes'],
                       help='Datasets to evaluate')
    parser.add_argument('--models', nargs='+',
                       default=['kan', 'kan-v2', 'distilbert', 'tinybert', 'simple-mlp'],
                       help='Models to evaluate')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    
    # Component selection
    parser.add_argument('--skip-training', action='store_true', help='Skip training, only benchmark')
    parser.add_argument('--skip-benchmark', action='store_true', help='Skip inference benchmark')
    parser.add_argument('--train-subset', type=int, default=None, help='Limit training samples')
    parser.add_argument('--test-subset', type=int, default=None, help='Limit test samples')
    
    args = parser.parse_args()
    
    # Apply presets
    if args.full:
        args.seeds = 5
        args.epochs = 15
        args.datasets = ['imdb', 'sst2', 'yelp', 'amazon_polarity', 'rotten_tomatoes']
        args.models = ['kan', 'kan-v2', 'distilbert', 'tinybert', 'mobilebert', 'bert-pkd', 'simple-mlp']
        print("Running FULL evaluation suite for paper submission")
    elif args.quick:
        args.seeds = 1
        args.epochs = 2
        args.datasets = ['imdb', 'sst2']
        args.models = ['kan', 'simple-mlp']
        args.train_subset = 1000
        args.test_subset = 500
        print("Running QUICK test evaluation")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"kan_distillation_{timestamp}"
    output_dir = os.path.join(args.output_dir, experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save configuration
    config = vars(args).copy()
    config['experiment_name'] = experiment_name
    config['timestamp'] = timestamp
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n{'#'*60}")
    print(f"# KAN KNOWLEDGE DISTILLATION EVALUATION SUITE")
    print(f"# Experiment: {experiment_name}")
    print(f"{'#'*60}")
    print(f"\nConfiguration:")
    print(f"  Seeds: {args.seeds}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Datasets: {args.datasets}")
    print(f"  Models: {args.models}")
    print(f"  Output: {output_dir}")
    
    success = True
    
    # Step 1: Train teacher if not exists
    teacher_checkpoint = 'checkpoints/teacher_best.pt'
    if not os.path.exists(teacher_checkpoint):
        print("\n[Step 1] Training teacher model...")
        cmd = [
            sys.executable, 'train_full.py',
            '--teacher-epochs', '3',
            '--student-epochs', '0',
            '--batch-size', str(args.batch_size)
        ]
        if not run_command(cmd, "Teacher Training"):
            print("Warning: Teacher training failed. Using untrained teacher.")
    else:
        print(f"\n[Step 1] Teacher checkpoint exists: {teacher_checkpoint}")
    
    # Step 2: Run multi-dataset evaluation
    if not args.skip_training:
        print("\n[Step 2] Running multi-dataset evaluation...")
        
        cmd = [
            sys.executable, 'experiments/run_evaluation.py',
            '--models'] + args.models + [
            '--datasets'] + args.datasets + [
            '--seeds', str(args.seeds),
            '--epochs', str(args.epochs),
            '--batch-size', str(args.batch_size),
            '--output-dir', output_dir,
            '--experiment-name', 'evaluation'
        ]
        
        if args.train_subset:
            cmd.extend(['--train-subset', str(args.train_subset)])
        if args.test_subset:
            cmd.extend(['--test-subset', str(args.test_subset)])
        
        if not run_command(cmd, "Multi-Dataset Evaluation"):
            print("Error: Evaluation failed!")
            success = False
    else:
        print("\n[Step 2] Skipping training (--skip-training)")
    
    # Step 3: Run inference benchmarks
    if not args.skip_benchmark:
        print("\n[Step 3] Running inference benchmarks...")
        
        benchmark_models = ['teacher'] + args.models
        cmd = [
            sys.executable, 'experiments/benchmark_inference.py',
            '--models'] + benchmark_models + [
            '--output-dir', os.path.join(output_dir, 'benchmarks')
        ]
        
        if not run_command(cmd, "Inference Benchmarking"):
            print("Warning: Benchmark failed!")
    else:
        print("\n[Step 3] Skipping benchmark (--skip-benchmark)")
    
    # Step 4: Generate final report
    print("\n[Step 4] Generating final report...")
    generate_final_report(output_dir, args)
    
    print(f"\n{'#'*60}")
    print(f"# EVALUATION COMPLETE")
    print(f"# Results saved to: {output_dir}")
    print(f"{'#'*60}")
    
    if success:
        print("\nNext steps for paper:")
        print("1. Review results in results/ directory")
        print("2. Copy LaTeX tables to paper")
        print("3. Generate figures from benchmark data")
        print("4. Update theoretical_analysis.md with findings")
    
    return 0 if success else 1


def generate_final_report(output_dir: str, args):
    """Generate a comprehensive final report."""
    report_path = os.path.join(output_dir, 'REPORT.md')
    
    lines = [
        "# KAN Knowledge Distillation Evaluation Report\n",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        "## Experiment Configuration\n",
        f"- **Seeds**: {args.seeds}",
        f"- **Epochs**: {args.epochs}",
        f"- **Datasets**: {', '.join(args.datasets)}",
        f"- **Models**: {', '.join(args.models)}",
        f"- **Batch Size**: {args.batch_size}\n",
        "## Key Findings\n",
        "Please fill in after reviewing results:\n",
        "1. **Best performing model**: ",
        "2. **Compression-retention trade-off**: ",
        "3. **Cross-dataset generalization**: ",
        "4. **Inference speed observations**: \n",
        "## Files Generated\n",
        "- `evaluation_results.json`: Raw experiment results",
        "- `evaluation_aggregated.json`: Aggregated statistics",
        "- `evaluation_table.tex`: LaTeX table for paper",
        "- `benchmarks/`: Inference benchmark results",
        "- `config.json`: Experiment configuration\n",
        "## Statistical Significance\n",
        f"All results reported with {args.seeds} random seeds.\n",
        "## Citation\n",
        "```bibtex",
        "@article{kan_distillation_2024,",
        "  title={KAN for Text: Extreme Compression of BERT via Kolmogorov-Arnold Networks},",
        "  author={},",
        "  journal={},",
        "  year={2024}",
        "}",
        "```"
    ]
    
    with open(report_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"  Final report: {report_path}")


if __name__ == '__main__':
    sys.exit(main())

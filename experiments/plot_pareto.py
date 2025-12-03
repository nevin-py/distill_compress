"""
Pareto Frontier Visualization for Accuracy vs Parameters.

Creates publication-quality plots showing:
1. Accuracy vs Parameters scatter plot with Pareto frontier
2. Compression ratio vs Retention plot
3. Latency vs Accuracy tradeoff

Key for demonstrating KAN's parameter efficiency claim.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent.parent))


# Style configuration for publication
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})


# Model styling
MODEL_STYLES = {
    'kan': {'color': '#E74C3C', 'marker': '*', 'size': 200, 'label': 'KAN (Ours)'},
    'kan-v2': {'color': '#C0392B', 'marker': 'p', 'size': 150, 'label': 'KAN-v2 (Ours)'},
    'simple-mlp': {'color': '#3498DB', 'marker': 'o', 'size': 100, 'label': 'Simple MLP'},
    'distilbert': {'color': '#2ECC71', 'marker': 's', 'size': 100, 'label': 'DistilBERT'},
    'tinybert': {'color': '#9B59B6', 'marker': '^', 'size': 100, 'label': 'TinyBERT'},
    'mobilebert': {'color': '#F39C12', 'marker': 'D', 'size': 100, 'label': 'MobileBERT'},
    'bert-pkd': {'color': '#1ABC9C', 'marker': 'v', 'size': 100, 'label': 'BERT-PKD'},
    'bert': {'color': '#34495E', 'marker': 'X', 'size': 150, 'label': 'BERT (Teacher)'},
}


def compute_pareto_frontier(points: List[Tuple[float, float]], minimize_x: bool = True) -> List[int]:
    """
    Compute Pareto frontier indices.
    
    For our case: minimize params (x), maximize accuracy (y).
    """
    sorted_indices = sorted(range(len(points)), key=lambda i: points[i][0], 
                           reverse=not minimize_x)
    
    pareto_indices = []
    max_y = float('-inf')
    
    for idx in sorted_indices:
        if points[idx][1] > max_y:
            pareto_indices.append(idx)
            max_y = points[idx][1]
    
    return pareto_indices


def plot_accuracy_vs_params(
    results: Dict,
    output_path: str,
    teacher_accuracy: float = None,
    teacher_params: int = 109_483_778
):
    """
    Create accuracy vs parameters scatter plot with Pareto frontier.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Collect all points
    points = []
    models = []
    
    for key, data in results.items():
        model = data['model']
        params = data['trainable_params']
        acc = data['accuracy_mean']
        std = data.get('accuracy_std', 0)
        
        points.append((params, acc))
        models.append({
            'name': model,
            'params': params,
            'accuracy': acc,
            'std': std
        })
    
    # Add teacher point if available
    if teacher_accuracy:
        points.append((teacher_params, teacher_accuracy))
        models.append({
            'name': 'bert',
            'params': teacher_params,
            'accuracy': teacher_accuracy,
            'std': 0
        })
    
    # Compute Pareto frontier
    pareto_indices = compute_pareto_frontier(points)
    
    # Plot points
    for i, m in enumerate(models):
        style = MODEL_STYLES.get(m['name'], {'color': '#95A5A6', 'marker': 'o', 'size': 80})
        
        # Highlight Pareto-optimal points
        edgecolor = 'gold' if i in pareto_indices else 'white'
        linewidth = 2 if i in pareto_indices else 1
        
        ax.scatter(
            m['params'] / 1e6,  # Convert to millions
            m['accuracy'] * 100,
            c=style['color'],
            marker=style['marker'],
            s=style['size'],
            label=style.get('label', m['name']),
            edgecolors=edgecolor,
            linewidths=linewidth,
            zorder=10 if i in pareto_indices else 5
        )
        
        # Error bars
        if m['std'] > 0:
            ax.errorbar(
                m['params'] / 1e6,
                m['accuracy'] * 100,
                yerr=m['std'] * 100,
                fmt='none',
                color=style['color'],
                alpha=0.5,
                capsize=3
            )
    
    # Draw Pareto frontier line
    pareto_points = sorted([points[i] for i in pareto_indices], key=lambda x: x[0])
    if len(pareto_points) > 1:
        px = [p[0] / 1e6 for p in pareto_points]
        py = [p[1] * 100 for p in pareto_points]
        ax.plot(px, py, 'k--', alpha=0.5, linewidth=1.5, label='Pareto frontier')
    
    # Formatting
    ax.set_xlabel('Parameters (Millions)', fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Accuracy vs. Model Size: Pareto Efficiency Analysis', fontweight='bold')
    
    # Log scale for x-axis (params vary widely)
    ax.set_xscale('log')
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='lower right', framealpha=0.9)
    
    # Add annotation for KAN
    for m in models:
        if m['name'] == 'kan':
            ax.annotate(
                f"{m['params']/1e3:.0f}K params\n{m['accuracy']*100:.1f}%",
                (m['params'] / 1e6, m['accuracy'] * 100),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=8,
                color=MODEL_STYLES['kan']['color'],
                fontweight='bold'
            )
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))  # Also save PDF for LaTeX
    print(f"Saved plot to {output_path}")
    plt.close()


def plot_compression_vs_retention(
    results: Dict,
    output_path: str
):
    """
    Create compression ratio vs retention scatter plot.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for key, data in results.items():
        model = data['model']
        compression = data['compression_ratio']
        retention = data['retention_mean'] * 100
        
        style = MODEL_STYLES.get(model, {'color': '#95A5A6', 'marker': 'o', 'size': 80})
        
        ax.scatter(
            compression,
            retention,
            c=style['color'],
            marker=style['marker'],
            s=style['size'],
            label=style.get('label', model),
            edgecolors='white',
            linewidths=1,
            zorder=10
        )
        
        # Annotate
        ax.annotate(
            model,
            (compression, retention),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=7,
            alpha=0.7
        )
    
    # Reference lines
    ax.axhline(y=95, color='green', linestyle='--', alpha=0.5, label='95% retention')
    ax.axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90% retention')
    
    ax.set_xlabel('Compression Ratio (×)', fontweight='bold')
    ax.set_ylabel('Teacher Accuracy Retention (%)', fontweight='bold')
    ax.set_title('Compression-Retention Tradeoff', fontweight='bold')
    
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='lower left', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    print(f"Saved plot to {output_path}")
    plt.close()


def plot_latency_accuracy_tradeoff(
    results: Dict,
    output_path: str
):
    """
    Create latency vs accuracy plot.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for key, data in results.items():
        model = data['model']
        latency = data['latency_mean_ms']
        accuracy = data['accuracy_mean'] * 100
        
        style = MODEL_STYLES.get(model, {'color': '#95A5A6', 'marker': 'o', 'size': 80})
        
        ax.scatter(
            latency,
            accuracy,
            c=style['color'],
            marker=style['marker'],
            s=style['size'],
            label=style.get('label', model),
            edgecolors='white',
            linewidths=1,
            zorder=10
        )
    
    ax.set_xlabel('Inference Latency (ms)', fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Latency-Accuracy Tradeoff', fontweight='bold')
    
    ax.grid(True, alpha=0.3, linestyle='--')
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='lower right', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    print(f"Saved plot to {output_path}")
    plt.close()


def plot_multi_dataset_comparison(
    results: Dict,
    output_path: str
):
    """
    Create grouped bar chart comparing models across datasets.
    """
    # Group by model and dataset
    models = set()
    datasets = set()
    data_matrix = {}
    
    for key, data in results.items():
        models.add(data['model'])
        datasets.add(data['dataset'])
        data_matrix[(data['model'], data['dataset'])] = {
            'accuracy': data['accuracy_mean'],
            'std': data.get('accuracy_std', 0)
        }
    
    models = sorted(models)
    datasets = sorted(datasets)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(datasets))
    width = 0.8 / len(models)
    
    for i, model in enumerate(models):
        accuracies = []
        stds = []
        
        for dataset in datasets:
            if (model, dataset) in data_matrix:
                accuracies.append(data_matrix[(model, dataset)]['accuracy'] * 100)
                stds.append(data_matrix[(model, dataset)]['std'] * 100)
            else:
                accuracies.append(0)
                stds.append(0)
        
        style = MODEL_STYLES.get(model, {'color': '#95A5A6'})
        bars = ax.bar(
            x + i * width - width * len(models) / 2,
            accuracies,
            width,
            label=style.get('label', model),
            color=style['color'],
            yerr=stds,
            capsize=3
        )
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_title('Model Comparison Across Datasets', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in datasets])
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    print(f"Saved plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate Pareto and Analysis Plots')
    parser.add_argument('--results-file', type=str, required=True,
                       help='Path to aggregated results JSON')
    parser.add_argument('--output-dir', type=str, default='results/plots',
                       help='Output directory for plots')
    parser.add_argument('--teacher-accuracy', type=float, default=None,
                       help='Teacher accuracy for reference')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    with open(args.results_file) as f:
        results = json.load(f)
    
    print("Generating plots...")
    
    # Generate all plots
    plot_accuracy_vs_params(
        results,
        os.path.join(args.output_dir, 'pareto_accuracy_params.png'),
        teacher_accuracy=args.teacher_accuracy
    )
    
    plot_compression_vs_retention(
        results,
        os.path.join(args.output_dir, 'compression_retention.png')
    )
    
    plot_latency_accuracy_tradeoff(
        results,
        os.path.join(args.output_dir, 'latency_accuracy.png')
    )
    
    plot_multi_dataset_comparison(
        results,
        os.path.join(args.output_dir, 'dataset_comparison.png')
    )
    
    print(f"\nAll plots saved to {args.output_dir}/")


if __name__ == '__main__':
    main()

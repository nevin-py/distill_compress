#!/usr/bin/env python3
"""
Gate Visualization for GatedKAN Interpretability.

Visualizes:
1. Gate activation patterns across different inputs
2. Which basis functions are selected for positive vs negative sentiment
3. Gate statistics and distributions
4. Attention-like heatmaps showing gate behavior

This provides interpretability evidence for the paper.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader, DATASET_CONFIGS
from src.models.advanced_kan import GatedKAN, GatedKANLayer


# Set style for publication-quality figures
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})


class GateAnalyzer:
    """Analyze gate activations in GatedKAN."""
    
    def __init__(self, model: GatedKAN, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()
        
        # Storage for gate activations
        self.gate_activations = []
        self.predictions = []
        self.labels = []
        self.confidences = []
        
        # Register hooks to capture gate values
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks on gate layers."""
        self.hooks = []
        
        for i, layer in enumerate(self.model.kan_layers):
            if isinstance(layer, GatedKANLayer):
                hook = layer.gate.register_forward_hook(
                    lambda module, input, output, layer_idx=i: 
                        self._capture_gate(output, layer_idx)
                )
                self.hooks.append(hook)
    
    def _capture_gate(self, output: torch.Tensor, layer_idx: int):
        """Capture gate activations during forward pass."""
        # output is the gate values after sigmoid: (batch, num_basis)
        self._current_gates.append(output.detach().cpu())
    
    def analyze_dataset(
        self, 
        dataloader: DataLoader, 
        max_samples: int = 1000
    ) -> Dict:
        """Analyze gate activations on a dataset."""
        self.gate_activations = []
        self.predictions = []
        self.labels = []
        self.confidences = []
        
        samples_seen = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Analyzing gates"):
                if samples_seen >= max_samples:
                    break
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_labels = batch['labels'].numpy()
                
                # Capture gates for this batch
                self._current_gates = []
                
                # Forward pass
                logits = self.model(input_ids, attention_mask)
                probs = F.softmax(logits, dim=-1)
                preds = logits.argmax(dim=-1).cpu().numpy()
                conf = probs.max(dim=-1).values.cpu().numpy()
                
                # Store results
                for i in range(len(batch_labels)):
                    if samples_seen >= max_samples:
                        break
                    
                    # Get gate values for this sample (from each layer)
                    sample_gates = [g[i].numpy() for g in self._current_gates]
                    
                    self.gate_activations.append(sample_gates)
                    self.predictions.append(preds[i])
                    self.labels.append(batch_labels[i])
                    self.confidences.append(conf[i])
                    samples_seen += 1
        
        return {
            'gate_activations': self.gate_activations,
            'predictions': np.array(self.predictions),
            'labels': np.array(self.labels),
            'confidences': np.array(self.confidences)
        }
    
    def remove_hooks(self):
        """Remove registered hooks."""
        for hook in self.hooks:
            hook.remove()


def plot_gate_distribution_by_class(
    analysis: Dict, 
    output_path: str,
    class_names: List[str] = ['Negative', 'Positive']
):
    """Plot gate activation distributions for different classes."""
    gate_acts = analysis['gate_activations']
    labels = analysis['labels']
    
    num_layers = len(gate_acts[0])
    num_basis = gate_acts[0][0].shape[0]
    
    fig, axes = plt.subplots(num_layers, 1, figsize=(12, 4*num_layers))
    if num_layers == 1:
        axes = [axes]
    
    colors = ['#e74c3c', '#2ecc71', '#3498db']  # Red, Green, Blue
    
    for layer_idx, ax in enumerate(axes):
        # Separate by class
        class_gates = {c: [] for c in range(len(class_names))}
        
        for i, gates in enumerate(gate_acts):
            label = labels[i]
            if label < len(class_names):
                class_gates[label].append(gates[layer_idx])
        
        # Plot distributions
        x = np.arange(num_basis)
        width = 0.35
        
        for c, class_name in enumerate(class_names):
            if class_gates[c]:
                gates_array = np.array(class_gates[c])
                means = gates_array.mean(axis=0)
                stds = gates_array.std(axis=0)
                
                offset = (c - len(class_names)/2 + 0.5) * width
                bars = ax.bar(x + offset, means, width, 
                             label=class_name, color=colors[c], alpha=0.7)
                ax.errorbar(x + offset, means, yerr=stds, fmt='none', 
                           color='black', capsize=3, alpha=0.5)
        
        ax.set_xlabel('Basis Function Index')
        ax.set_ylabel('Mean Gate Activation')
        ax.set_title(f'Layer {layer_idx + 1}: Gate Activations by Class')
        ax.set_xticks(x)
        ax.set_xticklabels([f'B{i}' for i in range(num_basis)])
        ax.legend()
        ax.set_ylim(0, 1)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()
    print(f"Saved gate distribution plot to {output_path}")


def plot_gate_heatmap(
    analysis: Dict,
    output_path: str,
    num_samples: int = 50
):
    """Plot heatmap of gate activations for individual samples."""
    gate_acts = analysis['gate_activations'][:num_samples]
    labels = analysis['labels'][:num_samples]
    preds = analysis['predictions'][:num_samples]
    
    num_layers = len(gate_acts[0])
    num_basis = gate_acts[0][0].shape[0]
    
    # Sort by label for better visualization
    sorted_indices = np.argsort(labels)
    
    fig, axes = plt.subplots(1, num_layers, figsize=(6*num_layers, 10))
    if num_layers == 1:
        axes = [axes]
    
    for layer_idx, ax in enumerate(axes):
        # Create matrix: samples x basis functions
        gate_matrix = np.array([gate_acts[i][layer_idx] for i in sorted_indices])
        sorted_labels = labels[sorted_indices]
        
        # Plot heatmap
        im = ax.imshow(gate_matrix, aspect='auto', cmap='RdYlGn', 
                       vmin=0, vmax=1, interpolation='nearest')
        
        ax.set_xlabel('Basis Function')
        ax.set_ylabel('Sample (sorted by class)')
        ax.set_title(f'Layer {layer_idx + 1}: Gate Activations')
        ax.set_xticks(range(num_basis))
        ax.set_xticklabels([f'B{i}' for i in range(num_basis)])
        
        # Add class boundary line
        class_boundary = np.where(sorted_labels[:-1] != sorted_labels[1:])[0]
        for boundary in class_boundary:
            ax.axhline(y=boundary + 0.5, color='white', linewidth=2)
        
        plt.colorbar(im, ax=ax, label='Gate Value')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()
    print(f"Saved gate heatmap to {output_path}")


def plot_gate_specialization(
    analysis: Dict,
    output_path: str,
    class_names: List[str] = ['Negative', 'Positive']
):
    """
    Plot which basis functions specialize for which class.
    Shows the "preference" of each basis function.
    """
    gate_acts = analysis['gate_activations']
    labels = analysis['labels']
    
    num_layers = len(gate_acts[0])
    num_basis = gate_acts[0][0].shape[0]
    
    fig, axes = plt.subplots(1, num_layers, figsize=(8*num_layers, 6))
    if num_layers == 1:
        axes = [axes]
    
    for layer_idx, ax in enumerate(axes):
        # Calculate mean activation per class per basis
        class_means = {}
        for c in range(len(class_names)):
            class_gates = [gate_acts[i][layer_idx] for i in range(len(labels)) if labels[i] == c]
            if class_gates:
                class_means[c] = np.mean(class_gates, axis=0)
        
        if len(class_means) < 2:
            continue
        
        # Calculate specialization: difference between class activations
        # Positive = prefers class 1, Negative = prefers class 0
        specialization = class_means.get(1, np.zeros(num_basis)) - class_means.get(0, np.zeros(num_basis))
        
        colors = ['#e74c3c' if s < 0 else '#2ecc71' for s in specialization]
        
        bars = ax.bar(range(num_basis), specialization, color=colors, alpha=0.8)
        
        ax.set_xlabel('Basis Function')
        ax.set_ylabel(f'Specialization\n(← {class_names[0]} | {class_names[1]} →)')
        ax.set_title(f'Layer {layer_idx + 1}: Basis Function Specialization')
        ax.set_xticks(range(num_basis))
        ax.set_xticklabels([f'B{i}' for i in range(num_basis)])
        ax.axhline(y=0, color='black', linewidth=1)
        ax.set_ylim(-0.5, 0.5)
        
        # Add legend
        neg_patch = mpatches.Patch(color='#e74c3c', label=f'Prefers {class_names[0]}')
        pos_patch = mpatches.Patch(color='#2ecc71', label=f'Prefers {class_names[1]}')
        ax.legend(handles=[neg_patch, pos_patch], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()
    print(f"Saved specialization plot to {output_path}")


def plot_confidence_vs_gate_entropy(
    analysis: Dict,
    output_path: str
):
    """
    Plot relationship between prediction confidence and gate entropy.
    Hypothesis: More certain predictions have more focused (lower entropy) gates.
    """
    gate_acts = analysis['gate_activations']
    confidences = analysis['confidences']
    predictions = analysis['predictions']
    labels = analysis['labels']
    
    num_layers = len(gate_acts[0])
    
    fig, axes = plt.subplots(1, num_layers, figsize=(6*num_layers, 5))
    if num_layers == 1:
        axes = [axes]
    
    for layer_idx, ax in enumerate(axes):
        # Calculate entropy of gate distribution for each sample
        entropies = []
        for gates in gate_acts:
            g = gates[layer_idx]
            # Normalize to make it a distribution
            g_norm = g / (g.sum() + 1e-8)
            # Calculate entropy
            entropy = -np.sum(g_norm * np.log(g_norm + 1e-8))
            entropies.append(entropy)
        
        entropies = np.array(entropies)
        correct = predictions == labels
        
        # Plot
        ax.scatter(entropies[correct], confidences[correct], 
                  alpha=0.5, c='green', label='Correct', s=20)
        ax.scatter(entropies[~correct], confidences[~correct], 
                  alpha=0.5, c='red', label='Incorrect', s=20)
        
        ax.set_xlabel('Gate Entropy')
        ax.set_ylabel('Prediction Confidence')
        ax.set_title(f'Layer {layer_idx + 1}: Confidence vs Gate Entropy')
        ax.legend()
        
        # Add correlation
        corr = np.corrcoef(entropies, confidences)[0, 1]
        ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
               transform=ax.transAxes, verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()
    print(f"Saved confidence vs entropy plot to {output_path}")


def plot_gate_statistics(
    analysis: Dict,
    output_path: str
):
    """Plot summary statistics of gate activations."""
    gate_acts = analysis['gate_activations']
    
    num_layers = len(gate_acts[0])
    num_basis = gate_acts[0][0].shape[0]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Overall activation distribution
    ax = axes[0, 0]
    all_gates = []
    for gates in gate_acts:
        for layer_gates in gates:
            all_gates.extend(layer_gates.tolist())
    ax.hist(all_gates, bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Gate Activation Value')
    ax.set_ylabel('Frequency')
    ax.set_title('Overall Gate Activation Distribution')
    ax.axvline(x=0.5, color='red', linestyle='--', label='Threshold')
    ax.legend()
    
    # 2. Mean activation per basis function
    ax = axes[0, 1]
    for layer_idx in range(num_layers):
        layer_gates = np.array([g[layer_idx] for g in gate_acts])
        means = layer_gates.mean(axis=0)
        ax.plot(range(num_basis), means, 'o-', label=f'Layer {layer_idx + 1}', markersize=8)
    ax.set_xlabel('Basis Function Index')
    ax.set_ylabel('Mean Activation')
    ax.set_title('Mean Gate Activation per Basis Function')
    ax.legend()
    ax.set_xticks(range(num_basis))
    
    # 3. Activation variance per basis function
    ax = axes[1, 0]
    for layer_idx in range(num_layers):
        layer_gates = np.array([g[layer_idx] for g in gate_acts])
        stds = layer_gates.std(axis=0)
        ax.plot(range(num_basis), stds, 's-', label=f'Layer {layer_idx + 1}', markersize=8)
    ax.set_xlabel('Basis Function Index')
    ax.set_ylabel('Std Deviation')
    ax.set_title('Gate Activation Variance per Basis Function')
    ax.legend()
    ax.set_xticks(range(num_basis))
    
    # 4. Sparsity (fraction of gates < 0.2 or > 0.8)
    ax = axes[1, 1]
    sparsity_low = []
    sparsity_high = []
    for layer_idx in range(num_layers):
        layer_gates = np.array([g[layer_idx] for g in gate_acts])
        low = (layer_gates < 0.2).mean()
        high = (layer_gates > 0.8).mean()
        sparsity_low.append(low)
        sparsity_high.append(high)
    
    x = np.arange(num_layers)
    width = 0.35
    ax.bar(x - width/2, sparsity_low, width, label='Gates < 0.2 (off)', color='#e74c3c')
    ax.bar(x + width/2, sparsity_high, width, label='Gates > 0.8 (on)', color='#2ecc71')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Fraction of Gates')
    ax.set_title('Gate Sparsity Analysis')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Layer {i+1}' for i in range(num_layers)])
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()
    print(f"Saved gate statistics to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize GatedKAN gate activations')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to GatedKAN checkpoint')
    parser.add_argument('--dataset', type=str, default='sst2',
                       help='Dataset to analyze')
    parser.add_argument('--output-dir', type=str, default='results/paper/gate_analysis',
                       help='Output directory for plots')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum samples to analyze')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for analysis')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    print(f"\nLoading {args.dataset} dataset...")
    dataset_enum = DatasetName(args.dataset)
    config = DATASET_CONFIGS[dataset_enum]
    
    loader = MultiDatasetLoader(
        datasets=[dataset_enum],
        batch_size=args.batch_size,
        test_subset=args.max_samples
    )
    data = loader.load_dataset(dataset_enum)
    test_loader = data['test']
    
    # Create model
    print("\nCreating GatedKAN model...")
    num_classes = config.num_classes
    model = GatedKAN(hidden_dim=64, num_basis=8, num_layers=2, num_classes=num_classes)
    model = model.to(device)
    
    # Load checkpoint if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print("Using untrained model (for visualization purposes)")
    
    model.eval()
    
    # Analyze gates
    print("\nAnalyzing gate activations...")
    analyzer = GateAnalyzer(model, device)
    analysis = analyzer.analyze_dataset(test_loader, max_samples=args.max_samples)
    analyzer.remove_hooks()
    
    # Get class names
    if num_classes == 2:
        class_names = ['Negative', 'Positive']
    elif num_classes == 3:
        class_names = ['Entailment', 'Neutral', 'Contradiction']
    else:
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    plot_gate_distribution_by_class(
        analysis, 
        os.path.join(args.output_dir, 'gate_distribution_by_class.png'),
        class_names
    )
    
    plot_gate_heatmap(
        analysis,
        os.path.join(args.output_dir, 'gate_heatmap.png'),
        num_samples=min(100, args.max_samples)
    )
    
    plot_gate_specialization(
        analysis,
        os.path.join(args.output_dir, 'gate_specialization.png'),
        class_names[:2] if num_classes >= 2 else class_names
    )
    
    plot_confidence_vs_gate_entropy(
        analysis,
        os.path.join(args.output_dir, 'confidence_vs_entropy.png')
    )
    
    plot_gate_statistics(
        analysis,
        os.path.join(args.output_dir, 'gate_statistics.png')
    )
    
    # Save analysis data
    analysis_data = {
        'dataset': args.dataset,
        'num_samples': len(analysis['labels']),
        'accuracy': float((analysis['predictions'] == analysis['labels']).mean()),
        'mean_confidence': float(analysis['confidences'].mean()),
        'num_layers': len(analysis['gate_activations'][0]),
        'num_basis': analysis['gate_activations'][0][0].shape[0]
    }
    
    with open(os.path.join(args.output_dir, 'analysis_summary.json'), 'w') as f:
        json.dump(analysis_data, f, indent=2)
    
    print(f"\n{'='*60}")
    print("GATE ANALYSIS SUMMARY")
    print('='*60)
    print(f"Dataset: {args.dataset}")
    print(f"Samples analyzed: {analysis_data['num_samples']}")
    print(f"Model accuracy: {analysis_data['accuracy']*100:.2f}%")
    print(f"Mean confidence: {analysis_data['mean_confidence']:.3f}")
    print(f"\nAll visualizations saved to {args.output_dir}/")


if __name__ == '__main__':
    main()

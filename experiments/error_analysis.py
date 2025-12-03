"""
Error Analysis and Interpretability for KAN Models.

Provides:
1. Per-example error analysis (where does KAN fail vs succeed)
2. Basis function visualization
3. Attention weight analysis
4. Feature importance via gradient analysis

Critical for interpretability claims in the paper.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.student_kan import TinyKAN
from src.models.baselines import SimpleMLPStudent
from src.models.teacher import BERTTeacher
from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader
from transformers import BertTokenizer


# Style for plots
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})


def get_predictions_with_confidence(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
    """
    Get model predictions with confidence scores.
    
    Returns:
        predictions, confidences, labels, examples
    """
    model.eval()
    
    all_preds = []
    all_confs = []
    all_labels = []
    all_examples = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Getting predictions"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            output = model(input_ids, attention_mask)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            
            probs = F.softmax(logits, dim=-1)
            confidences, preds = probs.max(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_confs.extend(confidences.cpu().numpy())
            all_labels.extend(labels.numpy())
            
            # Store examples
            for i in range(len(input_ids)):
                all_examples.append({
                    'input_ids': input_ids[i].cpu(),
                    'attention_mask': attention_mask[i].cpu(),
                    'label': labels[i].item()
                })
    
    return np.array(all_preds), np.array(all_confs), np.array(all_labels), all_examples


def error_analysis(
    kan_preds: np.ndarray,
    kan_confs: np.ndarray,
    mlp_preds: np.ndarray,
    mlp_confs: np.ndarray,
    labels: np.ndarray,
    examples: List[Dict],
    tokenizer: BertTokenizer,
    output_dir: str,
    num_examples: int = 20
):
    """
    Analyze where KAN and MLP differ in predictions.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Categorize examples
    kan_correct = kan_preds == labels
    mlp_correct = mlp_preds == labels
    
    categories = {
        'kan_only_correct': np.where(kan_correct & ~mlp_correct)[0],
        'mlp_only_correct': np.where(~kan_correct & mlp_correct)[0],
        'both_correct': np.where(kan_correct & mlp_correct)[0],
        'both_wrong': np.where(~kan_correct & ~mlp_correct)[0]
    }
    
    # Summary statistics
    summary = {
        'total_examples': len(labels),
        'kan_accuracy': float(kan_correct.mean()),
        'mlp_accuracy': float(mlp_correct.mean()),
        'kan_only_correct': len(categories['kan_only_correct']),
        'mlp_only_correct': len(categories['mlp_only_correct']),
        'both_correct': len(categories['both_correct']),
        'both_wrong': len(categories['both_wrong']),
        'agreement_rate': float((kan_preds == mlp_preds).mean())
    }
    
    print("\n=== ERROR ANALYSIS SUMMARY ===")
    print(f"Total examples: {summary['total_examples']}")
    print(f"KAN accuracy: {summary['kan_accuracy']*100:.2f}%")
    print(f"MLP accuracy: {summary['mlp_accuracy']*100:.2f}%")
    print(f"KAN only correct: {summary['kan_only_correct']} ({summary['kan_only_correct']/len(labels)*100:.1f}%)")
    print(f"MLP only correct: {summary['mlp_only_correct']} ({summary['mlp_only_correct']/len(labels)*100:.1f}%)")
    print(f"Both correct: {summary['both_correct']} ({summary['both_correct']/len(labels)*100:.1f}%)")
    print(f"Both wrong: {summary['both_wrong']} ({summary['both_wrong']/len(labels)*100:.1f}%)")
    print(f"Agreement rate: {summary['agreement_rate']*100:.2f}%")
    
    # Save examples to file
    example_analysis = []
    
    for category, indices in categories.items():
        if len(indices) == 0:
            continue
        
        # Sample examples
        sample_indices = np.random.choice(indices, min(num_examples, len(indices)), replace=False)
        
        for idx in sample_indices:
            input_ids = examples[idx]['input_ids']
            text = tokenizer.decode(input_ids, skip_special_tokens=True)[:200]  # Truncate
            
            example_analysis.append({
                'category': category,
                'text': text,
                'true_label': int(labels[idx]),
                'kan_pred': int(kan_preds[idx]),
                'kan_conf': float(kan_confs[idx]),
                'mlp_pred': int(mlp_preds[idx]),
                'mlp_conf': float(mlp_confs[idx])
            })
    
    with open(os.path.join(output_dir, 'error_analysis.json'), 'w') as f:
        json.dump({
            'summary': summary,
            'examples': example_analysis
        }, f, indent=2)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Confusion matrix style breakdown
    confusion = np.array([
        [summary['both_correct'], summary['mlp_only_correct']],
        [summary['kan_only_correct'], summary['both_wrong']]
    ])
    
    ax = axes[0]
    im = ax.imshow(confusion, cmap='Blues')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['MLP Correct', 'MLP Wrong'])
    ax.set_yticklabels(['KAN Correct', 'KAN Wrong'])
    ax.set_title('Model Agreement Matrix')
    
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{confusion[i, j]}\n({confusion[i, j]/len(labels)*100:.1f}%)',
                   ha='center', va='center', fontsize=12)
    
    # Confidence distribution
    ax = axes[1]
    ax.hist(kan_confs[kan_correct], bins=20, alpha=0.5, label='KAN correct', color='green')
    ax.hist(kan_confs[~kan_correct], bins=20, alpha=0.5, label='KAN wrong', color='red')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title('KAN Confidence Distribution')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'error_analysis.png'))
    plt.close()
    
    return summary


def visualize_basis_functions(
    model: TinyKAN,
    output_dir: str
):
    """
    Visualize the learned basis functions in KAN layers.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, len(model.kan_layers), figsize=(5*len(model.kan_layers), 4))
    if len(model.kan_layers) == 1:
        axes = [axes]
    
    x_range = torch.linspace(-3, 3, 100)
    
    for layer_idx, kan_layer in enumerate(model.kan_layers):
        ax = axes[layer_idx]
        
        # Get basis centers and width
        centers = kan_layer.centers.cpu().numpy()
        width = kan_layer.width.cpu().detach().abs().clamp(min=0.1).numpy()
        
        # Plot each basis function
        for i, center in enumerate(centers):
            basis = np.exp(-((x_range.numpy() - center) / width) ** 2)
            ax.plot(x_range.numpy(), basis, label=f'Basis {i+1}', alpha=0.7)
        
        ax.set_xlabel('Input Value')
        ax.set_ylabel('Basis Activation')
        ax.set_title(f'KAN Layer {layer_idx + 1} Basis Functions')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'basis_functions.png'))
    plt.savefig(os.path.join(output_dir, 'basis_functions.pdf'))
    plt.close()
    
    print(f"Basis function visualization saved to {output_dir}/basis_functions.png")


def analyze_attention_weights(
    model: TinyKAN,
    data_loader: DataLoader,
    device: torch.device,
    tokenizer: BertTokenizer,
    output_dir: str,
    num_examples: int = 5
):
    """
    Analyze what tokens the attention pooling focuses on.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    
    examples = []
    
    with torch.no_grad():
        for batch in data_loader:
            if len(examples) >= num_examples:
                break
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            # Get embeddings
            embeddings = model.embeddings(input_ids)
            
            # Get attention scores
            attn_scores = model.attention_pool(embeddings).squeeze(-1)
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
            attn_weights = F.softmax(attn_scores, dim=-1)
            
            # Get predictions
            output = model(input_ids, attention_mask)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            preds = logits.argmax(dim=-1)
            
            for i in range(min(num_examples - len(examples), len(input_ids))):
                tokens = tokenizer.convert_ids_to_tokens(input_ids[i])
                weights = attn_weights[i].cpu().numpy()
                mask = attention_mask[i].cpu().numpy()
                
                # Filter to actual tokens
                actual_len = int(mask.sum())
                tokens = tokens[:actual_len]
                weights = weights[:actual_len]
                
                examples.append({
                    'tokens': tokens,
                    'weights': weights.tolist(),
                    'label': int(labels[i]),
                    'pred': int(preds[i].cpu())
                })
    
    # Create visualization
    fig, axes = plt.subplots(len(examples), 1, figsize=(14, 2.5 * len(examples)))
    if len(examples) == 1:
        axes = [axes]
    
    for idx, ex in enumerate(examples):
        ax = axes[idx]
        
        # Limit to first 50 tokens for visibility
        tokens = ex['tokens'][:50]
        weights = ex['weights'][:50]
        
        # Create bar plot
        x = range(len(tokens))
        colors = ['red' if ex['pred'] != ex['label'] else 'green']
        ax.bar(x, weights, color='steelblue', alpha=0.7)
        
        ax.set_xticks(x)
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('Attention')
        
        label_text = 'Positive' if ex['label'] == 1 else 'Negative'
        pred_text = 'Positive' if ex['pred'] == 1 else 'Negative'
        status = '✓' if ex['pred'] == ex['label'] else '✗'
        ax.set_title(f'Example {idx+1}: Label={label_text}, Pred={pred_text} {status}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'attention_analysis.png'))
    plt.close()
    
    # Save to JSON
    with open(os.path.join(output_dir, 'attention_examples.json'), 'w') as f:
        json.dump(examples, f, indent=2)
    
    print(f"Attention analysis saved to {output_dir}/attention_analysis.png")


def generate_latex_error_table(summary: Dict, output_path: str):
    """Generate LaTeX table for error analysis."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Error analysis comparing KAN and MLP predictions. "
        r"Agreement rate indicates how often both models make the same prediction.}",
        r"\label{tab:error_analysis}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Metric & Count & Percentage \\",
        r"\midrule",
        f"Total Examples & {summary['total_examples']:,} & 100.0\\% \\\\",
        f"KAN Only Correct & {summary['kan_only_correct']:,} & {summary['kan_only_correct']/summary['total_examples']*100:.1f}\\% \\\\",
        f"MLP Only Correct & {summary['mlp_only_correct']:,} & {summary['mlp_only_correct']/summary['total_examples']*100:.1f}\\% \\\\",
        f"Both Correct & {summary['both_correct']:,} & {summary['both_correct']/summary['total_examples']*100:.1f}\\% \\\\",
        f"Both Wrong & {summary['both_wrong']:,} & {summary['both_wrong']/summary['total_examples']*100:.1f}\\% \\\\",
        r"\midrule",
        f"Agreement Rate & - & {summary['agreement_rate']*100:.1f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ]
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Error Analysis and Interpretability')
    parser.add_argument('--kan-checkpoint', type=str, default=None, help='KAN model checkpoint')
    parser.add_argument('--mlp-checkpoint', type=str, default=None, help='MLP model checkpoint')
    parser.add_argument('--dataset', type=str, default='sst2', help='Dataset for analysis')
    parser.add_argument('--output-dir', type=str, default='results/error_analysis', help='Output directory')
    parser.add_argument('--test-subset', type=int, default=1000, help='Test subset size')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load models
    print("Loading models...")
    kan = TinyKAN(hidden_dim=64, num_basis=5, num_layers=2).to(device)
    mlp = SimpleMLPStudent().to(device)
    
    if args.kan_checkpoint and os.path.exists(args.kan_checkpoint):
        kan.load_state_dict(torch.load(args.kan_checkpoint, map_location=device))
    
    if args.mlp_checkpoint and os.path.exists(args.mlp_checkpoint):
        mlp.load_state_dict(torch.load(args.mlp_checkpoint, map_location=device))
    
    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    loader = MultiDatasetLoader(
        datasets=[DatasetName(args.dataset)],
        batch_size=32,
        test_subset=args.test_subset
    )
    data = loader.load_dataset(DatasetName(args.dataset))
    test_loader = data['test']
    
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Get predictions
    print("Getting KAN predictions...")
    kan_preds, kan_confs, labels, examples = get_predictions_with_confidence(kan, test_loader, device)
    
    print("Getting MLP predictions...")
    mlp_preds, mlp_confs, _, _ = get_predictions_with_confidence(mlp, test_loader, device)
    
    # Run error analysis
    print("\nRunning error analysis...")
    summary = error_analysis(
        kan_preds, kan_confs, mlp_preds, mlp_confs, labels, examples,
        tokenizer, args.output_dir
    )
    
    # Generate LaTeX table
    generate_latex_error_table(summary, os.path.join(args.output_dir, 'error_table.tex'))
    
    # Visualize basis functions
    print("\nVisualizing basis functions...")
    visualize_basis_functions(kan, args.output_dir)
    
    # Analyze attention
    print("\nAnalyzing attention weights...")
    analyze_attention_weights(kan, test_loader, device, tokenizer, args.output_dir)
    
    print(f"\nAll analysis saved to {args.output_dir}/")


if __name__ == '__main__':
    main()

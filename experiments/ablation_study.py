"""
Ablation Study for KAN Hyperparameters.

Systematically varies KAN architecture to understand:
1. Impact of hidden_dim on accuracy vs params tradeoff
2. Impact of num_basis on spline expressivity
3. Impact of num_layers on model depth

Generates publication-ready ablation tables.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import itertools

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.run_evaluation import (
    ExperimentConfig, DistillationTrainer, set_seed, get_teacher_accuracy
)
from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader
from src.models.student_kan import TinyKAN
from src.models.teacher import BERTTeacher


@dataclass
class AblationConfig:
    """Configuration for ablation experiment."""
    hidden_dims: List[int] = None
    num_basis_values: List[int] = None
    num_layers_values: List[int] = None
    
    def __post_init__(self):
        self.hidden_dims = self.hidden_dims or [32, 48, 64, 96, 128]
        self.num_basis_values = self.num_basis_values or [3, 4, 5, 6, 8]
        self.num_layers_values = self.num_layers_values or [1, 2, 3, 4]


def create_kan_variant(hidden_dim: int, num_basis: int, num_layers: int, num_classes: int = 2):
    """Create a KAN variant with specific hyperparameters."""
    return TinyKAN(
        hidden_dim=hidden_dim,
        num_basis=num_basis,
        num_layers=num_layers,
        num_classes=num_classes
    )


def run_ablation_experiment(
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    teacher_accuracy: float,
    device: torch.device,
    hidden_dim: int,
    num_basis: int,
    num_layers: int,
    epochs: int = 5,
    seed: int = 42
) -> Dict:
    """Run a single ablation experiment."""
    set_seed(seed)
    
    # Create model
    student = create_kan_variant(hidden_dim, num_basis, num_layers).to(device)
    trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    
    # Create config
    config = ExperimentConfig(
        model_name=f"kan_h{hidden_dim}_b{num_basis}_l{num_layers}",
        dataset_name="ablation",
        seed=seed,
        epochs=epochs,
        batch_size=16,
        learning_rate=2e-5
    )
    
    # Train
    num_training_steps = len(train_loader) * epochs
    trainer = DistillationTrainer(teacher, student, config, device, num_training_steps)
    
    best_accuracy = 0
    for epoch in range(epochs):
        trainer.train_epoch(train_loader)
        accuracy, loss = trainer.evaluate(test_loader)
        best_accuracy = max(best_accuracy, accuracy)
    
    return {
        'hidden_dim': hidden_dim,
        'num_basis': num_basis,
        'num_layers': num_layers,
        'trainable_params': trainable_params,
        'accuracy': best_accuracy,
        'retention': best_accuracy / teacher_accuracy,
        'compression': 109_483_778 / trainable_params
    }


def run_hidden_dim_ablation(
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    teacher_accuracy: float,
    device: torch.device,
    hidden_dims: List[int],
    fixed_basis: int = 5,
    fixed_layers: int = 2,
    epochs: int = 5,
    seeds: int = 3
) -> List[Dict]:
    """Ablation over hidden dimension."""
    results = []
    
    for hidden_dim in tqdm(hidden_dims, desc="Hidden dim ablation"):
        seed_results = []
        for seed in range(seeds):
            result = run_ablation_experiment(
                teacher, train_loader, test_loader, teacher_accuracy, device,
                hidden_dim=hidden_dim,
                num_basis=fixed_basis,
                num_layers=fixed_layers,
                epochs=epochs,
                seed=seed
            )
            seed_results.append(result)
        
        # Aggregate
        accuracies = [r['accuracy'] for r in seed_results]
        results.append({
            'hidden_dim': hidden_dim,
            'num_basis': fixed_basis,
            'num_layers': fixed_layers,
            'trainable_params': seed_results[0]['trainable_params'],
            'accuracy_mean': np.mean(accuracies),
            'accuracy_std': np.std(accuracies),
            'retention_mean': np.mean(accuracies) / teacher_accuracy,
            'compression': seed_results[0]['compression']
        })
    
    return results


def run_basis_ablation(
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    teacher_accuracy: float,
    device: torch.device,
    num_basis_values: List[int],
    fixed_hidden: int = 64,
    fixed_layers: int = 2,
    epochs: int = 5,
    seeds: int = 3
) -> List[Dict]:
    """Ablation over number of basis functions."""
    results = []
    
    for num_basis in tqdm(num_basis_values, desc="Basis ablation"):
        seed_results = []
        for seed in range(seeds):
            result = run_ablation_experiment(
                teacher, train_loader, test_loader, teacher_accuracy, device,
                hidden_dim=fixed_hidden,
                num_basis=num_basis,
                num_layers=fixed_layers,
                epochs=epochs,
                seed=seed
            )
            seed_results.append(result)
        
        accuracies = [r['accuracy'] for r in seed_results]
        results.append({
            'hidden_dim': fixed_hidden,
            'num_basis': num_basis,
            'num_layers': fixed_layers,
            'trainable_params': seed_results[0]['trainable_params'],
            'accuracy_mean': np.mean(accuracies),
            'accuracy_std': np.std(accuracies),
            'retention_mean': np.mean(accuracies) / teacher_accuracy,
            'compression': seed_results[0]['compression']
        })
    
    return results


def run_layers_ablation(
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    teacher_accuracy: float,
    device: torch.device,
    num_layers_values: List[int],
    fixed_hidden: int = 64,
    fixed_basis: int = 5,
    epochs: int = 5,
    seeds: int = 3
) -> List[Dict]:
    """Ablation over number of KAN layers."""
    results = []
    
    for num_layers in tqdm(num_layers_values, desc="Layers ablation"):
        seed_results = []
        for seed in range(seeds):
            result = run_ablation_experiment(
                teacher, train_loader, test_loader, teacher_accuracy, device,
                hidden_dim=fixed_hidden,
                num_basis=fixed_basis,
                num_layers=num_layers,
                epochs=epochs,
                seed=seed
            )
            seed_results.append(result)
        
        accuracies = [r['accuracy'] for r in seed_results]
        results.append({
            'hidden_dim': fixed_hidden,
            'num_basis': fixed_basis,
            'num_layers': num_layers,
            'trainable_params': seed_results[0]['trainable_params'],
            'accuracy_mean': np.mean(accuracies),
            'accuracy_std': np.std(accuracies),
            'retention_mean': np.mean(accuracies) / teacher_accuracy,
            'compression': seed_results[0]['compression']
        })
    
    return results


def generate_ablation_latex(results: Dict[str, List[Dict]], output_path: str):
    """Generate LaTeX tables for ablation study."""
    
    def format_table(data: List[Dict], varying_param: str, caption: str, label: str) -> str:
        lines = [
            r"\begin{table}[h]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\small",
            r"\begin{tabular}{cccc}",
            r"\toprule",
            f"{varying_param} & Params & Accuracy (\\%) & Compression \\\\",
            r"\midrule"
        ]
        
        best_acc = max(d['accuracy_mean'] for d in data)
        
        for d in data:
            acc_str = f"{d['accuracy_mean']*100:.2f} $\\pm$ {d['accuracy_std']*100:.2f}"
            if d['accuracy_mean'] == best_acc:
                acc_str = r"\textbf{" + acc_str + "}"
            
            param_val = d[varying_param.lower().replace(' ', '_').replace('.', '')]
            params = f"{d['trainable_params']/1000:.0f}K"
            comp = f"{d['compression']:.0f}$\\times$"
            
            lines.append(f"{param_val} & {params} & {acc_str} & {comp} \\\\")
        
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}"
        ])
        
        return '\n'.join(lines)
    
    with open(output_path, 'w') as f:
        f.write("% Ablation Study Tables\n\n")
        
        if 'hidden_dim' in results:
            f.write(format_table(
                results['hidden_dim'],
                'Hidden Dim',
                'Impact of hidden dimension on KAN performance. Fixed: num\\_basis=5, num\\_layers=2.',
                'tab:ablation_hidden'
            ))
            f.write("\n\n")
        
        if 'num_basis' in results:
            f.write(format_table(
                results['num_basis'],
                'Num Basis',
                'Impact of number of basis functions on KAN performance. Fixed: hidden\\_dim=64, num\\_layers=2.',
                'tab:ablation_basis'
            ))
            f.write("\n\n")
        
        if 'num_layers' in results:
            f.write(format_table(
                results['num_layers'],
                'Num Layers',
                'Impact of network depth on KAN performance. Fixed: hidden\\_dim=64, num\\_basis=5.',
                'tab:ablation_layers'
            ))


def main():
    parser = argparse.ArgumentParser(description='KAN Ablation Study')
    parser.add_argument('--dataset', type=str, default='sst2', help='Dataset for ablation')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs per experiment')
    parser.add_argument('--seeds', type=int, default=3, help='Number of seeds')
    parser.add_argument('--output-dir', type=str, default='results/ablation', help='Output directory')
    parser.add_argument('--train-subset', type=int, default=5000, help='Training subset')
    parser.add_argument('--test-subset', type=int, default=1000, help='Test subset')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load teacher
    print("Loading teacher model...")
    teacher = BERTTeacher().to(device)
    if os.path.exists('checkpoints/teacher_best.pt'):
        checkpoint = torch.load('checkpoints/teacher_best.pt', map_location=device)
        teacher.load_state_dict(checkpoint['state_dict'])
    teacher.eval()
    
    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    loader = MultiDatasetLoader(
        datasets=[DatasetName(args.dataset)],
        batch_size=16,
        train_subset=args.train_subset,
        test_subset=args.test_subset
    )
    data = loader.load_dataset(DatasetName(args.dataset))
    train_loader = data['train']
    test_loader = data['test']
    
    teacher_accuracy = get_teacher_accuracy(teacher, test_loader, device)
    print(f"Teacher accuracy: {teacher_accuracy*100:.2f}%")
    
    # Run ablations
    results = {}
    
    print("\n1. Hidden Dimension Ablation")
    results['hidden_dim'] = run_hidden_dim_ablation(
        teacher, train_loader, test_loader, teacher_accuracy, device,
        hidden_dims=[32, 48, 64, 96, 128],
        epochs=args.epochs,
        seeds=args.seeds
    )
    
    print("\n2. Number of Basis Functions Ablation")
    results['num_basis'] = run_basis_ablation(
        teacher, train_loader, test_loader, teacher_accuracy, device,
        num_basis_values=[3, 4, 5, 6, 8],
        epochs=args.epochs,
        seeds=args.seeds
    )
    
    print("\n3. Number of Layers Ablation")
    results['num_layers'] = run_layers_ablation(
        teacher, train_loader, test_loader, teacher_accuracy, device,
        num_layers_values=[1, 2, 3, 4],
        epochs=args.epochs,
        seeds=args.seeds
    )
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    with open(os.path.join(args.output_dir, 'ablation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    generate_ablation_latex(results, os.path.join(args.output_dir, 'ablation_tables.tex'))
    
    # Print summary
    print("\n" + "=" * 60)
    print("ABLATION STUDY SUMMARY")
    print("=" * 60)
    
    for ablation_type, data in results.items():
        print(f"\n{ablation_type.upper()} Ablation:")
        for d in data:
            print(f"  {ablation_type}={d[ablation_type]}: "
                  f"Acc={d['accuracy_mean']*100:.2f}±{d['accuracy_std']*100:.2f}%, "
                  f"Params={d['trainable_params']/1000:.0f}K")


if __name__ == '__main__':
    main()

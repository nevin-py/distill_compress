#!/usr/bin/env python3
"""
Compare Advanced KAN Architectures for Publication.

Tests:
1. TinyKAN (original)
2. AdaKAN (input-adaptive basis)
3. GatedKAN (gated basis functions)
4. KAN-MoE (mixture of experts)
5. SpectralKAN (Fourier basis)
6. Simple-MLP (baseline)

Runs quick comparison on SST-2 to identify best architecture.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader, DATASET_CONFIGS
from src.models.teacher import BERTTeacher
from src.models.student_kan import TinyKAN, TinyKANv2
from src.models.baselines import SimpleMLPStudent
from src.models.advanced_kan import AdaKAN, GatedKAN, KANMoE, SpectralKAN, ADVANCED_KAN_MODELS


# Complete model registry
ALL_MODELS = {
    'kan': TinyKAN,
    'kan-v2': TinyKANv2,
    'simple-mlp': SimpleMLPStudent,
    **ADVANCED_KAN_MODELS
}


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(name: str, num_classes: int = 2) -> nn.Module:
    """Create model by name with appropriate hyperparameters."""
    if name == 'kan':
        return TinyKAN(hidden_dim=64, num_basis=5, num_layers=2, num_classes=num_classes)
    elif name == 'kan-v2':
        return TinyKANv2(hidden_dim=48, num_basis=4, num_layers=2, num_classes=num_classes)
    elif name == 'simple-mlp':
        return SimpleMLPStudent(num_classes=num_classes)
    elif name == 'adakan':
        return AdaKAN(hidden_dim=64, num_basis=8, num_layers=2, num_classes=num_classes)
    elif name == 'gated-kan':
        return GatedKAN(hidden_dim=64, num_basis=8, num_layers=2, num_classes=num_classes)
    elif name == 'kan-moe':
        return KANMoE(hidden_dim=64, num_experts=4, num_basis=4, num_layers=2, 
                      num_classes=num_classes, top_k=2)
    elif name == 'spectral-kan':
        return SpectralKAN(hidden_dim=64, num_frequencies=8, num_layers=2, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")


class DistillationTrainer:
    """Simplified trainer for architecture comparison."""
    
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        device: torch.device,
        lr: float = 2e-5,
        temperature: float = 4.0,
        alpha_ce: float = 0.3,
        alpha_kd: float = 0.5,
        alpha_layer: float = 0.2,
    ):
        self.teacher = teacher
        self.student = student
        self.device = device
        self.temperature = temperature
        self.alpha_ce = alpha_ce
        self.alpha_kd = alpha_kd
        self.alpha_layer = alpha_layer
        
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, student.parameters()),
            lr=lr, weight_decay=0.01
        )
        self.scaler = GradScaler('cuda') if device.type == 'cuda' else GradScaler('cpu')
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_hidden: torch.Tensor = None,
        teacher_hidden: torch.Tensor = None,
        aux_loss: torch.Tensor = None
    ) -> torch.Tensor:
        """Combined distillation loss."""
        ce_loss = F.cross_entropy(student_logits, labels)
        
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)
        kd_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (self.temperature ** 2)
        
        layer_loss = torch.tensor(0.0, device=self.device)
        if student_hidden is not None and teacher_hidden is not None:
            layer_loss = F.mse_loss(student_hidden, teacher_hidden)
        
        total = self.alpha_ce * ce_loss + self.alpha_kd * kd_loss + self.alpha_layer * layer_loss
        
        # Add MoE auxiliary loss if present
        if aux_loss is not None:
            total = total + aux_loss
        
        return total
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        self.student.train()
        self.teacher.eval()
        
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc="Training", leave=False):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast(device_type=self.device.type, dtype=torch.float16):
                with torch.no_grad():
                    teacher_out = self.teacher(input_ids, attention_mask, return_hidden_states=True)
                    if isinstance(teacher_out, dict):
                        teacher_logits = teacher_out['logits']
                        teacher_hidden = teacher_out.get('hidden_states', [None])[-1]
                    elif isinstance(teacher_out, tuple):
                        teacher_logits = teacher_out[0]
                        teacher_hidden = teacher_out[1] if len(teacher_out) > 1 else None
                    else:
                        teacher_logits = teacher_out
                        teacher_hidden = None
                
                student_out = self.student(input_ids, attention_mask, return_hidden_states=True)
                if isinstance(student_out, tuple):
                    student_logits = student_out[0]
                    student_hidden = student_out[1] if len(student_out) > 1 else None
                else:
                    student_logits = student_out
                    student_hidden = None
                
                # Get MoE aux loss if applicable
                aux_loss = None
                if hasattr(self.student, 'get_aux_loss'):
                    aux_loss = self.student.get_aux_loss()
                
                loss = self.distillation_loss(
                    student_logits, teacher_logits, labels,
                    student_hidden, teacher_hidden, aux_loss
                )
            
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> float:
        self.student.eval()
        correct = 0
        total = 0
        
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            with autocast(device_type=self.device.type, dtype=torch.float16):
                output = self.student(input_ids, attention_mask)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        return correct / total


def get_teacher_accuracy(teacher, test_loader, device):
    teacher.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Teacher eval", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            with autocast(device_type=device.type, dtype=torch.float16):
                output = teacher(input_ids, attention_mask)
                if isinstance(output, dict):
                    logits = output['logits']
                elif isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return correct / total


def main():
    parser = argparse.ArgumentParser(description='Compare Advanced KAN Architectures')
    parser.add_argument('--models', nargs='+', 
                       default=['kan', 'adakan', 'gated-kan', 'kan-moe', 'spectral-kan', 'simple-mlp'],
                       help='Models to compare')
    parser.add_argument('--datasets', nargs='+', default=['sst2'],
                       help='Datasets to test on')
    parser.add_argument('--seeds', type=int, default=3, help='Number of seeds')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--train-subset', type=int, default=None, help='Training subset')
    parser.add_argument('--test-subset', type=int, default=None, help='Test subset')
    parser.add_argument('--output-dir', type=str, default='results/architecture_comparison',
                       help='Output directory')
    parser.add_argument('--teacher-checkpoint', type=str, default='checkpoints/teacher_best.pt')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load teacher
    print("\nLoading teacher model...")
    teacher = BERTTeacher().to(device)
    if os.path.exists(args.teacher_checkpoint):
        checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
        teacher.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded teacher from {args.teacher_checkpoint}")
    teacher.eval()
    
    # Results storage
    all_results = defaultdict(list)
    
    for dataset_name in args.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name.upper()}")
        print('='*60)
        
        dataset_enum = DatasetName(dataset_name)
        
        loader = MultiDatasetLoader(
            datasets=[dataset_enum],
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            test_subset=args.test_subset
        )
        data = loader.load_dataset(dataset_enum)
        train_loader = data['train']
        test_loader = data['test']
        
        teacher_acc = get_teacher_accuracy(teacher, test_loader, device)
        print(f"Teacher accuracy: {teacher_acc*100:.2f}%")
        
        num_classes = DATASET_CONFIGS[dataset_enum].num_classes
        
        for model_name in args.models:
            print(f"\n--- {model_name.upper()} ---")
            
            accuracies = []
            
            for seed in range(args.seeds):
                print(f"Seed {seed + 1}/{args.seeds}")
                set_seed(seed)
                
                try:
                    student = create_model(model_name, num_classes).to(device)
                    params = student.count_trainable_parameters()
                    compression = 109_483_778 / params
                    
                    if seed == 0:
                        print(f"  Params: {params:,}, Compression: {compression:.0f}x")
                    
                    trainer = DistillationTrainer(teacher, student, device, lr=args.lr)
                    
                    best_acc = 0
                    patience = 3
                    patience_counter = 0
                    
                    for epoch in range(args.epochs):
                        loss = trainer.train_epoch(train_loader)
                        acc = trainer.evaluate(test_loader)
                        
                        if acc > best_acc:
                            best_acc = acc
                            patience_counter = 0
                        else:
                            patience_counter += 1
                        
                        print(f"  Epoch {epoch+1}: Acc={acc*100:.2f}%, Best={best_acc*100:.2f}%")
                        
                        if patience_counter >= patience:
                            print(f"  Early stopping at epoch {epoch+1}")
                            break
                    
                    accuracies.append(best_acc)
                    print(f"  Final: {best_acc*100:.2f}%")
                    
                    del student
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"  Error: {e}")
                    continue
            
            if accuracies:
                mean_acc = np.mean(accuracies)
                std_acc = np.std(accuracies)
                retention = mean_acc / teacher_acc
                
                all_results[f"{model_name}_{dataset_name}"] = {
                    'model': model_name,
                    'dataset': dataset_name,
                    'accuracy_mean': float(mean_acc),
                    'accuracy_std': float(std_acc),
                    'retention': float(retention),
                    'individual': [float(a) for a in accuracies],
                    'params': params,
                    'compression': compression
                }
                
                print(f"\n  RESULT: {mean_acc*100:.2f} ± {std_acc*100:.2f}% "
                      f"(Retention: {retention*100:.1f}%)")
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(args.output_dir, f"comparison_{timestamp}.json"), 'w') as f:
        json.dump(dict(all_results), f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("ARCHITECTURE COMPARISON SUMMARY")
    print("=" * 70)
    
    # Sort by accuracy
    sorted_results = sorted(all_results.items(), key=lambda x: -x[1]['accuracy_mean'])
    
    print(f"\n{'Model':<15} {'Params':<10} {'Compress':<10} {'Accuracy':<20} {'Retention':<12}")
    print("-" * 70)
    
    for key, data in sorted_results:
        acc_str = f"{data['accuracy_mean']*100:.2f} ± {data['accuracy_std']*100:.2f}%"
        params_str = f"{data['params']/1e3:.0f}K"
        comp_str = f"{data['compression']:.0f}x"
        ret_str = f"{data['retention']*100:.1f}%"
        
        print(f"{data['model']:<15} {params_str:<10} {comp_str:<10} {acc_str:<20} {ret_str:<12}")
    
    print("\n" + "=" * 70)
    
    # Identify best model
    if sorted_results:
        best = sorted_results[0][1]
        print(f"\n🏆 BEST MODEL: {best['model'].upper()}")
        print(f"   Accuracy: {best['accuracy_mean']*100:.2f} ± {best['accuracy_std']*100:.2f}%")
        print(f"   Params: {best['params']:,}")
        print(f"   Compression: {best['compression']:.0f}x")
        print(f"   Retention: {best['retention']*100:.1f}%")


if __name__ == '__main__':
    main()

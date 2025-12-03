"""
Comprehensive Evaluation Framework for Knowledge Distillation.

Features:
1. Multi-dataset evaluation (IMDB, SST-2, Yelp, Amazon, Rotten Tomatoes)
2. Multiple baseline comparisons (DistilBERT, TinyBERT, MobileBERT, etc.)
3. Statistical rigor with multiple seeds (mean ± std)
4. Inference benchmarking (latency, throughput, memory)
5. Comprehensive logging and result aggregation

Usage:
    python experiments/run_evaluation.py --seeds 3 --datasets imdb sst2 yelp
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.datasets.multi_dataset import (
    DatasetName, MultiDatasetLoader, DATASET_CONFIGS,
    get_binary_sentiment_datasets
)
from src.models.baselines import (
    DistilBERTBaseline, TinyBERTStudent, MobileBERTStudent,
    BERTPKDStudent, SimpleMLPStudent, BASELINE_MODELS
)
from src.models.student_kan import TinyKAN, TinyKANv2
from src.models.advanced_kan import GatedKAN, AdaKAN, KANMoE, SpectralKAN
from src.models.teacher import BERTTeacher


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    model_name: str
    dataset_name: str
    seed: int
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_length: int = 256
    temperature: float = 4.0
    alpha_ce: float = 0.3
    alpha_kd: float = 0.5
    alpha_layer: float = 0.2
    gradient_accumulation: int = 1
    early_stopping_patience: int = 3  # Stop if no improvement for N epochs
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass 
class ExperimentResult:
    """Results from a single experiment."""
    config: Dict
    accuracy: float
    retention: float  # vs teacher
    loss: float
    train_time: float  # seconds
    inference_time_per_sample: float  # ms
    throughput: float  # samples/sec
    peak_memory_mb: float
    trainable_params: int
    total_params: int
    compression_ratio: float
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class InferenceBenchmark:
    """Inference benchmark results."""
    model_name: str
    latency_mean_ms: float
    latency_std_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_samples_per_sec: float
    peak_memory_mb: float
    num_parameters: int
    
    def to_dict(self) -> Dict:
        return asdict(self)


class DistillationTrainer:
    """Trainer class for knowledge distillation."""
    
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        config: ExperimentConfig,
        device: torch.device,
        num_training_steps: int = None
    ):
        self.teacher = teacher
        self.student = student
        self.config = config
        self.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, student.parameters()),
            lr=config.learning_rate,
            weight_decay=0.01
        )
        
        # Learning rate scheduler with warmup
        if num_training_steps:
            num_warmup_steps = int(num_training_steps * config.warmup_ratio)
            self.scheduler = self._get_linear_schedule_with_warmup(
                self.optimizer, num_warmup_steps, num_training_steps
            )
        else:
            self.scheduler = None
        
        self.scaler = GradScaler('cuda') if device.type == 'cuda' else GradScaler('cpu')
    
    def _get_linear_schedule_with_warmup(self, optimizer, num_warmup_steps, num_training_steps):
        """Create scheduler with linear warmup and decay."""
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(0.0, float(num_training_steps - current_step) / 
                      float(max(1, num_training_steps - num_warmup_steps)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_hidden: Optional[torch.Tensor] = None,
        teacher_hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined distillation loss."""
        # Hard label loss
        ce_loss = F.cross_entropy(student_logits, labels)
        
        # Soft label loss
        student_soft = F.log_softmax(student_logits / self.config.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.config.temperature, dim=-1)
        kd_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (self.config.temperature ** 2)
        
        # Layer alignment loss
        layer_loss = torch.tensor(0.0, device=self.device)
        if student_hidden is not None and teacher_hidden is not None:
            layer_loss = F.mse_loss(student_hidden, teacher_hidden)
        
        # Combined loss
        total_loss = (
            self.config.alpha_ce * ce_loss + 
            self.config.alpha_kd * kd_loss + 
            self.config.alpha_layer * layer_loss
        )
        
        return total_loss, {
            'ce_loss': ce_loss.item(),
            'kd_loss': kd_loss.item(),
            'layer_loss': layer_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.student.train()
        self.teacher.eval()
        
        total_losses = defaultdict(float)
        num_batches = 0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            with autocast(device_type=self.device.type, dtype=torch.float16):
                # Teacher forward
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
                
                # Student forward
                student_out = self.student(input_ids, attention_mask, return_hidden_states=True)
                if isinstance(student_out, tuple):
                    student_logits = student_out[0]
                    student_hidden = student_out[1] if len(student_out) > 1 else None
                else:
                    student_logits = student_out
                    student_hidden = None
                
                # Loss
                loss, loss_dict = self.distillation_loss(
                    student_logits, teacher_logits, labels,
                    student_hidden, teacher_hidden
                )
                loss = loss / self.config.gradient_accumulation
            
            self.scaler.scale(loss).backward()
            
            if (step + 1) % self.config.gradient_accumulation == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
                # Step scheduler
                if self.scheduler:
                    self.scheduler.step()
            
            for k, v in loss_dict.items():
                total_losses[k] += v
            num_batches += 1
            
            pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})
        
        return {k: v / num_batches for k, v in total_losses.items()}
    
    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate model accuracy and loss."""
        self.student.eval()
        
        correct = 0
        total = 0
        total_loss = 0
        num_batches = 0
        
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
                
                loss = F.cross_entropy(logits, labels)
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()
            num_batches += 1
        
        return correct / total, total_loss / num_batches


class InferenceBenchmarker:
    """Benchmark inference performance."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        
    @torch.no_grad()
    def benchmark(
        self,
        batch_size: int = 1,
        seq_length: int = 256,
        num_warmup: int = 10,
        num_runs: int = 100
    ) -> InferenceBenchmark:
        """Run inference benchmark."""
        self.model.eval()
        
        # Create dummy input
        input_ids = torch.randint(0, 30000, (batch_size, seq_length), device=self.device)
        attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=self.device)
        
        # Warmup
        for _ in range(num_warmup):
            with autocast(device_type=self.device.type, dtype=torch.float16):
                _ = self.model(input_ids, attention_mask)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        
        # Benchmark
        latencies = []
        for _ in range(num_runs):
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            with autocast(device_type=self.device.type, dtype=torch.float16):
                _ = self.model(input_ids, attention_mask)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            latencies.append((time.perf_counter() - start) * 1000)  # ms
        
        latencies = np.array(latencies)
        
        # Get peak memory
        if self.device.type == 'cuda':
            peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        else:
            peak_memory = 0
        
        # Count parameters
        num_params = sum(p.numel() for p in self.model.parameters())
        
        return InferenceBenchmark(
            model_name=self.model.__class__.__name__,
            latency_mean_ms=float(np.mean(latencies)),
            latency_std_ms=float(np.std(latencies)),
            latency_p50_ms=float(np.percentile(latencies, 50)),
            latency_p95_ms=float(np.percentile(latencies, 95)),
            latency_p99_ms=float(np.percentile(latencies, 99)),
            throughput_samples_per_sec=1000 / np.mean(latencies) * batch_size,
            peak_memory_mb=peak_memory,
            num_parameters=num_params
        )


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_teacher_accuracy(teacher: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    """Get teacher model accuracy."""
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


def create_student_model(model_name: str, num_classes: int = 2) -> nn.Module:
    """Create a student model by name."""
    if model_name == 'kan':
        return TinyKAN(hidden_dim=64, num_basis=5, num_layers=2, num_classes=num_classes)
    elif model_name == 'kan-v2':
        return TinyKANv2(hidden_dim=48, num_basis=4, num_layers=2, num_classes=num_classes)
    elif model_name == 'gated-kan':
        return GatedKAN(hidden_dim=64, num_basis=8, num_layers=2, num_classes=num_classes)
    elif model_name == 'adakan':
        return AdaKAN(hidden_dim=64, num_basis=8, num_layers=2, num_classes=num_classes)
    elif model_name == 'kan-moe':
        return KANMoE(hidden_dim=64, num_experts=4, num_basis=4, num_layers=2, num_classes=num_classes)
    elif model_name == 'spectral-kan':
        return SpectralKAN(hidden_dim=64, num_frequencies=8, num_layers=2, num_classes=num_classes)
    elif model_name in BASELINE_MODELS:
        return BASELINE_MODELS[model_name](num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def run_single_experiment(
    config: ExperimentConfig,
    teacher: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    teacher_accuracy: float,
    device: torch.device
) -> ExperimentResult:
    """Run a single training experiment with early stopping."""
    set_seed(config.seed)
    
    # Create model
    num_classes = DATASET_CONFIGS[DatasetName(config.dataset_name)].num_classes
    student = create_student_model(config.model_name, num_classes).to(device)
    
    trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in student.parameters())
    teacher_params = sum(p.numel() for p in teacher.parameters())
    compression = teacher_params / trainable_params
    
    # Calculate total training steps for scheduler
    num_training_steps = len(train_loader) * config.epochs // config.gradient_accumulation
    
    # Train with scheduler
    trainer = DistillationTrainer(teacher, student, config, device, num_training_steps)
    
    start_time = time.time()
    best_accuracy = 0
    best_loss = float('inf')
    best_state_dict = None
    patience_counter = 0
    
    for epoch in range(config.epochs):
        train_losses = trainer.train_epoch(train_loader)
        accuracy, loss = trainer.evaluate(test_loader)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_loss = loss
            best_state_dict = {k: v.cpu().clone() for k, v in student.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        print(f"  Epoch {epoch+1}/{config.epochs}: Acc={accuracy*100:.2f}%, Loss={loss:.4f}")
        
        # Early stopping
        if patience_counter >= config.early_stopping_patience:
            print(f"  Early stopping at epoch {epoch+1} (no improvement for {patience_counter} epochs)")
            break
    
    train_time = time.time() - start_time
    
    # Restore best model for inference benchmark
    if best_state_dict:
        student.load_state_dict(best_state_dict)
    
    # Benchmark inference
    benchmarker = InferenceBenchmarker(student, device)
    benchmark = benchmarker.benchmark(batch_size=1, seq_length=config.max_length)
    
    return ExperimentResult(
        config=config.to_dict(),
        accuracy=best_accuracy,
        retention=best_accuracy / teacher_accuracy,
        loss=best_loss,
        train_time=train_time,
        inference_time_per_sample=benchmark.latency_mean_ms,
        throughput=benchmark.throughput_samples_per_sec,
        peak_memory_mb=benchmark.peak_memory_mb,
        trainable_params=trainable_params,
        total_params=total_params,
        compression_ratio=compression
    )


def aggregate_results(results: List[ExperimentResult]) -> Dict[str, Any]:
    """Aggregate results across multiple seeds with confidence intervals."""
    if not results:
        return {}
    
    # Group by model and dataset
    grouped = defaultdict(list)
    for r in results:
        key = (r.config['model_name'], r.config['dataset_name'])
        grouped[key].append(r)
    
    aggregated = {}
    for (model, dataset), group in grouped.items():
        accuracies = [r.accuracy for r in group]
        retentions = [r.retention for r in group]
        latencies = [r.inference_time_per_sample for r in group]
        throughputs = [r.throughput for r in group]
        train_times = [r.train_time for r in group]
        
        n = len(group)
        # 95% confidence interval: mean ± 1.96 * (std / sqrt(n))
        def ci95(values):
            if len(values) < 2:
                return 0.0
            return 1.96 * np.std(values) / np.sqrt(len(values))
        
        key = f"{model}_{dataset}"
        aggregated[key] = {
            'model': model,
            'dataset': dataset,
            'num_seeds': n,
            'accuracy_mean': float(np.mean(accuracies)),
            'accuracy_std': float(np.std(accuracies)),
            'accuracy_ci95': float(ci95(accuracies)),
            'retention_mean': float(np.mean(retentions)),
            'retention_std': float(np.std(retentions)),
            'retention_ci95': float(ci95(retentions)),
            'latency_mean_ms': float(np.mean(latencies)),
            'latency_std_ms': float(np.std(latencies)),
            'throughput_mean': float(np.mean(throughputs)),
            'throughput_std': float(np.std(throughputs)),
            'train_time_mean': float(np.mean(train_times)),
            'train_time_std': float(np.std(train_times)),
            'trainable_params': group[0].trainable_params,
            'total_params': group[0].total_params,
            'compression_ratio': group[0].compression_ratio,
            # Individual runs for reproducibility
            'individual_accuracies': accuracies,
            'individual_retentions': retentions
        }
    
    return aggregated


def save_results(results: List[ExperimentResult], output_dir: str, experiment_name: str):
    """Save experiment results to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual results
    results_data = [r.to_dict() for r in results]
    with open(os.path.join(output_dir, f"{experiment_name}_results.json"), 'w') as f:
        json.dump(results_data, f, indent=2)
    
    # Save aggregated results
    aggregated = aggregate_results(results)
    with open(os.path.join(output_dir, f"{experiment_name}_aggregated.json"), 'w') as f:
        json.dump(aggregated, f, indent=2)
    
    # Generate LaTeX tables
    generate_latex_table(aggregated, os.path.join(output_dir, f"{experiment_name}_table.tex"))
    generate_per_dataset_tables(aggregated, output_dir, experiment_name)
    
    print(f"\nResults saved to {output_dir}/")


def generate_latex_table(aggregated: Dict, output_path: str):
    """Generate main LaTeX table for paper."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comparison of knowledge distillation methods across sentiment analysis datasets. "
        r"Results are mean $\pm$ std over 3 random seeds. Best results per dataset in \textbf{bold}.}",
        r"\label{tab:main_results}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Dataset & Model & Params & Compression & Accuracy (\%) & Retention (\%) & Latency (ms) \\",
        r"\midrule",
    ]
    
    # Group by dataset
    by_dataset = defaultdict(list)
    for key, data in aggregated.items():
        by_dataset[data['dataset']].append(data)
    
    for dataset in sorted(by_dataset.keys()):
        models = by_dataset[dataset]
        # Find best accuracy for this dataset
        best_acc = max(m['accuracy_mean'] for m in models)
        
        for i, data in enumerate(sorted(models, key=lambda x: -x['accuracy_mean'])):
            acc_str = f"{data['accuracy_mean']*100:.1f} $\\pm$ {data['accuracy_std']*100:.1f}"
            ret_str = f"{data['retention_mean']*100:.1f} $\\pm$ {data['retention_std']*100:.1f}"
            
            # Bold best result
            if data['accuracy_mean'] == best_acc:
                acc_str = r"\textbf{" + acc_str + "}"
                ret_str = r"\textbf{" + ret_str + "}"
            
            lat = f"{data['latency_mean_ms']:.2f}"
            params = f"{data['trainable_params']/1e6:.2f}M" if data['trainable_params'] >= 1e6 else f"{data['trainable_params']/1e3:.0f}K"
            comp = f"{data['compression_ratio']:.0f}$\\times$"
            
            ds_name = dataset.upper() if i == 0 else ""
            lines.append(f"{ds_name} & {data['model']} & {params} & {comp} & {acc_str} & {ret_str} & {lat} \\\\")
        
        lines.append(r"\midrule")
    
    # Remove last midrule and add bottomrule
    lines[-1] = r"\bottomrule"
    
    lines.extend([
        r"\end{tabular}",
        r"\end{table*}"
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def generate_per_dataset_tables(aggregated: Dict, output_dir: str, experiment_name: str):
    """Generate separate LaTeX tables per dataset for appendix."""
    by_dataset = defaultdict(list)
    for key, data in aggregated.items():
        by_dataset[data['dataset']].append(data)
    
    for dataset, models in by_dataset.items():
        lines = [
            r"\begin{table}[h]",
            r"\centering",
            f"\\caption{{Results on {dataset.upper()} dataset. Mean $\\pm$ std over {models[0]['num_seeds']} seeds.}}",
            f"\\label{{tab:{dataset}_results}}",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"Model & Accuracy (\%) & Retention (\%) & Latency (ms) & Compression \\",
            r"\midrule",
        ]
        
        best_acc = max(m['accuracy_mean'] for m in models)
        
        for data in sorted(models, key=lambda x: -x['accuracy_mean']):
            acc_str = f"{data['accuracy_mean']*100:.2f} $\\pm$ {data['accuracy_std']*100:.2f}"
            ret_str = f"{data['retention_mean']*100:.2f} $\\pm$ {data['retention_std']*100:.2f}"
            
            if data['accuracy_mean'] == best_acc:
                acc_str = r"\textbf{" + acc_str + "}"
            
            lat = f"{data['latency_mean_ms']:.2f}"
            comp = f"{data['compression_ratio']:.0f}$\\times$"
            
            lines.append(f"{data['model']} & {acc_str} & {ret_str} & {lat} & {comp} \\\\")
        
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}"
        ])
        
        with open(os.path.join(output_dir, f"{experiment_name}_{dataset}_table.tex"), 'w') as f:
            f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Evaluation Framework')
    parser.add_argument('--models', nargs='+', default=['kan', 'distilbert', 'tinybert', 'simple-mlp'],
                       help='Models to evaluate')
    parser.add_argument('--datasets', nargs='+', default=['imdb', 'sst2', 'rotten_tomatoes'],
                       help='Datasets to evaluate on')
    parser.add_argument('--seeds', type=int, default=3, help='Number of seeds for statistical significance')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory')
    parser.add_argument('--experiment-name', type=str, default=None, help='Experiment name')
    parser.add_argument('--train-subset', type=int, default=None, help='Training subset size')
    parser.add_argument('--test-subset', type=int, default=None, help='Test subset size')
    parser.add_argument('--teacher-checkpoint', type=str, default='checkpoints/teacher_best.pt',
                       help='Path to teacher checkpoint')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    experiment_name = args.experiment_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load teacher
    print("\nLoading teacher model...")
    teacher = BERTTeacher().to(device)
    if os.path.exists(args.teacher_checkpoint):
        checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
        teacher.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded teacher from {args.teacher_checkpoint}")
    else:
        print("Warning: No teacher checkpoint found. Using untrained teacher.")
    teacher.eval()
    
    # Results storage
    all_results = []
    
    # Run experiments
    for dataset_name in args.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name.upper()}")
        print('='*60)
        
        try:
            dataset_enum = DatasetName(dataset_name)
        except ValueError:
            print(f"Unknown dataset: {dataset_name}, skipping...")
            continue
        
        # Load dataset
        loader = MultiDatasetLoader(
            datasets=[dataset_enum],
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            test_subset=args.test_subset
        )
        data = loader.load_dataset(dataset_enum)
        train_loader = data['train']
        test_loader = data['test']
        
        # Get teacher accuracy on this dataset
        teacher_acc = get_teacher_accuracy(teacher, test_loader, device)
        print(f"Teacher accuracy: {teacher_acc*100:.2f}%")
        
        for model_name in args.models:
            print(f"\n--- Model: {model_name} ---")
            
            for seed in range(args.seeds):
                print(f"\nSeed {seed + 1}/{args.seeds}")
                
                config = ExperimentConfig(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.lr
                )
                
                try:
                    result = run_single_experiment(
                        config, teacher, train_loader, test_loader,
                        teacher_acc, device
                    )
                    all_results.append(result)
                    
                    print(f"  Result: Acc={result.accuracy*100:.2f}%, "
                          f"Retention={result.retention*100:.2f}%, "
                          f"Latency={result.inference_time_per_sample:.2f}ms")
                    
                except Exception as e:
                    print(f"  Error: {e}")
                    continue
    
    # Save results
    save_results(all_results, args.output_dir, experiment_name)
    
    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    
    aggregated = aggregate_results(all_results)
    for key, data in sorted(aggregated.items()):
        print(f"\n{data['model']} on {data['dataset']}:")
        print(f"  Accuracy: {data['accuracy_mean']*100:.2f} ± {data['accuracy_std']*100:.2f}%")
        print(f"  Retention: {data['retention_mean']*100:.2f} ± {data['retention_std']*100:.2f}%")
        print(f"  Compression: {data['compression_ratio']:.0f}x")
        print(f"  Latency: {data['latency_mean_ms']:.2f} ± {data['latency_std_ms']:.2f} ms")


if __name__ == '__main__':
    main()

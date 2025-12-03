#!/usr/bin/env python3
"""
Full GatedKAN Experiments for ACL/EMNLP Submission

Runs comprehensive experiments comparing GatedKAN against baselines:
- Datasets: IMDB, SST-2, Rotten Tomatoes, CoLA, MNLI, MRPC
- Models: GatedKAN, Simple-MLP, DistilBERT, TinyBERT
- 3 seeds per configuration for significance testing
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
from scipy import stats


# ============================================================================
# Model Definitions
# ============================================================================

class GatedKANLayer(nn.Module):
    """Gated KAN Layer with GLU-style basis selection."""
    
    def __init__(self, in_features: int, out_features: int, num_bases: int = 8, dropout: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_bases = num_bases
        
        # Learnable basis functions (using polynomial-like transformations)
        self.basis_weights = nn.Parameter(torch.randn(num_bases, in_features, out_features) * 0.02)
        self.basis_biases = nn.Parameter(torch.zeros(num_bases, out_features))
        
        # Gating network - determines which bases to use
        self.gate_proj = nn.Linear(in_features, num_bases * 2)  # GLU style
        
        # Output projection
        self.output_proj = nn.Linear(out_features, out_features)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_features)
        
        # Store gate values for visualization
        self.last_gate_values = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        
        # Compute gates using GLU
        gate_input = self.gate_proj(x)  # [batch, num_bases * 2]
        gates, gate_values = gate_input.chunk(2, dim=-1)
        gates = torch.sigmoid(gates) * torch.tanh(gate_values)  # [batch, num_bases]
        
        # Store for visualization
        self.last_gate_values = gates.detach()
        
        # Compute each basis function output
        # x: [batch, in_features]
        # basis_weights: [num_bases, in_features, out_features]
        basis_outputs = torch.einsum('bi,nio->bno', x, self.basis_weights)  # [batch, num_bases, out_features]
        basis_outputs = basis_outputs + self.basis_biases.unsqueeze(0)  # Add biases
        
        # Apply gates
        gates_expanded = gates.unsqueeze(-1)  # [batch, num_bases, 1]
        gated_output = (basis_outputs * gates_expanded).sum(dim=1)  # [batch, out_features]
        
        # Output projection with residual (if dimensions match)
        output = self.output_proj(gated_output)
        output = self.dropout(output)
        output = self.layer_norm(output)
        
        return output


class GatedKANClassifier(nn.Module):
    """GatedKAN-based classifier for sequence classification."""
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        num_classes: int = 2,
        num_layers: int = 2,
        num_bases: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.kan_layers = nn.ModuleList([
            GatedKANLayer(hidden_dim, hidden_dim, num_bases, dropout)
            for _ in range(num_layers)
        ])
        
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, output_hidden_states: bool = False) -> torch.Tensor:
        hidden_states = []
        
        x = self.input_proj(x)
        hidden_states.append(x)
        
        for layer in self.kan_layers:
            x = layer(x)
            hidden_states.append(x)
        
        x = self.dropout(x)
        logits = self.classifier(x)
        
        if output_hidden_states:
            return logits, hidden_states
        return logits
    
    def get_gate_values(self) -> List[torch.Tensor]:
        """Get gate activation values from all layers."""
        return [layer.last_gate_values for layer in self.kan_layers]


class SimpleMLP(nn.Module):
    """Simple MLP baseline with comparable capacity."""
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor, output_hidden_states: bool = False) -> torch.Tensor:
        return self.network(x)


# ============================================================================
# Dataset Loading
# ============================================================================

def load_and_tokenize_dataset(
    dataset_name: str,
    tokenizer,
    max_length: int = 128,
    max_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, int]:
    """Load and tokenize a dataset."""
    
    dataset_configs = {
        'imdb': ('imdb', None, 'text', None, 2),
        'sst2': ('glue', 'sst2', 'sentence', None, 2),
        'rotten_tomatoes': ('rotten_tomatoes', None, 'text', None, 2),
        'cola': ('glue', 'cola', 'sentence', None, 2),
        'mnli': ('glue', 'mnli', 'premise', 'hypothesis', 3),
        'mrpc': ('glue', 'mrpc', 'sentence1', 'sentence2', 2),
    }
    
    if dataset_name not in dataset_configs:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    hf_name, hf_config, text_col, text_col2, num_classes = dataset_configs[dataset_name]
    
    # Load dataset
    if hf_config:
        dataset = load_dataset(hf_name, hf_config, trust_remote_code=True)
    else:
        dataset = load_dataset(hf_name, trust_remote_code=True)
    
    # Get train/val splits
    train_data = dataset['train']
    
    # Handle different validation split names
    if dataset_name == 'mnli':
        val_data = dataset['validation_matched']
    elif 'validation' in dataset:
        val_data = dataset['validation']
    else:
        val_data = dataset['test']
    
    # Sample if needed
    if max_samples:
        train_indices = np.random.choice(len(train_data), min(max_samples, len(train_data)), replace=False)
        val_indices = np.random.choice(len(val_data), min(max_samples // 4, len(val_data)), replace=False)
        train_data = train_data.select(train_indices)
        val_data = val_data.select(val_indices)
    
    def tokenize_function(examples):
        if text_col2:
            return tokenizer(
                examples[text_col],
                examples[text_col2],
                padding='max_length',
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
        else:
            return tokenizer(
                examples[text_col],
                padding='max_length',
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
    
    # Tokenize
    train_tokenized = train_data.map(tokenize_function, batched=True, remove_columns=train_data.column_names)
    val_tokenized = val_data.map(tokenize_function, batched=True, remove_columns=val_data.column_names)
    
    # Get labels
    train_labels = torch.tensor(train_data['label'])
    val_labels = torch.tensor(val_data['label'])
    
    # Create dataloaders
    class TokenizedDataset(torch.utils.data.Dataset):
        def __init__(self, tokenized, labels):
            self.input_ids = torch.tensor(tokenized['input_ids'])
            self.attention_mask = torch.tensor(tokenized['attention_mask'])
            self.labels = labels
            
        def __len__(self):
            return len(self.labels)
        
        def __getitem__(self, idx):
            return {
                'input_ids': self.input_ids[idx],
                'attention_mask': self.attention_mask[idx],
                'labels': self.labels[idx]
            }
    
    train_dataset = TokenizedDataset(train_tokenized, train_labels)
    val_dataset = TokenizedDataset(val_tokenized, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    return train_loader, val_loader, num_classes


# ============================================================================
# Training and Evaluation
# ============================================================================

def get_bert_embeddings(model, input_ids, attention_mask):
    """Extract [CLS] embeddings from BERT."""
    with torch.no_grad():
        outputs = model.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]  # [CLS] token


def train_student_model(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 5,
    learning_rate: float = 2e-4,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> Dict:
    """Train student model with knowledge distillation."""
    
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps)
    
    ce_loss_fn = nn.CrossEntropyLoss()
    kd_loss_fn = nn.KLDivLoss(reduction='batchmean')
    
    best_val_acc = 0.0
    best_state = None
    training_history = []
    
    teacher.eval()
    
    for epoch in range(num_epochs):
        student.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Get teacher predictions and embeddings
            with torch.no_grad():
                teacher_outputs = teacher(input_ids=input_ids, attention_mask=attention_mask)
                teacher_logits = teacher_outputs.logits
                teacher_embeddings = get_bert_embeddings(teacher, input_ids, attention_mask)
            
            # Student forward pass
            student_logits = student(teacher_embeddings)
            
            # Compute losses
            ce_loss = ce_loss_fn(student_logits, labels)
            
            # KD loss
            teacher_probs = torch.softmax(teacher_logits / temperature, dim=-1)
            student_log_probs = torch.log_softmax(student_logits / temperature, dim=-1)
            kd_loss = kd_loss_fn(student_log_probs, teacher_probs) * (temperature ** 2)
            
            # Combined loss
            loss = alpha * kd_loss + (1 - alpha) * ce_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
        
        # Evaluate
        val_acc, val_loss = evaluate_model(student, teacher, val_loader, device)
        
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': total_loss / len(train_loader),
            'val_loss': val_loss,
            'val_acc': val_acc
        })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        
        print(f'  Epoch {epoch+1}: Val Acc = {val_acc:.4f}, Val Loss = {val_loss:.4f}')
    
    # Restore best model
    if best_state:
        student.load_state_dict(best_state)
    
    return {'best_val_acc': best_val_acc, 'history': training_history}


def evaluate_model(
    student: nn.Module,
    teacher: nn.Module,
    val_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float]:
    """Evaluate student model."""
    student.eval()
    teacher.eval()
    
    correct = 0
    total = 0
    total_loss = 0.0
    ce_loss_fn = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Get embeddings from teacher
            teacher_embeddings = get_bert_embeddings(teacher, input_ids, attention_mask)
            
            # Student predictions
            logits = student(teacher_embeddings)
            
            loss = ce_loss_fn(logits, labels)
            total_loss += loss.item()
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    
    return accuracy, avg_loss


def evaluate_distilbert(
    model,
    tokenizer,
    val_loader: DataLoader,
    device: torch.device
) -> float:
    """Evaluate DistilBERT model directly."""
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return correct / total


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Main Experiment Runner
# ============================================================================

@dataclass
class ExperimentConfig:
    datasets: List[str]
    models: List[str]
    seeds: List[int]
    max_samples: Optional[int]
    num_epochs: int
    output_dir: str


def run_experiments(config: ExperimentConfig):
    """Run all experiments."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load teacher and tokenizer
    print("Loading BERT teacher model...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Results storage
    all_results = {}
    
    for dataset_name in config.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name.upper()}")
        print(f"{'='*60}")
        
        all_results[dataset_name] = {}
        
        for seed in config.seeds:
            print(f"\n--- Seed {seed} ---")
            
            # Set seed
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            # Load data
            print(f"Loading {dataset_name} dataset...")
            try:
                train_loader, val_loader, num_classes = load_and_tokenize_dataset(
                    dataset_name, tokenizer, max_samples=config.max_samples
                )
            except Exception as e:
                print(f"Error loading {dataset_name}: {e}")
                continue
            
            # Load teacher for this num_classes
            teacher = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=num_classes
            ).to(device)
            teacher.eval()
            
            for model_name in config.models:
                if model_name not in all_results[dataset_name]:
                    all_results[dataset_name][model_name] = []
                
                print(f"\n  Training {model_name}...")
                start_time = time.time()
                
                if model_name == 'gated-kan':
                    student = GatedKANClassifier(
                        input_dim=768,
                        hidden_dim=128,
                        num_classes=num_classes,
                        num_layers=2,
                        num_bases=8,
                        dropout=0.1
                    ).to(device)
                    
                    result = train_student_model(
                        student, teacher, train_loader, val_loader, device,
                        num_epochs=config.num_epochs
                    )
                    
                    acc = result['best_val_acc']
                    params = count_parameters(student)
                    
                elif model_name == 'simple-mlp':
                    student = SimpleMLP(
                        input_dim=768,
                        hidden_dim=256,
                        num_classes=num_classes,
                        num_layers=2,
                        dropout=0.1
                    ).to(device)
                    
                    result = train_student_model(
                        student, teacher, train_loader, val_loader, device,
                        num_epochs=config.num_epochs
                    )
                    
                    acc = result['best_val_acc']
                    params = count_parameters(student)
                    
                elif model_name == 'distilbert':
                    # Fine-tune DistilBERT
                    # NOTE: DistilBERT can easily OOM on small GPUs. Detect low GPU memory
                    # and fall back to CPU for DistilBERT to avoid crashing the whole run.
                    distilbert_device = device
                    if device.type == 'cuda':
                        try:
                            total_mem = torch.cuda.get_device_properties(device).total_memory
                        except Exception:
                            # Fallback to device 0 if query by object fails
                            total_mem = torch.cuda.get_device_properties(0).total_memory
                        # If total GPU memory < 8 GB, put DistilBERT on CPU to avoid OOM
                        if total_mem < 8 * 1024 ** 3:
                            distilbert_device = torch.device('cpu')
                            print("GPU memory is limited — moving DistilBERT to CPU to avoid OOM.")

                    distilbert = DistilBertForSequenceClassification.from_pretrained(
                        'distilbert-base-uncased',
                        num_labels=num_classes
                    ).to(distilbert_device)

                    # Quick fine-tuning
                    optimizer = torch.optim.AdamW(distilbert.parameters(), lr=2e-5)
                    distilbert.train()

                    for epoch in range(min(3, config.num_epochs)):
                        for batch in tqdm(train_loader, desc=f'DistilBERT Epoch {epoch+1}', leave=False):
                            # Move inputs to the device where DistilBERT resides
                            input_ids = batch['input_ids'].to(distilbert_device)
                            attention_mask = batch['attention_mask'].to(distilbert_device)
                            labels = batch['labels'].to(distilbert_device)

                            outputs = distilbert(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                labels=labels
                            )

                            loss = outputs.loss
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()

                    # Evaluate; pass the device where DistilBERT lives so evaluation uses correct device
                    acc = evaluate_distilbert(distilbert, tokenizer, val_loader, distilbert_device)
                    params = count_parameters(distilbert)

                    del distilbert
                    # Free GPU cache if needed
                    if distilbert_device.type == 'cuda':
                        torch.cuda.empty_cache()
                    
                else:
                    print(f"Unknown model: {model_name}")
                    continue
                
                elapsed = time.time() - start_time
                
                result_entry = {
                    'seed': seed,
                    'accuracy': acc,
                    'params': params,
                    'time': elapsed
                }
                all_results[dataset_name][model_name].append(result_entry)
                
                print(f"    Accuracy: {acc:.4f}, Params: {params:,}, Time: {elapsed:.1f}s")
                
                # Save intermediate results
                save_results(all_results, output_dir / 'results.json')
    
    return all_results


def save_results(results: Dict, path: Path):
    """Save results to JSON."""
    # Convert numpy types to Python types
    def convert(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    with open(path, 'w') as f:
        json.dump(convert(results), f, indent=2)


def generate_summary_table(results: Dict) -> str:
    """Generate LaTeX-style summary table."""
    
    lines = []
    lines.append("=" * 100)
    lines.append("SUMMARY RESULTS")
    lines.append("=" * 100)
    lines.append(f"{'Dataset':<15} {'Model':<15} {'Accuracy':<20} {'Params':<15} {'Compression':<12}")
    lines.append("-" * 100)
    
    bert_params = 109_000_000
    
    for dataset, models in results.items():
        for model_name, runs in models.items():
            if not runs:
                continue
            
            accs = [r['accuracy'] for r in runs]
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            params = runs[0]['params']
            compression = bert_params / params
            
            lines.append(
                f"{dataset:<15} {model_name:<15} {mean_acc:.4f} ± {std_acc:.4f}      {params:>12,}   {compression:>8.1f}×"
            )
    
    lines.append("=" * 100)
    
    return "\n".join(lines)


def run_significance_tests(results: Dict) -> Dict:
    """Run paired t-tests between GatedKAN and other models."""
    
    significance = {}
    
    for dataset, models in results.items():
        if 'gated-kan' not in models:
            continue
        
        gatedkan_accs = [r['accuracy'] for r in models['gated-kan']]
        
        significance[dataset] = {}
        
        for model_name, runs in models.items():
            if model_name == 'gated-kan' or not runs:
                continue
            
            other_accs = [r['accuracy'] for r in runs]
            
            # Paired t-test
            if len(gatedkan_accs) >= 2 and len(other_accs) >= 2:
                t_stat, p_value = stats.ttest_rel(gatedkan_accs[:len(other_accs)], other_accs[:len(gatedkan_accs)])
                
                significance[dataset][model_name] = {
                    'gatedkan_mean': float(np.mean(gatedkan_accs)),
                    'other_mean': float(np.mean(other_accs)),
                    'difference': float(np.mean(gatedkan_accs) - np.mean(other_accs)),
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'significant_005': bool(p_value < 0.05),
                    'significant_001': bool(p_value < 0.01)
                }
    
    return significance


def main():
    """Main entry point."""
    
    print("=" * 70)
    print("GatedKAN Full Experiments for ACL/EMNLP Submission")
    print("=" * 70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    config = ExperimentConfig(
        datasets=['sst2', 'imdb', 'rotten_tomatoes', 'cola', 'mrpc', 'mnli'],
        models=['gated-kan', 'simple-mlp', 'distilbert'],
        seeds=[42, 123, 456],
        max_samples=10000,  # Limit for faster experiments
        num_epochs=5,
        output_dir='results/paper/full_gatedkan_experiments'
    )
    
    print(f"\nConfiguration:")
    print(f"  Datasets: {config.datasets}")
    print(f"  Models: {config.models}")
    print(f"  Seeds: {config.seeds}")
    print(f"  Max samples per dataset: {config.max_samples}")
    print(f"  Epochs: {config.num_epochs}")
    
    # Run experiments
    results = run_experiments(config)
    
    # Generate summary
    print("\n" + generate_summary_table(results))
    
    # Save final results
    output_dir = Path(config.output_dir)
    save_results(results, output_dir / 'final_results.json')
    
    # Run significance tests
    print("\n" + "=" * 70)
    print("SIGNIFICANCE TESTS (GatedKAN vs Others)")
    print("=" * 70)
    
    significance = run_significance_tests(results)
    save_results(significance, output_dir / 'significance_tests.json')
    
    for dataset, tests in significance.items():
        print(f"\n{dataset.upper()}:")
        for model, stats_data in tests.items():
            sig_marker = "**" if stats_data['significant_001'] else "*" if stats_data['significant_005'] else ""
            print(f"  vs {model}: Δ = {stats_data['difference']:+.4f}, p = {stats_data['p_value']:.4f} {sig_marker}")
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Results saved to:", output_dir)


if __name__ == '__main__':
    main()

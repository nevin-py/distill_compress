"""
Efficiency Analysis: FLOPs, Memory, Training Time.

Provides detailed efficiency comparison beyond just inference latency:
1. FLOPs estimation for forward pass
2. GPU memory usage during training and inference
3. Training time per epoch
4. Energy efficiency estimates

Essential for claims about compression efficiency.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.student_kan import TinyKAN, TinyKANv2
from src.models.baselines import SimpleMLPStudent, TinyBERTStudent, DistilBERTBaseline
from src.models.teacher import BERTTeacher


@dataclass
class EfficiencyMetrics:
    """Comprehensive efficiency metrics for a model."""
    model_name: str
    trainable_params: int
    total_params: int
    
    # FLOPs
    forward_flops: int  # Approximate
    
    # Memory
    model_memory_mb: float
    forward_memory_mb: float  # Peak during forward
    training_memory_mb: float  # Peak during training
    
    # Time
    forward_time_ms: float
    backward_time_ms: float
    training_time_per_epoch_s: float
    
    # Derived metrics
    flops_per_param: float
    accuracy_per_mb: float  # If accuracy provided
    
    def to_dict(self) -> Dict:
        return asdict(self)


def count_model_flops(model: nn.Module, input_shape: Tuple[int, int]) -> int:
    """
    Estimate FLOPs for a forward pass.
    
    This is a simplified estimation focusing on major operations:
    - Linear layers: 2 * in_features * out_features (multiply-add)
    - Attention: O(seq_len^2 * hidden_dim)
    - Embeddings: lookup only, negligible
    """
    batch_size, seq_len = input_shape
    total_flops = 0
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 2 * in * out * batch (multiply-add per output)
            # Note: for batched input, multiply by batch_size
            in_features = module.in_features
            out_features = module.out_features
            flops = 2 * in_features * out_features
            total_flops += flops
            
        elif isinstance(module, nn.MultiheadAttention):
            # Q, K, V projections: 3 * seq * hidden * hidden
            # Attention scores: seq * seq * hidden
            # Output projection: seq * hidden * hidden
            embed_dim = module.embed_dim
            flops = 4 * seq_len * embed_dim * embed_dim + seq_len * seq_len * embed_dim
            total_flops += flops
            
        elif isinstance(module, nn.LayerNorm):
            # Mean, var, normalize: ~5 ops per element
            flops = 5 * module.normalized_shape[0]
            total_flops += flops
    
    return total_flops * batch_size


def measure_memory(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 16,
    seq_len: int = 256
) -> Tuple[float, float, float]:
    """
    Measure GPU memory usage.
    
    Returns: (model_memory_mb, forward_peak_mb, training_peak_mb)
    """
    if device.type != 'cuda':
        return 0.0, 0.0, 0.0
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Model memory
    model = model.to(device)
    torch.cuda.synchronize()
    model_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    # Create dummy input
    input_ids = torch.randint(0, 30000, (batch_size, seq_len), device=device)
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    labels = torch.randint(0, 2, (batch_size,), device=device)
    
    # Forward pass memory
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        _ = model(input_ids, attention_mask)
    torch.cuda.synchronize()
    forward_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    # Training memory
    torch.cuda.reset_peak_memory_stats()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    
    output = model(input_ids, attention_mask)
    if isinstance(output, tuple):
        logits = output[0]
    else:
        logits = output
    
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
    
    torch.cuda.synchronize()
    training_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    # Cleanup
    optimizer.zero_grad()
    torch.cuda.empty_cache()
    
    return model_memory, forward_memory, training_memory


def measure_time(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 16,
    seq_len: int = 256,
    num_warmup: int = 10,
    num_runs: int = 50
) -> Tuple[float, float]:
    """
    Measure forward and backward pass time.
    
    Returns: (forward_time_ms, backward_time_ms)
    """
    model = model.to(device)
    model.train()
    
    # Create dummy input
    input_ids = torch.randint(0, 30000, (batch_size, seq_len), device=device)
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    labels = torch.randint(0, 2, (batch_size,), device=device)
    
    # Warmup
    for _ in range(num_warmup):
        output = model(input_ids, attention_mask)
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        model.zero_grad()
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Measure forward time
    forward_times = []
    model.eval()
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(input_ids, attention_mask)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            forward_times.append((time.perf_counter() - start) * 1000)
    
    # Measure backward time
    backward_times = []
    model.train()
    for _ in range(num_runs):
        output = model(input_ids, attention_mask)
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        backward_times.append((time.perf_counter() - start) * 1000)
        model.zero_grad()
    
    return np.mean(forward_times), np.mean(backward_times)


def measure_training_time(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    num_steps: int = 100
) -> float:
    """Measure time for training steps."""
    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    
    step = 0
    for batch in train_loader:
        if step >= num_steps:
            break
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        output = model(input_ids, attention_mask)
        if isinstance(output, tuple):
            logits = output[0]
        else:
            logits = output
        
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        
        step += 1
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    
    # Estimate time per epoch
    steps_per_epoch = len(train_loader)
    time_per_epoch = (elapsed / num_steps) * steps_per_epoch
    
    return time_per_epoch


def analyze_model_efficiency(
    model: nn.Module,
    model_name: str,
    device: torch.device,
    train_loader: Optional[DataLoader] = None,
    batch_size: int = 16,
    seq_len: int = 256
) -> EfficiencyMetrics:
    """Run comprehensive efficiency analysis for a model."""
    print(f"\nAnalyzing {model_name}...")
    
    # Count parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    # Estimate FLOPs
    flops = count_model_flops(model, (batch_size, seq_len))
    
    # Measure memory
    model_mem, forward_mem, train_mem = measure_memory(model, device, batch_size, seq_len)
    
    # Measure time
    forward_time, backward_time = measure_time(model, device, batch_size, seq_len)
    
    # Measure training time per epoch
    if train_loader:
        epoch_time = measure_training_time(model, train_loader, device)
    else:
        epoch_time = 0.0
    
    return EfficiencyMetrics(
        model_name=model_name,
        trainable_params=trainable_params,
        total_params=total_params,
        forward_flops=flops,
        model_memory_mb=model_mem,
        forward_memory_mb=forward_mem,
        training_memory_mb=train_mem,
        forward_time_ms=forward_time,
        backward_time_ms=backward_time,
        training_time_per_epoch_s=epoch_time,
        flops_per_param=flops / trainable_params if trainable_params > 0 else 0,
        accuracy_per_mb=0.0  # To be filled later with accuracy data
    )


def generate_efficiency_latex(metrics: List[EfficiencyMetrics], output_path: str):
    """Generate LaTeX table for efficiency comparison."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Computational efficiency comparison. FLOPs are for a single forward pass with batch size 16, "
        r"sequence length 256. Memory measured on GPU during training.}",
        r"\label{tab:efficiency}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Params & FLOPs & Fwd (ms) & Bwd (ms) & Train Mem (MB) & Epoch (s) \\",
        r"\midrule"
    ]
    
    for m in sorted(metrics, key=lambda x: x.trainable_params):
        params_str = f"{m.trainable_params/1e6:.2f}M" if m.trainable_params >= 1e6 else f"{m.trainable_params/1e3:.0f}K"
        flops_str = f"{m.forward_flops/1e9:.2f}G" if m.forward_flops >= 1e9 else f"{m.forward_flops/1e6:.0f}M"
        
        lines.append(
            f"{m.model_name} & {params_str} & {flops_str} & "
            f"{m.forward_time_ms:.2f} & {m.backward_time_ms:.2f} & "
            f"{m.training_memory_mb:.0f} & {m.training_time_per_epoch_s:.1f} \\\\"
        )
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}"
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Efficiency Analysis')
    parser.add_argument('--output-dir', type=str, default='results/efficiency',
                       help='Output directory')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--seq-len', type=int, default=256, help='Sequence length')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Models to analyze
    models = {
        'TinyKAN': TinyKAN(hidden_dim=64, num_basis=5, num_layers=2),
        'TinyKAN-v2': TinyKANv2(hidden_dim=48, num_basis=4, num_layers=2),
        'Simple-MLP': SimpleMLPStudent(),
        'BERT (Teacher)': BERTTeacher(),
    }
    
    # Optional: add pretrained baselines if available
    try:
        models['TinyBERT'] = TinyBERTStudent()
    except Exception as e:
        print(f"Could not load TinyBERT: {e}")
    
    # Analyze each model
    all_metrics = []
    
    for name, model in models.items():
        try:
            metrics = analyze_model_efficiency(
                model, name, device,
                batch_size=args.batch_size,
                seq_len=args.seq_len
            )
            all_metrics.append(metrics)
            
            print(f"\n{name}:")
            print(f"  Params: {metrics.trainable_params:,}")
            print(f"  FLOPs: {metrics.forward_flops:,}")
            print(f"  Forward: {metrics.forward_time_ms:.2f}ms")
            print(f"  Backward: {metrics.backward_time_ms:.2f}ms")
            print(f"  Train Memory: {metrics.training_memory_mb:.0f}MB")
            
        except Exception as e:
            print(f"Error analyzing {name}: {e}")
            continue
        finally:
            # Clean up GPU memory
            del model
            torch.cuda.empty_cache()
    
    # Save results
    results_data = [m.to_dict() for m in all_metrics]
    with open(os.path.join(args.output_dir, 'efficiency_metrics.json'), 'w') as f:
        json.dump(results_data, f, indent=2)
    
    generate_efficiency_latex(all_metrics, os.path.join(args.output_dir, 'efficiency_table.tex'))
    
    print(f"\nResults saved to {args.output_dir}/")


if __name__ == '__main__':
    main()

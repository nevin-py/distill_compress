"""
Inference Benchmarking Suite for Knowledge Distillation Models.

Comprehensive benchmarking including:
1. Latency analysis (mean, std, percentiles)
2. Throughput (samples/second at various batch sizes)
3. Memory usage (peak, sustained)
4. FLOPs estimation
5. Model profiling

This addresses the key concern: "Compression doesn't always mean faster"

Usage:
    python experiments/benchmark_inference.py --models kan distilbert tinybert
"""

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.baselines import BASELINE_MODELS
from src.models.student_kan import TinyKAN, TinyKANv2
from src.models.teacher import BERTTeacher


@dataclass
class LatencyResult:
    """Latency benchmark results."""
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float


@dataclass
class ThroughputResult:
    """Throughput benchmark results."""
    batch_size: int
    samples_per_second: float
    batches_per_second: float


@dataclass
class MemoryResult:
    """Memory benchmark results."""
    model_size_mb: float
    peak_memory_mb: float
    activation_memory_mb: float
    gpu_memory_allocated_mb: float


@dataclass
class ComprehensiveBenchmark:
    """Complete benchmark results for a model."""
    model_name: str
    num_parameters: int
    trainable_parameters: int
    model_size_mb: float
    compression_ratio: float
    
    # Latency at different sequence lengths
    latency_seq_128: LatencyResult
    latency_seq_256: LatencyResult
    latency_seq_512: LatencyResult
    
    # Throughput at different batch sizes
    throughput_batch_1: ThroughputResult
    throughput_batch_8: ThroughputResult
    throughput_batch_32: ThroughputResult
    
    # Memory
    memory: MemoryResult
    
    # Speedup vs teacher
    speedup_vs_teacher: float
    
    def to_dict(self) -> Dict:
        return {
            'model_name': self.model_name,
            'num_parameters': self.num_parameters,
            'trainable_parameters': self.trainable_parameters,
            'model_size_mb': self.model_size_mb,
            'compression_ratio': self.compression_ratio,
            'latency_seq_128': asdict(self.latency_seq_128),
            'latency_seq_256': asdict(self.latency_seq_256),
            'latency_seq_512': asdict(self.latency_seq_512),
            'throughput_batch_1': asdict(self.throughput_batch_1),
            'throughput_batch_8': asdict(self.throughput_batch_8),
            'throughput_batch_32': asdict(self.throughput_batch_32),
            'memory': asdict(self.memory),
            'speedup_vs_teacher': self.speedup_vs_teacher
        }


class InferenceBenchmarker:
    """Comprehensive inference benchmarking suite."""
    
    def __init__(self, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = use_fp16
        self.teacher_latency = None  # Will be set for speedup calculation
        
    def _clear_cache(self):
        """Clear GPU cache between benchmarks."""
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    def _warmup(self, model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, num_warmup: int = 20):
        """Warmup the model."""
        model.eval()
        with torch.no_grad():
            for _ in range(num_warmup):
                if self.use_fp16:
                    with autocast(device_type=self.device.type, dtype=torch.float16):
                        _ = model(input_ids, attention_mask)
                else:
                    _ = model(input_ids, attention_mask)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
    
    def benchmark_latency(
        self,
        model: nn.Module,
        batch_size: int = 1,
        seq_length: int = 256,
        num_runs: int = 200
    ) -> LatencyResult:
        """Benchmark inference latency."""
        self._clear_cache()
        
        input_ids = torch.randint(0, 30000, (batch_size, seq_length), device=self.device)
        attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=self.device)
        
        # Warmup
        self._warmup(model, input_ids, attention_mask)
        
        # Benchmark
        latencies = []
        with torch.no_grad():
            for _ in range(num_runs):
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                
                if self.use_fp16:
                    with autocast(device_type=self.device.type, dtype=torch.float16):
                        _ = model(input_ids, attention_mask)
                else:
                    _ = model(input_ids, attention_mask)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                latencies.append((time.perf_counter() - start) * 1000)  # Convert to ms
        
        latencies = np.array(latencies)
        
        return LatencyResult(
            mean_ms=float(np.mean(latencies)),
            std_ms=float(np.std(latencies)),
            min_ms=float(np.min(latencies)),
            max_ms=float(np.max(latencies)),
            p50_ms=float(np.percentile(latencies, 50)),
            p90_ms=float(np.percentile(latencies, 90)),
            p95_ms=float(np.percentile(latencies, 95)),
            p99_ms=float(np.percentile(latencies, 99))
        )
    
    def benchmark_throughput(
        self,
        model: nn.Module,
        batch_size: int,
        seq_length: int = 256,
        duration_seconds: float = 10.0
    ) -> ThroughputResult:
        """Benchmark throughput at a given batch size."""
        self._clear_cache()
        
        input_ids = torch.randint(0, 30000, (batch_size, seq_length), device=self.device)
        attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=self.device)
        
        # Warmup
        self._warmup(model, input_ids, attention_mask, num_warmup=10)
        
        # Benchmark
        num_batches = 0
        start_time = time.perf_counter()
        
        with torch.no_grad():
            while time.perf_counter() - start_time < duration_seconds:
                if self.use_fp16:
                    with autocast(device_type=self.device.type, dtype=torch.float16):
                        _ = model(input_ids, attention_mask)
                else:
                    _ = model(input_ids, attention_mask)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                num_batches += 1
        
        elapsed = time.perf_counter() - start_time
        
        return ThroughputResult(
            batch_size=batch_size,
            samples_per_second=(num_batches * batch_size) / elapsed,
            batches_per_second=num_batches / elapsed
        )
    
    def benchmark_memory(
        self,
        model: nn.Module,
        batch_size: int = 8,
        seq_length: int = 256
    ) -> MemoryResult:
        """Benchmark memory usage."""
        self._clear_cache()
        
        # Model size
        model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
        
        if self.device.type != 'cuda':
            return MemoryResult(
                model_size_mb=model_size,
                peak_memory_mb=0,
                activation_memory_mb=0,
                gpu_memory_allocated_mb=0
            )
        
        torch.cuda.reset_peak_memory_stats()
        
        input_ids = torch.randint(0, 30000, (batch_size, seq_length), device=self.device)
        attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=self.device)
        
        # Baseline memory
        torch.cuda.synchronize()
        baseline_memory = torch.cuda.memory_allocated() / 1024 / 1024
        
        # Forward pass
        with torch.no_grad():
            if self.use_fp16:
                with autocast(device_type=self.device.type, dtype=torch.float16):
                    _ = model(input_ids, attention_mask)
            else:
                _ = model(input_ids, attention_mask)
        
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
        current_memory = torch.cuda.memory_allocated() / 1024 / 1024
        
        return MemoryResult(
            model_size_mb=model_size,
            peak_memory_mb=peak_memory,
            activation_memory_mb=peak_memory - baseline_memory,
            gpu_memory_allocated_mb=current_memory
        )
    
    def benchmark_model(self, model: nn.Module, model_name: str) -> ComprehensiveBenchmark:
        """Run comprehensive benchmarks on a model."""
        model = model.to(self.device)
        model.eval()
        
        print(f"\n  Benchmarking {model_name}...")
        
        # Parameter counts
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
        
        # Compression ratio vs BERT (109M params)
        compression = 109_483_778 / num_params
        
        print(f"    Parameters: {num_params:,} ({trainable_params:,} trainable)")
        print(f"    Model size: {model_size:.2f} MB")
        print(f"    Compression: {compression:.1f}x")
        
        # Latency at different sequence lengths
        print("    Benchmarking latency...")
        latency_128 = self.benchmark_latency(model, batch_size=1, seq_length=128)
        latency_256 = self.benchmark_latency(model, batch_size=1, seq_length=256)
        latency_512 = self.benchmark_latency(model, batch_size=1, seq_length=512)
        
        print(f"      Seq 128: {latency_128.mean_ms:.2f} ± {latency_128.std_ms:.2f} ms")
        print(f"      Seq 256: {latency_256.mean_ms:.2f} ± {latency_256.std_ms:.2f} ms")
        print(f"      Seq 512: {latency_512.mean_ms:.2f} ± {latency_512.std_ms:.2f} ms")
        
        # Throughput at different batch sizes
        print("    Benchmarking throughput...")
        throughput_1 = self.benchmark_throughput(model, batch_size=1, duration_seconds=5)
        throughput_8 = self.benchmark_throughput(model, batch_size=8, duration_seconds=5)
        throughput_32 = self.benchmark_throughput(model, batch_size=32, duration_seconds=5)
        
        print(f"      Batch 1: {throughput_1.samples_per_second:.1f} samples/sec")
        print(f"      Batch 8: {throughput_8.samples_per_second:.1f} samples/sec")
        print(f"      Batch 32: {throughput_32.samples_per_second:.1f} samples/sec")
        
        # Memory
        print("    Benchmarking memory...")
        memory = self.benchmark_memory(model, batch_size=8, seq_length=256)
        print(f"      Peak memory: {memory.peak_memory_mb:.2f} MB")
        
        # Speedup vs teacher
        speedup = self.teacher_latency / latency_256.mean_ms if self.teacher_latency else 1.0
        print(f"    Speedup vs teacher: {speedup:.2f}x")
        
        return ComprehensiveBenchmark(
            model_name=model_name,
            num_parameters=num_params,
            trainable_parameters=trainable_params,
            model_size_mb=model_size,
            compression_ratio=compression,
            latency_seq_128=latency_128,
            latency_seq_256=latency_256,
            latency_seq_512=latency_512,
            throughput_batch_1=throughput_1,
            throughput_batch_8=throughput_8,
            throughput_batch_32=throughput_32,
            memory=memory,
            speedup_vs_teacher=speedup
        )


def create_model(model_name: str) -> nn.Module:
    """Create a model by name."""
    if model_name == 'teacher' or model_name == 'bert':
        return BERTTeacher()
    elif model_name == 'kan':
        return TinyKAN(hidden_dim=64, num_basis=5, num_layers=2)
    elif model_name == 'kan-v2':
        return TinyKANv2(hidden_dim=48, num_basis=4, num_layers=2)
    elif model_name in BASELINE_MODELS:
        return BASELINE_MODELS[model_name](num_classes=2)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def generate_report(benchmarks: Dict[str, ComprehensiveBenchmark], output_dir: str):
    """Generate comprehensive benchmark report."""
    os.makedirs(output_dir, exist_ok=True)
    
    # JSON results
    results = {name: b.to_dict() for name, b in benchmarks.items()}
    with open(os.path.join(output_dir, 'benchmark_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Inference performance comparison. Latency measured at batch size 1, sequence length 256.}",
        r"\label{tab:inference}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Params & Size (MB) & Latency (ms) & Throughput & Speedup \\",
        r"\midrule",
    ]
    
    for name, b in sorted(benchmarks.items(), key=lambda x: x[1].num_parameters, reverse=True):
        params = f"{b.num_parameters/1e6:.1f}M"
        size = f"{b.model_size_mb:.1f}"
        latency = f"{b.latency_seq_256.mean_ms:.2f} ± {b.latency_seq_256.std_ms:.2f}"
        throughput = f"{b.throughput_batch_8.samples_per_second:.0f}"
        speedup = f"{b.speedup_vs_teacher:.1f}x"
        
        lines.append(f"{name} & {params} & {size} & {latency} & {throughput} & {speedup} \\\\")
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])
    
    with open(os.path.join(output_dir, 'inference_table.tex'), 'w') as f:
        f.write('\n'.join(lines))
    
    # Generate markdown summary
    md_lines = [
        "# Inference Benchmark Results\n",
        "## Summary\n",
        "| Model | Parameters | Size (MB) | Latency (ms) | Throughput (samples/s) | Speedup |",
        "|-------|------------|-----------|--------------|------------------------|---------|"
    ]
    
    for name, b in sorted(benchmarks.items(), key=lambda x: x[1].latency_seq_256.mean_ms):
        md_lines.append(
            f"| {name} | {b.num_parameters:,} | {b.model_size_mb:.1f} | "
            f"{b.latency_seq_256.mean_ms:.2f} ± {b.latency_seq_256.std_ms:.2f} | "
            f"{b.throughput_batch_8.samples_per_second:.0f} | {b.speedup_vs_teacher:.1f}x |"
        )
    
    md_lines.extend([
        "\n## Key Findings\n",
        "- **Compression ≠ Speed**: Models with extreme compression may not always be faster due to:",
        "  - Non-optimized custom operations",
        "  - Memory bandwidth bottlenecks",
        "  - Lack of hardware acceleration support\n",
        "- **Latency vs Throughput**: Batching significantly improves throughput efficiency\n",
        "- **Memory**: Smaller models use less memory, enabling larger batch sizes\n"
    ])
    
    with open(os.path.join(output_dir, 'benchmark_report.md'), 'w') as f:
        f.write('\n'.join(md_lines))
    
    print(f"\nReports saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Inference Benchmarking Suite')
    parser.add_argument('--models', nargs='+', 
                       default=['teacher', 'kan', 'kan-v2', 'distilbert', 'tinybert', 'simple-mlp'],
                       help='Models to benchmark')
    parser.add_argument('--output-dir', type=str, default='results/benchmarks',
                       help='Output directory for results')
    parser.add_argument('--no-fp16', action='store_true', help='Disable FP16')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    benchmarker = InferenceBenchmarker(device, use_fp16=not args.no_fp16)
    benchmarks = {}
    
    print("\n" + "=" * 60)
    print("INFERENCE BENCHMARKING SUITE")
    print("=" * 60)
    
    # First benchmark teacher to get baseline
    if 'teacher' in args.models or 'bert' in args.models:
        teacher_name = 'teacher' if 'teacher' in args.models else 'bert'
        print(f"\nBenchmarking teacher model first (for speedup calculation)...")
        teacher = create_model('teacher')
        teacher_benchmark = benchmarker.benchmark_model(teacher, 'BERT-base (Teacher)')
        benchmarks['BERT-base'] = teacher_benchmark
        benchmarker.teacher_latency = teacher_benchmark.latency_seq_256.mean_ms
        del teacher
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    # Benchmark other models
    for model_name in args.models:
        if model_name in ['teacher', 'bert']:
            continue
        
        try:
            model = create_model(model_name)
            benchmark = benchmarker.benchmark_model(model, model_name)
            benchmarks[model_name] = benchmark
            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Error benchmarking {model_name}: {e}")
            continue
    
    # Generate reports
    generate_report(benchmarks, args.output_dir)
    
    # Print final summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Params':>12} {'Latency (ms)':>15} {'Throughput':>12} {'Speedup':>10}")
    print("-" * 70)
    
    for name, b in sorted(benchmarks.items(), key=lambda x: x[1].latency_seq_256.mean_ms):
        print(f"{name:<20} {b.num_parameters:>12,} {b.latency_seq_256.mean_ms:>12.2f} ms "
              f"{b.throughput_batch_8.samples_per_second:>10.0f}/s {b.speedup_vs_teacher:>8.1f}x")


if __name__ == '__main__':
    main()

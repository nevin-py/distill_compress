"""
Evaluation and Metrics for Knowledge Distillation
Compares model performance, size, and inference speed
"""

import argparse
import os
import json
import time
import torch
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.models.teacher import BERTTeacher
from src.models.student import TinyMLPStudent


def measure_inference_time(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = "cpu",
    num_batches: int = 100,
    warmup_batches: int = 10
) -> Dict[str, float]:
    """
    Measure inference time for a model.
    
    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device for inference
        num_batches: Number of batches to time
        warmup_batches: Number of warmup batches
        
    Returns:
        Dictionary with timing statistics
    """
    model = model.to(device)
    model.eval()
    
    times = []
    batch_sizes = []
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches + warmup_batches:
                break
            
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            # Synchronize for accurate timing on GPU
            if device == "cuda":
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model(input_ids, attention_mask)
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            elapsed = time.perf_counter() - start
            
            # Skip warmup batches
            if i >= warmup_batches:
                times.append(elapsed)
                batch_sizes.append(input_ids.size(0))
    
    times = np.array(times)
    batch_sizes = np.array(batch_sizes)
    
    # Calculate per-sample latency
    per_sample_times = times / batch_sizes
    
    return {
        "mean_batch_time_ms": np.mean(times) * 1000,
        "std_batch_time_ms": np.std(times) * 1000,
        "mean_sample_time_ms": np.mean(per_sample_times) * 1000,
        "std_sample_time_ms": np.std(per_sample_times) * 1000,
        "throughput_samples_per_sec": np.sum(batch_sizes) / np.sum(times),
        "total_samples": int(np.sum(batch_sizes)),
        "total_time_sec": float(np.sum(times))
    }


def evaluate_accuracy(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = "cpu"
) -> Dict[str, float]:
    """
    Evaluate model accuracy.
    
    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device for inference
        
    Returns:
        Dictionary with accuracy metrics
    """
    model = model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask)
            logits = outputs["logits"]
            
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate additional metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    return {
        "accuracy": correct / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_samples": total
    }


def full_evaluation(
    teacher_path: str,
    student_path: str,
    batch_size: int = 32,
    test_subset: int = None,
    device: str = "cpu"
) -> Dict:
    """
    Run full evaluation comparing teacher and student models.
    
    Args:
        teacher_path: Path to teacher checkpoint
        student_path: Path to student checkpoint
        batch_size: Batch size for evaluation
        test_subset: Subset size for testing
        device: Device for inference
        
    Returns:
        Dictionary with all comparison metrics
    """
    print("Loading models...")
    
    # Load models
    teacher = BERTTeacher.load_model(teacher_path)
    student = TinyMLPStudent.load_model(student_path, inference_only=True)
    
    # Load data
    print("Loading test data...")
    _, test_loader = get_dataloaders(
        batch_size=batch_size,
        test_subset=test_subset
    )
    
    results = {
        "model_comparison": {},
        "teacher_metrics": {},
        "student_metrics": {},
        "speedup": {}
    }
    
    # Model size comparison
    print("\n" + "="*60)
    print("MODEL SIZE COMPARISON")
    print("="*60)
    
    teacher_params = teacher.get_model_size()
    teacher_size = teacher.get_model_size_mb()
    student_params = student.get_inference_model_size()
    student_size = student.get_inference_model_size_mb()
    
    results["model_comparison"] = {
        "teacher_params": teacher_params,
        "teacher_size_mb": teacher_size,
        "student_params": student_params,
        "student_size_mb": student_size,
        "param_compression": teacher_params / student_params,
        "size_compression": teacher_size / student_size
    }
    
    print(f"Teacher: {teacher_params:,} params ({teacher_size:.2f} MB)")
    print(f"Student: {student_params:,} params ({student_size:.2f} MB)")
    print(f"Compression: {results['model_comparison']['param_compression']:.1f}x params, "
          f"{results['model_comparison']['size_compression']:.1f}x size")
    
    # Accuracy evaluation
    print("\n" + "="*60)
    print("ACCURACY EVALUATION")
    print("="*60)
    
    print("\nEvaluating teacher...")
    teacher_accuracy = evaluate_accuracy(teacher, test_loader, device)
    results["teacher_metrics"]["accuracy"] = teacher_accuracy
    
    print("\nEvaluating student...")
    student_accuracy = evaluate_accuracy(student, test_loader, device)
    results["student_metrics"]["accuracy"] = student_accuracy
    
    performance_retention = (student_accuracy["accuracy"] / teacher_accuracy["accuracy"]) * 100
    
    print(f"\nTeacher Accuracy: {teacher_accuracy['accuracy']:.4f}")
    print(f"Student Accuracy: {student_accuracy['accuracy']:.4f}")
    print(f"Performance Retention: {performance_retention:.1f}%")
    
    results["performance_retention"] = performance_retention
    
    # Inference speed (CPU - the deployment target)
    print("\n" + "="*60)
    print("INFERENCE SPEED (CPU)")
    print("="*60)
    
    print("\nMeasuring teacher inference time...")
    teacher_speed = measure_inference_time(teacher, test_loader, "cpu")
    results["teacher_metrics"]["speed"] = teacher_speed
    
    print("\nMeasuring student inference time...")
    student_speed = measure_inference_time(student, test_loader, "cpu")
    results["student_metrics"]["speed"] = student_speed
    
    speedup = teacher_speed["mean_sample_time_ms"] / student_speed["mean_sample_time_ms"]
    
    print(f"\nTeacher: {teacher_speed['mean_sample_time_ms']:.2f} ms/sample")
    print(f"Student: {student_speed['mean_sample_time_ms']:.2f} ms/sample")
    print(f"Speedup: {speedup:.1f}x")
    
    results["speedup"] = {
        "latency_speedup": speedup,
        "teacher_throughput": teacher_speed["throughput_samples_per_sec"],
        "student_throughput": student_speed["throughput_samples_per_sec"]
    }
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Size Compression: {results['model_comparison']['param_compression']:.1f}x")
    print(f"Performance Retention: {performance_retention:.1f}%")
    print(f"Inference Speedup: {speedup:.1f}x")
    
    return results


def create_comparison_plots(results: Dict, save_dir: str):
    """
    Create visualization plots for model comparison.
    
    Args:
        results: Evaluation results dictionary
        save_dir: Directory to save plots
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    
    # 1. Model size comparison
    fig, ax = plt.subplots()
    models = ["BERT Teacher", "TinyMLP Student"]
    sizes = [
        results["model_comparison"]["teacher_size_mb"],
        results["model_comparison"]["student_size_mb"]
    ]
    colors = ["#4A90D9", "#50C878"]
    
    bars = ax.bar(models, sizes, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel("Model Size (MB)", fontsize=12)
    ax.set_title("Model Size Comparison", fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar, size in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
               f'{size:.1f} MB', ha='center', va='bottom', fontsize=11)
    
    # Add compression ratio annotation
    ax.annotate(f"{results['model_comparison']['size_compression']:.0f}x smaller",
               xy=(1, sizes[1]), xytext=(1.3, sizes[0]/2),
               fontsize=12, fontweight='bold',
               arrowprops=dict(arrowstyle='->', color='red'))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "size_comparison.png"), dpi=150)
    plt.close()
    
    # 2. Accuracy comparison
    fig, ax = plt.subplots()
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    teacher_scores = [
        results["teacher_metrics"]["accuracy"]["accuracy"],
        results["teacher_metrics"]["accuracy"]["precision"],
        results["teacher_metrics"]["accuracy"]["recall"],
        results["teacher_metrics"]["accuracy"]["f1"]
    ]
    student_scores = [
        results["student_metrics"]["accuracy"]["accuracy"],
        results["student_metrics"]["accuracy"]["precision"],
        results["student_metrics"]["accuracy"]["recall"],
        results["student_metrics"]["accuracy"]["f1"]
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, teacher_scores, width, label='Teacher',
                   color="#4A90D9", edgecolor='black')
    bars2 = ax.bar(x + width/2, student_scores, width, label='Student',
                   color="#50C878", edgecolor='black')
    
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Performance Metrics Comparison", fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    # Add retention percentage
    retention = results["performance_retention"]
    ax.text(0.5, 0.02, f"Performance Retention: {retention:.1f}%",
           transform=ax.transAxes, fontsize=12, fontweight='bold',
           ha='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_comparison.png"), dpi=150)
    plt.close()
    
    # 3. Inference speed comparison
    fig, ax = plt.subplots()
    latencies = [
        results["teacher_metrics"]["speed"]["mean_sample_time_ms"],
        results["student_metrics"]["speed"]["mean_sample_time_ms"]
    ]
    
    bars = ax.bar(models, latencies, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel("Latency (ms/sample)", fontsize=12)
    ax.set_title("CPU Inference Latency", fontsize=14, fontweight='bold')
    
    for bar, lat in zip(bars, latencies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{lat:.1f} ms', ha='center', va='bottom', fontsize=11)
    
    # Add speedup annotation
    speedup = results["speedup"]["latency_speedup"]
    ax.annotate(f"{speedup:.0f}x faster",
               xy=(1, latencies[1]), xytext=(1.3, latencies[0]/2),
               fontsize=12, fontweight='bold',
               arrowprops=dict(arrowstyle='->', color='red'))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "speed_comparison.png"), dpi=150)
    plt.close()
    
    # 4. Combined summary plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Size
    axes[0].bar(models, sizes, color=colors, edgecolor='black')
    axes[0].set_title(f"Model Size\n({results['model_comparison']['size_compression']:.0f}x compression)",
                     fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Size (MB)")
    
    # Accuracy
    accuracies = [teacher_scores[0], student_scores[0]]
    axes[1].bar(models, accuracies, color=colors, edgecolor='black')
    axes[1].set_title(f"Accuracy\n({retention:.1f}% retention)",
                     fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.0)
    
    # Speed
    axes[2].bar(models, latencies, color=colors, edgecolor='black')
    axes[2].set_title(f"CPU Latency\n({speedup:.0f}x speedup)",
                     fontsize=12, fontweight='bold')
    axes[2].set_ylabel("Latency (ms)")
    
    plt.suptitle("Knowledge Distillation Results Summary", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "summary.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate distilled models")
    parser.add_argument("--teacher-path", type=str, required=True,
                       help="Path to teacher checkpoint")
    parser.add_argument("--student-path", type=str, required=True,
                       help="Path to student checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-subset", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--create-plots", action="store_true")
    
    args = parser.parse_args()
    
    results = full_evaluation(
        teacher_path=args.teacher_path,
        student_path=args.student_path,
        batch_size=args.batch_size,
        test_subset=args.test_subset,
        device=args.device
    )
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Create plots
    if args.create_plots:
        create_comparison_plots(results, os.path.join(args.output_dir, "plots"))
    
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()

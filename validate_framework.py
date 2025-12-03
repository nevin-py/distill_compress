#!/usr/bin/env python3
"""
Quick validation script for the comprehensive evaluation framework.
Tests all components with minimal data to ensure everything works.
"""

import os
import sys
import torch

# Suppress tokenizer warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def test_imports():
    """Test all required imports."""
    print("=" * 60)
    print("Testing Imports")
    print("=" * 60)
    
    try:
        from src.datasets.multi_dataset import (
            DatasetName, MultiDatasetLoader, DATASET_CONFIGS,
            get_binary_sentiment_datasets
        )
        print("✓ Datasets module")
        
        from src.models.baselines import (
            DistilBERTBaseline, TinyBERTStudent, MobileBERTStudent,
            BERTPKDStudent, SimpleMLPStudent, BASELINE_MODELS
        )
        print("✓ Baselines module")
        
        from src.models.student_kan import TinyKAN, TinyKANv2
        print("✓ KAN models")
        
        from src.models.teacher import BERTTeacher
        print("✓ Teacher model")
        
        from experiments.run_evaluation import (
            ExperimentConfig, ExperimentResult, DistillationTrainer,
            InferenceBenchmarker, run_single_experiment, aggregate_results,
            create_student_model, set_seed, get_teacher_accuracy
        )
        print("✓ Evaluation framework")
        
        from experiments.benchmark_inference import (
            ComprehensiveBenchmark, LatencyResult, ThroughputResult, MemoryResult
        )
        print("✓ Benchmark module")
        
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_loading():
    """Test dataset loading functionality."""
    print("\n" + "=" * 60)
    print("Testing Dataset Loading")
    print("=" * 60)
    
    from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader
    
    # Test each dataset with tiny samples
    datasets_to_test = [
        DatasetName.IMDB,
        DatasetName.SST2,
        DatasetName.ROTTEN_TOMATOES
    ]
    
    loader = MultiDatasetLoader(
        datasets=datasets_to_test,
        max_length=128,
        batch_size=4,
        train_subset=50,
        test_subset=25,
        num_workers=0
    )
    
    for ds_name in datasets_to_test:
        try:
            data = loader.load_dataset(ds_name)
            train_size = len(data['train'].dataset)
            test_size = len(data['test'].dataset)
            print(f"✓ {ds_name.value}: {train_size} train, {test_size} test")
        except Exception as e:
            print(f"✗ {ds_name.value}: {e}")
            return False
    
    return True


def test_model_creation():
    """Test model creation for all types."""
    print("\n" + "=" * 60)
    print("Testing Model Creation")
    print("=" * 60)
    
    from experiments.run_evaluation import create_student_model
    from src.models.teacher import BERTTeacher
    from src.models.baselines import BASELINE_MODELS
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test teacher
    try:
        teacher = BERTTeacher().to(device)
        teacher_params = sum(p.numel() for p in teacher.parameters())
        print(f"✓ BERTTeacher: {teacher_params:,} params")
    except Exception as e:
        print(f"✗ BERTTeacher: {e}")
        return False
    
    # Test student models
    models_to_test = ['kan', 'kan-v2', 'simple-mlp']
    
    for model_name in models_to_test:
        try:
            model = create_student_model(model_name, num_classes=2).to(device)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            compression = teacher_params / trainable
            print(f"✓ {model_name}: {trainable:,} trainable / {total:,} total params ({compression:.1f}x compression)")
        except Exception as e:
            print(f"✗ {model_name}: {e}")
            return False
    
    return True


def test_forward_pass():
    """Test model forward passes."""
    print("\n" + "=" * 60)
    print("Testing Forward Passes")
    print("=" * 60)
    
    from experiments.run_evaluation import create_student_model
    from src.models.teacher import BERTTeacher
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy input
    batch_size = 2
    seq_length = 128
    input_ids = torch.randint(0, 30000, (batch_size, seq_length), device=device)
    attention_mask = torch.ones(batch_size, seq_length, dtype=torch.long, device=device)
    
    # Test teacher
    try:
        teacher = BERTTeacher().to(device)
        teacher.eval()
        with torch.no_grad():
            out = teacher(input_ids, attention_mask, return_hidden_states=True)
        if isinstance(out, dict):
            print(f"✓ Teacher forward: logits shape {out['logits'].shape}")
        else:
            print(f"✓ Teacher forward: shape {out[0].shape}")
    except Exception as e:
        print(f"✗ Teacher forward: {e}")
        return False
    
    # Test student models
    for model_name in ['kan', 'simple-mlp']:
        try:
            model = create_student_model(model_name, num_classes=2).to(device)
            model.eval()
            with torch.no_grad():
                out = model(input_ids, attention_mask)
            if isinstance(out, tuple):
                print(f"✓ {model_name} forward: logits shape {out[0].shape}")
            else:
                print(f"✓ {model_name} forward: shape {out.shape}")
        except Exception as e:
            print(f"✗ {model_name} forward: {e}")
            return False
    
    return True


def test_inference_benchmark():
    """Test inference benchmarking."""
    print("\n" + "=" * 60)
    print("Testing Inference Benchmark")
    print("=" * 60)
    
    from experiments.run_evaluation import create_student_model, InferenceBenchmarker
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        model = create_student_model('kan', num_classes=2).to(device)
        benchmarker = InferenceBenchmarker(model, device)
        result = benchmarker.benchmark(batch_size=1, seq_length=128, num_warmup=3, num_runs=10)
        
        print(f"✓ Benchmark results:")
        print(f"  Latency: {result.latency_mean_ms:.2f} ± {result.latency_std_ms:.2f} ms")
        print(f"  Throughput: {result.throughput_samples_per_sec:.1f} samples/sec")
        print(f"  Peak memory: {result.peak_memory_mb:.1f} MB")
        return True
    except Exception as e:
        print(f"✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mini_training():
    """Test a mini training run."""
    print("\n" + "=" * 60)
    print("Testing Mini Training Run")
    print("=" * 60)
    
    from src.datasets.multi_dataset import DatasetName, MultiDatasetLoader
    from experiments.run_evaluation import (
        ExperimentConfig, DistillationTrainer, set_seed, create_student_model
    )
    from src.models.teacher import BERTTeacher
    from torch.utils.data import DataLoader
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(42)
    
    try:
        # Load tiny dataset
        loader = MultiDatasetLoader(
            datasets=[DatasetName.SST2],
            max_length=128,
            batch_size=4,
            train_subset=32,
            test_subset=16,
            num_workers=0
        )
        data = loader.load_dataset(DatasetName.SST2)
        
        # Create models
        teacher = BERTTeacher().to(device)
        teacher.eval()
        
        student = create_student_model('kan', num_classes=2).to(device)
        
        # Create trainer
        config = ExperimentConfig(
            model_name='kan',
            dataset_name='sst2',
            seed=42,
            epochs=1,
            batch_size=4,
            learning_rate=2e-4
        )
        
        trainer = DistillationTrainer(teacher, student, config, device)
        
        # Train for 1 epoch
        losses = trainer.train_epoch(data['train'])
        print(f"✓ Training epoch complete: loss={losses['total_loss']:.4f}")
        
        # Evaluate
        accuracy, loss = trainer.evaluate(data['test'])
        print(f"✓ Evaluation complete: accuracy={accuracy*100:.1f}%, loss={loss:.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all validation tests."""
    print("\n" + "#" * 60)
    print("# FRAMEWORK VALIDATION")
    print("#" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Dataset Loading", test_dataset_loading),
        ("Model Creation", test_model_creation),
        ("Forward Pass", test_forward_pass),
        ("Inference Benchmark", test_inference_benchmark),
        ("Mini Training", test_mini_training),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            result = test_fn()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All validations passed! Framework is ready.")
        print("\nTo run full experiments:")
        print("  python experiments/run_evaluation.py --help")
        return 0
    else:
        print("\n✗ Some validations failed. Please fix issues above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())

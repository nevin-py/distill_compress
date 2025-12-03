"""
Quick Start Script for Knowledge Distillation Demo
Trains a small model subset and launches the demo
"""

import os
import sys
import torch

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_dataloaders
from src.models.teacher import BERTTeacher, train_teacher
from src.models.student import TinyMLPStudent
from src.models.distillation import (
    LayerWiseDistillationLoss,
    DistillationTrainer,
    compute_model_comparison
)


def quick_train(
    train_samples: int = 2000,
    test_samples: int = 500,
    teacher_epochs: int = 2,
    student_epochs: int = 5,
    batch_size: int = 32
):
    """
    Quick training for demo purposes.
    
    Args:
        train_samples: Number of training samples
        test_samples: Number of test samples
        teacher_epochs: Number of teacher epochs
        student_epochs: Number of student epochs
        batch_size: Batch size
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs("checkpoints", exist_ok=True)
    
    # Load data
    print("\n" + "="*60)
    print("Loading data...")
    print("="*60)
    
    train_loader, test_loader = get_dataloaders(
        batch_size=batch_size,
        train_subset=train_samples,
        test_subset=test_samples,
        num_workers=0  # Use 0 for quick demo
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Train teacher
    print("\n" + "="*60)
    print("Training BERT Teacher...")
    print("="*60)
    
    teacher = BERTTeacher()
    
    train_teacher(
        model=teacher,
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=teacher_epochs,
        device=device,
        save_path="checkpoints/teacher_best.pt"
    )
    
    # Train student via distillation
    print("\n" + "="*60)
    print("Training Student via Knowledge Distillation...")
    print("="*60)
    
    student = TinyMLPStudent(use_pretrained_embeddings=True)
    
    # Show model comparison
    compute_model_comparison(teacher, student)
    
    loss_fn = LayerWiseDistillationLoss(
        temperature=4.0,
        alpha_ce=0.1,
        alpha_kd=0.4,
        alpha_layer=0.5
    )
    
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student,
        loss_fn=loss_fn,
        device=device
    )
    
    trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=student_epochs,
        save_dir="checkpoints"
    )
    
    # Final evaluation
    print("\n" + "="*60)
    print("Final Results")
    print("="*60)
    
    final_metrics = trainer.evaluate(test_loader)
    
    print(f"\nStudent Accuracy: {final_metrics['student_accuracy']:.4f}")
    print(f"Teacher Accuracy: {final_metrics['teacher_accuracy']:.4f}")
    print(f"Performance Retention: {final_metrics['performance_retention']:.1f}%")
    print(f"\nCompression Ratio: {teacher.get_model_size() / student.get_inference_model_size():.0f}x")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nTo launch the demo, run:")
    print("  python app.py")
    
    return teacher, student


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Quick start training")
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--teacher-epochs", type=int, default=2)
    parser.add_argument("--student-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--launch-demo", action="store_true",
                       help="Launch Gradio demo after training")
    
    args = parser.parse_args()
    
    teacher, student = quick_train(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        teacher_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        batch_size=args.batch_size
    )
    
    if args.launch_demo:
        print("\nLaunching Gradio demo...")
        from app import main as launch_demo
        launch_demo()

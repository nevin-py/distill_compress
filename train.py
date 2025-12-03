"""
Training Pipeline for Knowledge Distillation
Handles end-to-end training: teacher fine-tuning and student distillation
"""

import argparse
import os
import json
import torch
from datetime import datetime

from src.dataset import get_dataloaders
from src.models.teacher import BERTTeacher, train_teacher
from src.models.student import TinyMLPStudent
from src.models.distillation import (
    LayerWiseDistillationLoss, 
    DistillationTrainer,
    compute_model_comparison
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train distilled sentiment analysis model"
    )
    
    # Data arguments
    parser.add_argument("--train-subset", type=int, default=None,
                       help="Subset size for training data (None for full)")
    parser.add_argument("--test-subset", type=int, default=None,
                       help="Subset size for test data (None for full)")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--max-length", type=int, default=128,
                       help="Maximum sequence length")
    
    # Teacher arguments
    parser.add_argument("--skip-teacher-training", action="store_true",
                       help="Skip teacher training and load from checkpoint")
    parser.add_argument("--teacher-checkpoint", type=str, default=None,
                       help="Path to pre-trained teacher checkpoint")
    parser.add_argument("--teacher-epochs", type=int, default=3,
                       help="Number of epochs for teacher training")
    parser.add_argument("--teacher-lr", type=float, default=2e-5,
                       help="Learning rate for teacher")
    
    # Student arguments
    parser.add_argument("--student-hidden-dim", type=int, default=128,
                       help="Hidden dimension for student MLP")
    parser.add_argument("--student-epochs", type=int, default=10,
                       help="Number of epochs for student distillation")
    parser.add_argument("--student-lr", type=float, default=1e-3,
                       help="Learning rate for student")
    
    # Distillation arguments
    parser.add_argument("--temperature", type=float, default=4.0,
                       help="Temperature for knowledge distillation")
    parser.add_argument("--alpha-ce", type=float, default=0.1,
                       help="Weight for cross-entropy loss")
    parser.add_argument("--alpha-kd", type=float, default=0.4,
                       help="Weight for KD output loss")
    parser.add_argument("--alpha-layer", type=float, default=0.5,
                       help="Weight for layer-wise distillation")
    
    # Output arguments
    parser.add_argument("--output-dir", type=str, default="checkpoints",
                       help="Directory to save models and logs")
    parser.add_argument("--experiment-name", type=str, default=None,
                       help="Name for this experiment")
    
    # Hardware arguments
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cuda, cpu)")
    parser.add_argument("--num-workers", type=int, default=4,
                       help="Number of data loader workers")
    
    return parser.parse_args()


def get_device(device_arg: str) -> str:
    """Determine the device to use."""
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main():
    args = parse_args()
    
    # Setup
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Create experiment directory
    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"distillation_{timestamp}"
    
    exp_dir = os.path.join(args.output_dir, args.experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"\n{'='*60}")
    print("KNOWLEDGE DISTILLATION TRAINING PIPELINE")
    print(f"{'='*60}")
    print(f"Experiment: {args.experiment_name}")
    print(f"Output directory: {exp_dir}")
    
    # Load data
    print(f"\n{'='*60}")
    print("LOADING DATA")
    print(f"{'='*60}")
    
    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        max_length=args.max_length,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        num_workers=args.num_workers
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Initialize teacher
    print(f"\n{'='*60}")
    print("TEACHER MODEL")
    print(f"{'='*60}")
    
    teacher = BERTTeacher()
    
    if args.skip_teacher_training and args.teacher_checkpoint:
        print(f"Loading pre-trained teacher from {args.teacher_checkpoint}")
        teacher = BERTTeacher.load_model(args.teacher_checkpoint)
    elif args.teacher_checkpoint and os.path.exists(args.teacher_checkpoint):
        print(f"Loading pre-trained teacher from {args.teacher_checkpoint}")
        teacher = BERTTeacher.load_model(args.teacher_checkpoint)
    else:
        print("Training teacher model...")
        teacher_history = train_teacher(
            model=teacher,
            train_loader=train_loader,
            val_loader=test_loader,
            num_epochs=args.teacher_epochs,
            learning_rate=args.teacher_lr,
            device=device,
            save_path=os.path.join(exp_dir, "teacher_best.pt")
        )
        
        # Save teacher training history
        with open(os.path.join(exp_dir, "teacher_history.json"), "w") as f:
            json.dump(teacher_history, f, indent=2)
    
    teacher = teacher.to(device)
    
    # Initialize student
    print(f"\n{'='*60}")
    print("STUDENT MODEL")
    print(f"{'='*60}")
    
    student = TinyMLPStudent(
        hidden_dim=args.student_hidden_dim,
        use_pretrained_embeddings=True
    )
    
    # Model comparison
    compute_model_comparison(teacher, student)
    
    # Initialize distillation
    print(f"\n{'='*60}")
    print("KNOWLEDGE DISTILLATION")
    print(f"{'='*60}")
    
    loss_fn = LayerWiseDistillationLoss(
        temperature=args.temperature,
        alpha_ce=args.alpha_ce,
        alpha_kd=args.alpha_kd,
        alpha_layer=args.alpha_layer
    )
    
    print(f"Temperature: {args.temperature}")
    print(f"Loss weights - CE: {args.alpha_ce}, KD: {args.alpha_kd}, Layer: {args.alpha_layer}")
    
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student,
        loss_fn=loss_fn,
        learning_rate=args.student_lr,
        device=device
    )
    
    # Train student
    print(f"\nTraining student for {args.student_epochs} epochs...")
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=args.student_epochs,
        save_dir=exp_dir
    )
    
    # Save student training history
    with open(os.path.join(exp_dir, "student_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    # Final evaluation
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    final_metrics = trainer.evaluate(test_loader)
    
    print(f"Student Accuracy: {final_metrics['student_accuracy']:.4f}")
    print(f"Teacher Accuracy: {final_metrics['teacher_accuracy']:.4f}")
    print(f"Performance Retention: {final_metrics['performance_retention']:.1f}%")
    
    # Save final results
    results = {
        "student_accuracy": final_metrics["student_accuracy"],
        "teacher_accuracy": final_metrics["teacher_accuracy"],
        "performance_retention": final_metrics["performance_retention"],
        "student_params": student.get_inference_model_size(),
        "teacher_params": teacher.get_model_size(),
        "compression_ratio": teacher.get_model_size() / student.get_inference_model_size()
    }
    
    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Training complete! Results saved to {exp_dir}")
    
    return results


if __name__ == "__main__":
    main()

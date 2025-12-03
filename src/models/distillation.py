"""
Layer-Wise Knowledge Distillation
Novel contribution: Distillation from intermediate BERT layers, not just output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import os

from .teacher import BERTTeacher
from .student import TinyMLPStudent


class LayerWiseDistillationLoss(nn.Module):
    """
    Novel layer-wise distillation loss that matches:
    1. Output logits (soft targets via KL divergence)
    2. Intermediate layer representations (MSE loss)
    3. Hard label cross-entropy (optional)
    
    This enables the student to learn BERT's internal representations,
    not just its final predictions, leading to better knowledge transfer.
    """
    
    def __init__(
        self,
        temperature: float = 4.0,
        alpha_ce: float = 0.1,      # Weight for hard label loss
        alpha_kd: float = 0.4,      # Weight for output distillation
        alpha_layer: float = 0.5,   # Weight for layer-wise distillation
        layer_weights: Optional[List[float]] = None  # Per-layer weights
    ):
        """
        Args:
            temperature: Temperature for softening distributions
            alpha_ce: Weight for cross-entropy with hard labels
            alpha_kd: Weight for knowledge distillation (output matching)
            alpha_layer: Weight for intermediate layer matching
            layer_weights: Optional weights for each distillation layer
        """
        super().__init__()
        
        self.temperature = temperature
        self.alpha_ce = alpha_ce
        self.alpha_kd = alpha_kd
        self.alpha_layer = alpha_layer
        
        # Default: equal weight for all layers, or increasing (deeper = more important)
        self.layer_weights = layer_weights
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_hidden_states: List[torch.Tensor],
        teacher_hidden_states: List[torch.Tensor],
        labels: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined distillation loss.
        
        Args:
            student_logits: Student model output [batch_size, num_classes]
            teacher_logits: Teacher model output [batch_size, num_classes]
            student_hidden_states: Student intermediate representations
            teacher_hidden_states: Teacher intermediate representations
            labels: Ground truth labels [batch_size]
            
        Returns:
            Dictionary with total loss and individual loss components
        """
        losses = {}
        
        # 1. Hard label cross-entropy loss
        ce_loss = self.ce_loss(student_logits, labels)
        losses["ce_loss"] = ce_loss
        
        # 2. Soft target distillation loss (KL divergence)
        # Soften both distributions with temperature
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # KL divergence (scaled by T^2 as per Hinton et al.)
        kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean")
        kd_loss = kd_loss * (self.temperature ** 2)
        losses["kd_loss"] = kd_loss
        
        # 3. Layer-wise distillation loss (NOVEL CONTRIBUTION)
        # Match intermediate representations between student and teacher
        layer_loss = torch.tensor(0.0, device=student_logits.device)
        
        num_layers = min(len(student_hidden_states), len(teacher_hidden_states))
        
        # Set layer weights if not provided
        if self.layer_weights is None:
            # Increasing weights: deeper layers are more important
            weights = [(i + 1) / sum(range(1, num_layers + 1)) for i in range(num_layers)]
        else:
            weights = self.layer_weights[:num_layers]
            weights = [w / sum(weights) for w in weights]  # Normalize
        
        layer_losses = []
        for i in range(num_layers):
            # Normalize both representations for stable matching
            student_repr = F.normalize(student_hidden_states[i], p=2, dim=-1)
            teacher_repr = F.normalize(teacher_hidden_states[i], p=2, dim=-1)
            
            # MSE loss between normalized representations
            layer_mse = self.mse_loss(student_repr, teacher_repr)
            layer_losses.append(layer_mse * weights[i])
        
        layer_loss = sum(layer_losses)
        losses["layer_loss"] = layer_loss
        losses["layer_losses_individual"] = layer_losses
        
        # Combined loss
        total_loss = (
            self.alpha_ce * ce_loss +
            self.alpha_kd * kd_loss +
            self.alpha_layer * layer_loss
        )
        losses["total_loss"] = total_loss
        
        return losses


class DistillationTrainer:
    """
    Trainer for knowledge distillation from BERT teacher to MLP student.
    """
    
    def __init__(
        self,
        teacher: BERTTeacher,
        student: TinyMLPStudent,
        loss_fn: LayerWiseDistillationLoss,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        device: str = "cuda"
    ):
        """
        Args:
            teacher: Pre-trained BERT teacher model
            student: TinyMLP student model to train
            loss_fn: Layer-wise distillation loss
            learning_rate: Learning rate for student
            weight_decay: Weight decay for regularization
            device: Device to train on
        """
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.loss_fn = loss_fn
        self.device = device
        
        # Freeze teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        # Optimizer for student
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = None
    
    def set_scheduler(self, num_training_steps: int, warmup_steps: int = 0):
        """Set up learning rate scheduler with optional warmup."""
        from torch.optim.lr_scheduler import OneCycleLR
        
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.optimizer.param_groups[0]["lr"],
            total_steps=num_training_steps,
            pct_start=warmup_steps / num_training_steps if warmup_steps > 0 else 0.1
        )
    
    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary with average losses
        """
        self.student.train()
        
        total_losses = {
            "total_loss": 0.0,
            "ce_loss": 0.0,
            "kd_loss": 0.0,
            "layer_loss": 0.0
        }
        num_batches = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Get teacher outputs (no gradient)
            with torch.no_grad():
                teacher_outputs = self.teacher(
                    input_ids, attention_mask, return_hidden_states=True
                )
            
            # Get student outputs
            student_outputs = self.student(
                input_ids, attention_mask, return_projected_states=True
            )
            
            # Compute distillation loss
            losses = self.loss_fn(
                student_logits=student_outputs["logits"],
                teacher_logits=teacher_outputs["logits"],
                student_hidden_states=student_outputs["projected_states"],
                teacher_hidden_states=teacher_outputs["hidden_states"],
                labels=labels
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            losses["total_loss"].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            # Track losses
            for key in total_losses:
                total_losses[key] += losses[key].item()
            num_batches += 1
            
            # Track accuracy
            _, predicted = torch.max(student_outputs["logits"], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                "loss": losses["total_loss"].item(),
                "acc": correct / total
            })
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        avg_losses["accuracy"] = correct / total
        
        return avg_losses
    
    @torch.no_grad()
    def evaluate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """
        Evaluate student model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.student.eval()
        
        total_losses = {
            "total_loss": 0.0,
            "ce_loss": 0.0,
            "kd_loss": 0.0,
            "layer_loss": 0.0
        }
        num_batches = 0
        correct = 0
        total = 0
        
        # Also track teacher accuracy for comparison
        teacher_correct = 0
        
        for batch in tqdm(val_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Get teacher outputs
            teacher_outputs = self.teacher(
                input_ids, attention_mask, return_hidden_states=True
            )
            
            # Get student outputs
            student_outputs = self.student(
                input_ids, attention_mask, return_projected_states=True
            )
            
            # Compute losses
            losses = self.loss_fn(
                student_logits=student_outputs["logits"],
                teacher_logits=teacher_outputs["logits"],
                student_hidden_states=student_outputs["projected_states"],
                teacher_hidden_states=teacher_outputs["hidden_states"],
                labels=labels
            )
            
            for key in total_losses:
                total_losses[key] += losses[key].item()
            num_batches += 1
            
            # Student accuracy
            _, predicted = torch.max(student_outputs["logits"], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Teacher accuracy
            _, teacher_pred = torch.max(teacher_outputs["logits"], 1)
            teacher_correct += (teacher_pred == labels).sum().item()
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        avg_losses["student_accuracy"] = correct / total
        avg_losses["teacher_accuracy"] = teacher_correct / total
        avg_losses["performance_retention"] = (correct / total) / (teacher_correct / total) * 100
        
        return avg_losses
    
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        num_epochs: int = 10,
        save_dir: str = "checkpoints",
        early_stopping_patience: int = 3
    ) -> Dict[str, List[float]]:
        """
        Full training loop with validation and early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            save_dir: Directory to save checkpoints
            early_stopping_patience: Patience for early stopping
            
        Returns:
            Training history
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Set up scheduler
        num_training_steps = len(train_loader) * num_epochs
        self.set_scheduler(num_training_steps, warmup_steps=len(train_loader))
        
        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_teacher_acc": [],
            "performance_retention": []
        }
        
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*60}")
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Evaluate
            val_metrics = self.evaluate(val_loader)
            
            # Log
            print(f"\nTrain - Loss: {train_metrics['total_loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}")
            print(f"Val - Loss: {val_metrics['total_loss']:.4f}, "
                  f"Student Acc: {val_metrics['student_accuracy']:.4f}, "
                  f"Teacher Acc: {val_metrics['teacher_accuracy']:.4f}")
            print(f"Performance Retention: {val_metrics['performance_retention']:.1f}%")
            
            # Update history
            history["train_loss"].append(train_metrics["total_loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["total_loss"])
            history["val_acc"].append(val_metrics["student_accuracy"])
            history["val_teacher_acc"].append(val_metrics["teacher_accuracy"])
            history["performance_retention"].append(val_metrics["performance_retention"])
            
            # Save best model
            if val_metrics["student_accuracy"] > best_val_acc:
                best_val_acc = val_metrics["student_accuracy"]
                patience_counter = 0
                
                self.student.save_model(
                    os.path.join(save_dir, "best_student.pt"),
                    inference_only=False
                )
                print(f"✓ New best model saved! (Acc: {best_val_acc:.4f})")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break
        
        # Save final model (inference-only version)
        self.student.save_model(
            os.path.join(save_dir, "final_student_inference.pt"),
            inference_only=True
        )
        
        return history


def compute_model_comparison(teacher: BERTTeacher, student: TinyMLPStudent) -> Dict:
    """
    Compute and display model size comparison.
    """
    teacher_params = teacher.get_model_size()
    teacher_size = teacher.get_model_size_mb()
    
    student_params = student.get_inference_model_size()
    student_size = student.get_inference_model_size_mb()
    
    comparison = {
        "teacher_params": teacher_params,
        "teacher_size_mb": teacher_size,
        "student_params": student_params,
        "student_size_mb": student_size,
        "param_compression": teacher_params / student_params,
        "size_compression": teacher_size / student_size
    }
    
    print("\n" + "="*60)
    print("MODEL SIZE COMPARISON")
    print("="*60)
    print(f"Teacher (BERT-base):")
    print(f"  Parameters: {teacher_params:,}")
    print(f"  Size: {teacher_size:.2f} MB")
    print(f"\nStudent (TinyMLP):")
    print(f"  Parameters: {student_params:,}")
    print(f"  Size: {student_size:.2f} MB")
    print(f"\nCompression:")
    print(f"  Parameter reduction: {comparison['param_compression']:.1f}x")
    print(f"  Size reduction: {comparison['size_compression']:.1f}x")
    print("="*60)
    
    return comparison


if __name__ == "__main__":
    # Test distillation components
    print("Testing Layer-Wise Distillation Components...")
    
    # Create models
    teacher = BERTTeacher()
    student = TinyMLPStudent(use_pretrained_embeddings=False)
    
    # Model comparison
    compute_model_comparison(teacher, student)
    
    # Test loss computation
    loss_fn = LayerWiseDistillationLoss()
    
    batch_size = 4
    seq_length = 128
    
    input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    labels = torch.randint(0, 2, (batch_size,))
    
    # Forward pass
    with torch.no_grad():
        teacher_outputs = teacher(input_ids, attention_mask, return_hidden_states=True)
    
    student_outputs = student(input_ids, attention_mask, return_projected_states=True)
    
    # Compute loss
    losses = loss_fn(
        student_logits=student_outputs["logits"],
        teacher_logits=teacher_outputs["logits"],
        student_hidden_states=student_outputs["projected_states"],
        teacher_hidden_states=teacher_outputs["hidden_states"],
        labels=labels
    )
    
    print("\nLoss Components:")
    print(f"  CE Loss: {losses['ce_loss'].item():.4f}")
    print(f"  KD Loss: {losses['kd_loss'].item():.4f}")
    print(f"  Layer Loss: {losses['layer_loss'].item():.4f}")
    print(f"  Total Loss: {losses['total_loss'].item():.4f}")

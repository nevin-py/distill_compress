#!/usr/bin/env python3
"""
Full IMDB Training Script with Optimal Settings
Trains on all 25k samples with gradient accumulation for effective larger batch sizes
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_dataloaders, SentimentDataset
from src.models.teacher import BERTTeacher
from src.models.student import TinyMLPStudent
from src.models.distillation import LayerWiseDistillationLoss


def train_teacher_optimized(
    teacher: BERTTeacher,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    lr: float = 2e-5,
    accumulation_steps: int = 4,
    device: str = 'cuda',
    checkpoint_dir: str = 'checkpoints'
):
    """Train teacher with gradient accumulation and mixed precision."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    teacher = teacher.to(device)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda')
    
    # Learning rate scheduler with warmup
    total_steps = len(train_loader) * epochs // accumulation_steps
    warmup_steps = total_steps // 10
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.1, 1 - (step - warmup_steps) / (total_steps - warmup_steps))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    best_val_acc = 0.0
    effective_batch_size = train_loader.batch_size * accumulation_steps
    print(f"\nEffective batch size: {effective_batch_size} (batch={train_loader.batch_size} x accum={accumulation_steps})")
    
    for epoch in range(epochs):
        teacher.train()
        total_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Teacher Epoch {epoch+1}/{epochs}")
        for i, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            with autocast('cuda'):
                outputs = teacher(input_ids, attention_mask)
                loss = criterion(outputs['logits'], labels) / accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            
            total_loss += loss.item() * accumulation_steps
            preds = outputs['logits'].argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{total_loss/(i+1):.4f}',
                'acc': f'{correct/total:.3f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })
        
        train_acc = correct / total
        
        # Validation
        teacher.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                with autocast('cuda'):
                    outputs = teacher(input_ids, attention_mask)
                    loss = criterion(outputs['logits'], labels)
                
                val_loss += loss.item()
                preds = outputs['logits'].argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total
        print(f"\nEpoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            teacher.save_model(os.path.join(checkpoint_dir, 'teacher_best.pt'))
            print(f"  ✓ New best model saved! (Val Acc: {val_acc:.4f})")
    
    return best_val_acc


def train_student_optimized(
    student: TinyMLPStudent,
    teacher: BERTTeacher,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 1e-3,
    accumulation_steps: int = 4,
    device: str = 'cuda',
    checkpoint_dir: str = 'checkpoints',
    # Distillation hyperparameters
    alpha_ce: float = 0.3,
    alpha_kd: float = 0.4,
    alpha_layer: float = 0.3,
    temperature: float = 4.0
):
    """Train student with layer-wise distillation, gradient accumulation, and mixed precision."""
    
    student = student.to(device)
    teacher = teacher.to(device)
    teacher.eval()
    
    # Freeze teacher
    for param in teacher.parameters():
        param.requires_grad = False
    
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    distill_loss = LayerWiseDistillationLoss(
        alpha_ce=alpha_ce,
        alpha_kd=alpha_kd, 
        alpha_layer=alpha_layer,
        temperature=temperature
    )
    scaler = GradScaler('cuda')
    
    # Cosine annealing scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * epochs // accumulation_steps
    )
    
    best_val_acc = 0.0
    effective_batch_size = train_loader.batch_size * accumulation_steps
    print(f"\nEffective batch size: {effective_batch_size}")
    print(f"Distillation weights: CE={alpha_ce}, KD={alpha_kd}, Layer={alpha_layer}, T={temperature}")
    
    for epoch in range(epochs):
        student.train()
        total_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Student Epoch {epoch+1}/{epochs}")
        for i, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            with autocast('cuda'):
                # Get teacher outputs (no grad)
                with torch.no_grad():
                    teacher_outputs = teacher(input_ids, attention_mask)
                
                # Get student outputs
                student_outputs = student(input_ids, attention_mask)
                
                # Compute distillation loss
                loss_dict = distill_loss(
                    student_logits=student_outputs['logits'],
                    teacher_logits=teacher_outputs['logits'],
                    labels=labels,
                    student_hidden_states=student_outputs.get('intermediate_states', []),
                    teacher_hidden_states=teacher_outputs.get('intermediate_states', [])
                )
                loss = loss_dict['total_loss'] / accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            
            total_loss += loss.item() * accumulation_steps
            preds = student_outputs['logits'].argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{total_loss/(i+1):.4f}',
                'acc': f'{correct/total:.3f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })
        
        train_acc = correct / total
        
        # Validation
        student.eval()
        val_correct = 0
        val_total = 0
        teacher_correct = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                with autocast('cuda'):
                    student_outputs = student(input_ids, attention_mask)
                    teacher_outputs = teacher(input_ids, attention_mask)
                
                student_preds = student_outputs['logits'].argmax(dim=-1)
                teacher_preds = teacher_outputs['logits'].argmax(dim=-1)
                
                val_correct += (student_preds == labels).sum().item()
                teacher_correct += (teacher_preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total
        teacher_acc = teacher_correct / val_total
        retention = (val_acc / teacher_acc * 100) if teacher_acc > 0 else 0
        
        print(f"\nEpoch {epoch+1}: Train={train_acc:.4f}, Val={val_acc:.4f}, Teacher={teacher_acc:.4f}, Retention={retention:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            student.save_model(os.path.join(checkpoint_dir, 'best_student.pt'))
            print(f"  ✓ New best model saved! (Val Acc: {val_acc:.4f}, Retention: {retention:.1f}%)")
    
    return best_val_acc, teacher_acc


def main():
    parser = argparse.ArgumentParser(description='Train on full IMDB dataset')
    parser.add_argument('--teacher-epochs', type=int, default=3, help='Teacher training epochs')
    parser.add_argument('--student-epochs', type=int, default=10, help='Student training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size per GPU')
    parser.add_argument('--accumulation-steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--teacher-lr', type=float, default=2e-5, help='Teacher learning rate')
    parser.add_argument('--student-lr', type=float, default=5e-4, help='Student learning rate')
    parser.add_argument('--skip-teacher', action='store_true', help='Skip teacher training, load existing')
    parser.add_argument('--alpha-ce', type=float, default=0.3, help='CE loss weight')
    parser.add_argument('--alpha-kd', type=float, default=0.4, help='KD loss weight')
    parser.add_argument('--alpha-layer', type=float, default=0.3, help='Layer-wise loss weight')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load full dataset
    print("\n" + "="*60)
    print("Loading FULL IMDB dataset (25k train, 25k test)...")
    print("="*60)
    
    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size,
        max_length=128,
        train_subset=None,  # Full dataset
        test_subset=None,   # Full dataset
        num_workers=4
    )
    
    print(f"Train batches: {len(train_loader)} ({len(train_loader) * args.batch_size} samples)")
    print(f"Val batches: {len(val_loader)} ({len(val_loader) * args.batch_size} samples)")
    
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Train or load teacher
    teacher = BERTTeacher()
    teacher_path = os.path.join(checkpoint_dir, 'teacher_best.pt')
    
    if args.skip_teacher and os.path.exists(teacher_path):
        print("\n" + "="*60)
        print("Loading existing teacher model...")
        print("="*60)
        teacher = BERTTeacher.load_model(teacher_path)
    else:
        print("\n" + "="*60)
        print("Training BERT Teacher...")
        print("="*60)
        
        start_time = time.time()
        best_teacher_acc = train_teacher_optimized(
            teacher=teacher,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.teacher_epochs,
            lr=args.teacher_lr,
            accumulation_steps=args.accumulation_steps,
            device=device,
            checkpoint_dir=checkpoint_dir
        )
        teacher_time = time.time() - start_time
        print(f"\nTeacher training completed in {teacher_time/60:.1f} minutes")
        print(f"Best teacher accuracy: {best_teacher_acc:.4f}")
        
        # Reload best teacher
        teacher = BERTTeacher.load_model(teacher_path)
    
    teacher = teacher.to(device)
    teacher.eval()
    
    # Train student
    print("\n" + "="*60)
    print("Training Student via Knowledge Distillation...")
    print("="*60)
    
    student = TinyMLPStudent(use_pretrained_embeddings=True)
    
    # Print model sizes
    teacher_params = teacher.get_model_size()
    student_params = student.get_model_size()
    print(f"\nTeacher params: {teacher_params:,} ({teacher.get_model_size_mb():.1f} MB)")
    print(f"Student params: {student_params:,} ({student.get_model_size_mb():.1f} MB)")
    print(f"Compression: {teacher_params/student_params:.1f}x")
    
    start_time = time.time()
    best_student_acc, final_teacher_acc = train_student_optimized(
        student=student,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.student_epochs,
        lr=args.student_lr,
        accumulation_steps=args.accumulation_steps,
        device=device,
        checkpoint_dir=checkpoint_dir,
        alpha_ce=args.alpha_ce,
        alpha_kd=args.alpha_kd,
        alpha_layer=args.alpha_layer,
        temperature=args.temperature
    )
    student_time = time.time() - start_time
    
    # Final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE - FINAL RESULTS")
    print("="*60)
    print(f"Teacher Val Accuracy: {final_teacher_acc:.4f} ({final_teacher_acc*100:.1f}%)")
    print(f"Student Val Accuracy: {best_student_acc:.4f} ({best_student_acc*100:.1f}%)")
    print(f"Performance Retention: {best_student_acc/final_teacher_acc*100:.1f}%")
    print(f"Compression Ratio: {teacher_params/student_params:.1f}x")
    print(f"Student training time: {student_time/60:.1f} minutes")
    print("="*60)


if __name__ == '__main__':
    main()

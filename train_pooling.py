#!/usr/bin/env python3
"""
Quick experiment: Train TinyMLP with Attention Pooling
Compare with original MLP results (79.16% / 88.9% retention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import argparse

from src.dataset import get_dataloaders
from src.models.teacher import BERTTeacher
from src.models.student_pooling import TinyMLPWithPooling
from src.models.distillation import LayerWiseDistillationLoss


def train_epoch(student, teacher, train_loader, optimizer, criterion, scaler, device, accumulation_steps=8):
    student.train()
    teacher.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    optimizer.zero_grad()
    pbar = tqdm(train_loader, desc="Training")
    
    for batch_idx, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        with autocast('cuda'):
            # Teacher forward (no grad)
            with torch.no_grad():
                teacher_out = teacher(input_ids, attention_mask, return_hidden_states=True)
            
            # Student forward
            student_out = student(
                input_ids, attention_mask,
                return_projected_states=True
            )
            
            # Compute loss
            loss_dict = criterion(
                student_logits=student_out["logits"],
                teacher_logits=teacher_out["logits"],
                labels=labels,
                student_hidden_states=student_out["projected_states"],
                teacher_hidden_states=teacher_out["hidden_states"]
            )
            loss = loss_dict["total_loss"] / accumulation_steps
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss_dict["total_loss"].item()
        preds = student_out["logits"].argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({
            "loss": f"{total_loss/(batch_idx+1):.4f}",
            "acc": f"{correct/total:.3f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
        })
    
    return total_loss / len(train_loader), correct / total


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    
    for batch in tqdm(data_loader, desc="Validating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        outputs = model(input_ids, attention_mask)
        preds = outputs["logits"].argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading IMDB dataset...")
    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size,
        max_length=256
    )
    print(f"Train: {len(train_loader.dataset)} samples")
    print(f"Val: {len(val_loader.dataset)} samples")
    
    # Load teacher
    print("\nLoading teacher model...")
    teacher = BERTTeacher()
    teacher.load_state_dict(torch.load("checkpoints/teacher_best.pt", map_location=device)["state_dict"])
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    
    # Get teacher accuracy
    teacher_acc = evaluate(teacher, val_loader, device)
    print(f"Teacher validation accuracy: {teacher_acc*100:.2f}%")
    
    # Create student with attention pooling
    print("\nCreating TinyMLP with Attention Pooling...")
    student = TinyMLPWithPooling(
        hidden_dim=args.hidden_dim,
        pooling_modes=("mean", "attention"),
        use_pretrained_embeddings=True
    )
    student.to(device)
    
    # Model stats
    print(f"\nModel sizes:")
    print(f"  Teacher: {sum(p.numel() for p in teacher.parameters()):,} params")
    print(f"  Student: {student.get_model_size():,} params")
    print(f"  Compression: {sum(p.numel() for p in teacher.parameters()) / student.get_inference_model_size():.1f}x")
    
    # Loss and optimizer
    criterion = LayerWiseDistillationLoss(
        alpha_ce=0.3,
        alpha_kd=0.5,
        alpha_layer=0.2,
        temperature=4.0
    )
    
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    scaler = GradScaler()
    
    # Training loop
    best_acc = 0
    best_retention = 0
    
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"Target: Beat 79.16% (88.9% retention)\n")
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            student, teacher, train_loader, optimizer, criterion, 
            scaler, device, args.accumulation_steps
        )
        scheduler.step()
        
        val_acc = evaluate(student, val_loader, device)
        retention = (val_acc / teacher_acc) * 100
        
        print(f"\nEpoch {epoch+1}/{args.epochs}:")
        print(f"  Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Acc: {val_acc*100:.2f}%")
        print(f"  Retention: {retention:.1f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_retention = retention
            torch.save({
                "state_dict": student.state_dict(),
                "val_acc": val_acc,
                "retention": retention
            }, "checkpoints/student_pooling_best.pt")
            print(f"  ✓ New best!")
    
    # Final comparison
    print("\n" + "="*50)
    print("RESULTS COMPARISON")
    print("="*50)
    print(f"Original MLP:        79.16% val acc, 88.9% retention")
    print(f"MLP + Attn Pooling:  {best_acc*100:.2f}% val acc, {best_retention:.1f}% retention")
    
    if best_acc > 0.7916:
        print(f"\n✓ IMPROVEMENT: +{(best_acc - 0.7916)*100:.2f}% accuracy")
    else:
        print(f"\n✗ No improvement: {(best_acc - 0.7916)*100:.2f}% difference")


if __name__ == "__main__":
    main()

"""
Training script for KAN-based student model.
Target: 100x+ compression with 95%+ retention.
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from datasets import load_dataset
from transformers import BertTokenizer
from tqdm import tqdm
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models.teacher import BERTTeacher
from src.models.student_kan import TinyKAN, TinyKANv2


def parse_args():
    parser = argparse.ArgumentParser(description='Train KAN student model')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--accumulation-steps', type=int, default=4, help='Gradient accumulation')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--hidden-dim', type=int, default=64, help='Hidden dimension')
    parser.add_argument('--num-basis', type=int, default=5, help='Number of basis functions')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of KAN layers')
    parser.add_argument('--model', type=str, default='v1', choices=['v1', 'v2'], help='KAN version')
    parser.add_argument('--temperature', type=float, default=4.0, help='Distillation temperature')
    parser.add_argument('--alpha-ce', type=float, default=0.3, help='CE loss weight')
    parser.add_argument('--alpha-kd', type=float, default=0.5, help='KD loss weight')
    parser.add_argument('--alpha-layer', type=float, default=0.2, help='Layer loss weight')
    return parser.parse_args()


class IMDBDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
        
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item
    
    def __len__(self):
        return len(self.labels)


def distillation_loss(student_logits, teacher_logits, labels, temperature, alpha_ce, alpha_kd):
    """Combined cross-entropy and KL divergence loss."""
    # Hard label loss
    ce_loss = F.cross_entropy(student_logits, labels)
    
    # Soft label loss (KL divergence)
    student_soft = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_soft = F.softmax(teacher_logits / temperature, dim=-1)
    kd_loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean') * (temperature ** 2)
    
    return alpha_ce * ce_loss + alpha_kd * kd_loss, ce_loss.item(), kd_loss.item()


def layer_alignment_loss(student_hidden, teacher_hidden):
    """MSE loss between student and teacher hidden representations."""
    return F.mse_loss(student_hidden, teacher_hidden)


def validate(model, dataloader, device):
    """Validate model accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            with autocast(dtype=torch.float16):
                output = model(input_ids, attention_mask)
                # Handle both tensor and tuple/dict outputs
                if isinstance(output, (tuple, list)):
                    logits = output[0]
                elif isinstance(output, dict):
                    logits = output['logits'] if 'logits' in output else output
                else:
                    logits = output
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return correct / total


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading IMDB dataset...")
    dataset = load_dataset('imdb')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    def tokenize(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=256)
    
    train_tokenized = dataset['train'].map(tokenize, batched=True, batch_size=1000)
    test_tokenized = dataset['test'].map(tokenize, batched=True, batch_size=1000)
    
    train_encodings = {
        'input_ids': train_tokenized['input_ids'],
        'attention_mask': train_tokenized['attention_mask']
    }
    test_encodings = {
        'input_ids': test_tokenized['input_ids'],
        'attention_mask': test_tokenized['attention_mask']
    }
    
    train_dataset = IMDBDataset(
        {k: torch.tensor(v) for k, v in train_encodings.items()},
        torch.tensor(dataset['train']['label'])
    )
    test_dataset = IMDBDataset(
        {k: torch.tensor(v) for k, v in test_encodings.items()},
        torch.tensor(dataset['test']['label'])
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=2)
    
    print(f"Train: {len(train_dataset)} samples")
    print(f"Test: {len(test_dataset)} samples")
    
    # Load teacher
    print("\nLoading teacher model...")
    teacher = BERTTeacher().to(device)
    checkpoint = torch.load('checkpoints/teacher_best.pt', map_location=device)
    teacher.load_state_dict(checkpoint['state_dict'])
    teacher.eval()
    
    # Validate teacher
    print("Validating teacher...")
    teacher_acc = validate(teacher, test_loader, device)
    print(f"Teacher accuracy: {teacher_acc*100:.2f}%")
    
    # Create KAN student
    print(f"\nCreating KAN student (version {args.model})...")
    if args.model == 'v1':
        student = TinyKAN(
            hidden_dim=args.hidden_dim,
            num_basis=args.num_basis,
            num_layers=args.num_layers
        ).to(device)
    else:
        student = TinyKANv2(
            hidden_dim=args.hidden_dim,
            num_basis=args.num_basis,
            num_layers=args.num_layers
        ).to(device)
    
    trainable_params = student.count_trainable_parameters()
    teacher_params = sum(p.numel() for p in teacher.parameters())
    compression = teacher_params / trainable_params
    
    print(f"Student trainable params: {trainable_params:,}")
    print(f"Compression ratio: {compression:.1f}x")
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, student.parameters()),
        lr=args.lr,
        weight_decay=0.01
    )
    
    total_steps = len(train_loader) * args.epochs // args.accumulation_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
    scaler = GradScaler()
    
    # Training loop
    best_acc = 0
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Effective batch size: {args.batch_size * args.accumulation_steps}")
    
    for epoch in range(args.epochs):
        student.train()
        total_loss = 0
        total_ce = 0
        total_kd = 0
        total_layer = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        optimizer.zero_grad()
        
        for step, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            with autocast(dtype=torch.float16):
                # Teacher forward (no grad)
                with torch.no_grad():
                    teacher_out = teacher(input_ids, attention_mask, return_hidden_states=True)
                    # Handle dict or tuple output
                    if isinstance(teacher_out, dict):
                        teacher_logits = teacher_out['logits']
                        # Get hidden states - teacher returns list of [batch, hidden] per layer
                        hs = teacher_out.get('hidden_states')
                        if hs is not None:
                            if isinstance(hs, (list, tuple)):
                                # Use last distillation layer's hidden state
                                teacher_hidden = hs[-1]  # Already [batch, hidden_size]
                            else:
                                teacher_hidden = hs
                        else:
                            teacher_hidden = None
                    elif isinstance(teacher_out, (tuple, list)):
                        teacher_logits = teacher_out[0]
                        teacher_hidden = teacher_out[1] if len(teacher_out) > 1 else None
                        if isinstance(teacher_hidden, (list, tuple)):
                            teacher_hidden = teacher_hidden[-1]
                    else:
                        teacher_logits = teacher_out
                        teacher_hidden = None
                
                # Student forward
                student_logits, student_hidden, _ = student(
                    input_ids, attention_mask, return_hidden_states=True
                )
                
                # Losses
                dist_loss, ce, kd = distillation_loss(
                    student_logits, teacher_logits, labels,
                    args.temperature, args.alpha_ce, args.alpha_kd
                )
                
                if teacher_hidden is not None:
                    layer_loss = layer_alignment_loss(student_hidden, teacher_hidden)
                    loss = dist_loss + args.alpha_layer * layer_loss
                else:
                    layer_loss = torch.tensor(0.0)
                    loss = dist_loss
                    
                loss = loss / args.accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (step + 1) % args.accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * args.accumulation_steps
            total_ce += ce
            total_kd += kd
            total_layer += layer_loss.item()
            
            pbar.set_postfix({
                'loss': f'{total_loss/(step+1):.4f}',
                'ce': f'{total_ce/(step+1):.4f}',
                'kd': f'{total_kd/(step+1):.4f}'
            })
        
        # Validation
        val_acc = validate(student, test_loader, device)
        retention = (val_acc / teacher_acc) * 100
        
        print(f"\nEpoch {epoch+1}: Val Acc = {val_acc*100:.2f}%, Retention = {retention:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'state_dict': student.state_dict(),
                'accuracy': val_acc,
                'retention': retention,
                'compression': compression,
                'config': {
                    'model': args.model,
                    'hidden_dim': args.hidden_dim,
                    'num_basis': args.num_basis,
                    'num_layers': args.num_layers
                }
            }, 'checkpoints/kan_student_best.pt')
            print(f"  → New best! Saved checkpoint.")
    
    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Teacher accuracy: {teacher_acc*100:.2f}%")
    print(f"Best student accuracy: {best_acc*100:.2f}%")
    print(f"Best retention: {(best_acc/teacher_acc)*100:.2f}%")
    print(f"Compression: {compression:.1f}x")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 60)


if __name__ == '__main__':
    main()

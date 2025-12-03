"""
Custom Dataset Module for Sentiment Analysis
Loads and preprocesses data for both teacher and student models
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
from typing import Dict, List, Tuple, Optional
import numpy as np


class SentimentDataset(Dataset):
    """
    Custom dataset for sentiment analysis that provides:
    - Tokenized inputs for BERT teacher
    - Embeddings/features for MLP student
    """
    
    def __init__(
        self,
        split: str = "train",
        max_length: int = 128,
        tokenizer_name: str = "bert-base-uncased",
        subset_size: Optional[int] = None
    ):
        """
        Args:
            split: 'train' or 'test'
            max_length: Maximum sequence length for tokenization
            tokenizer_name: Name of the tokenizer to use
            subset_size: Optional limit on dataset size (for faster experiments)
        """
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Load IMDB dataset
        dataset = load_dataset("imdb", split=split)
        
        # Shuffle dataset to ensure balanced class distribution
        dataset = dataset.shuffle(seed=42)
        
        if subset_size is not None:
            dataset = dataset.select(range(min(subset_size, len(dataset))))
        
        self.texts = list(dataset["text"])
        self.labels = list(dataset["label"])
        
        # Pre-tokenize all texts
        self.encodings = self.tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


class DistillationDataset(Dataset):
    """
    Dataset that stores pre-computed teacher outputs for efficient distillation.
    This avoids re-computing teacher outputs during student training.
    """
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        teacher_logits: torch.Tensor,
        teacher_hidden_states: List[torch.Tensor],
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 128
    ):
        """
        Args:
            texts: Raw text inputs
            labels: Ground truth labels
            teacher_logits: Pre-computed teacher output logits
            teacher_hidden_states: Pre-computed teacher intermediate representations
            tokenizer_name: Tokenizer for encoding texts
            max_length: Max sequence length
        """
        self.texts = texts
        self.labels = labels
        self.teacher_logits = teacher_logits
        self.teacher_hidden_states = teacher_hidden_states
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
        # Pre-tokenize
        self.encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        hidden_states = [h[idx] for h in self.teacher_hidden_states]
        
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "teacher_logits": self.teacher_logits[idx],
            "teacher_hidden_states": hidden_states
        }


def get_dataloaders(
    batch_size: int = 32,
    max_length: int = 128,
    train_subset: Optional[int] = None,
    test_subset: Optional[int] = None,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test dataloaders for sentiment analysis.
    
    Args:
        batch_size: Batch size for training
        max_length: Maximum sequence length
        train_subset: Optional subset size for training data
        test_subset: Optional subset size for test data
        num_workers: Number of workers for data loading
    
    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_dataset = SentimentDataset(
        split="train",
        max_length=max_length,
        subset_size=train_subset
    )
    
    test_dataset = SentimentDataset(
        split="test",
        max_length=max_length,
        subset_size=test_subset
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # Test dataset loading
    print("Loading IMDB dataset...")
    train_loader, test_loader = get_dataloaders(
        batch_size=16,
        train_subset=1000,
        test_subset=500
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Check a sample batch
    batch = next(iter(train_loader))
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")

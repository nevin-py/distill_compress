"""
Multi-Dataset Evaluation Module for Sentiment Analysis.

Supports multiple sentiment analysis benchmarks:
- IMDB (25K train, 25K test) - Movie reviews, binary
- SST-2 (67K train, 872 dev) - Stanford Sentiment Treebank, binary  
- Yelp Review Polarity (560K train, 38K test) - Restaurant reviews, binary
- Amazon Polarity (3.6M train, 400K test) - Product reviews, binary
- Twitter Sentiment (various) - Social media, multi-class

Academic rigor requires evaluation on multiple datasets to demonstrate generalization.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from dataclasses import dataclass
from enum import Enum


class DatasetName(Enum):
    """Supported datasets (sentiment + GLUE tasks)."""
    IMDB = "imdb"
    SST2 = "sst2"
    YELP = "yelp_polarity"
    AMAZON = "amazon_polarity"
    TWITTER = "tweet_eval"
    ROTTEN_TOMATOES = "rotten_tomatoes"
    # Additional GLUE tasks for diversity
    AGNEWS = "ag_news"  # 4-class news classification
    COLA = "cola"  # Linguistic acceptability (binary)
    MRPC = "mrpc"  # Paraphrase detection (binary, sentence pair)
    MNLI = "mnli"  # Natural Language Inference (3-class, sentence pair)
    QNLI = "qnli"  # Question NLI (binary, sentence pair)


@dataclass
class DatasetConfig:
    """Configuration for each dataset."""
    name: str
    hf_name: str  # HuggingFace dataset name
    hf_subset: Optional[str]  # HuggingFace subset if needed
    text_field: str  # Field name for text
    label_field: str  # Field name for label
    num_classes: int
    train_split: str
    test_split: str
    max_train_samples: Optional[int] = None  # For very large datasets
    max_test_samples: Optional[int] = None


# Dataset configurations
DATASET_CONFIGS = {
    DatasetName.IMDB: DatasetConfig(
        name="IMDB",
        hf_name="imdb",
        hf_subset=None,
        text_field="text",
        label_field="label",
        num_classes=2,
        train_split="train",
        test_split="test"
    ),
    DatasetName.SST2: DatasetConfig(
        name="SST-2",
        hf_name="stanfordnlp/sst2",
        hf_subset=None,
        text_field="sentence",
        label_field="label",
        num_classes=2,
        train_split="train",
        test_split="validation"  # SST-2 test set has no labels
    ),
    DatasetName.YELP: DatasetConfig(
        name="Yelp Polarity",
        hf_name="yelp_polarity",
        hf_subset=None,
        text_field="text",
        label_field="label",
        num_classes=2,
        train_split="train",
        test_split="test",
        max_train_samples=100000,  # Subsample for efficiency
        max_test_samples=10000
    ),
    DatasetName.AMAZON: DatasetConfig(
        name="Amazon Polarity",
        hf_name="amazon_polarity",
        hf_subset=None,
        text_field="content",
        label_field="label",
        num_classes=2,
        train_split="train",
        test_split="test",
        max_train_samples=100000,  # Subsample for efficiency
        max_test_samples=10000
    ),
    DatasetName.TWITTER: DatasetConfig(
        name="Twitter Sentiment",
        hf_name="tweet_eval",
        hf_subset="sentiment",
        text_field="text",
        label_field="label",
        num_classes=3,  # negative, neutral, positive
        train_split="train",
        test_split="test"
    ),
    DatasetName.ROTTEN_TOMATOES: DatasetConfig(
        name="Rotten Tomatoes",
        hf_name="rotten_tomatoes",
        hf_subset=None,
        text_field="text",
        label_field="label",
        num_classes=2,
        train_split="train",
        test_split="test"
    ),
    DatasetName.AGNEWS: DatasetConfig(
        name="AG News",
        hf_name="ag_news",
        hf_subset=None,
        text_field="text",
        label_field="label",
        num_classes=4,  # World, Sports, Business, Sci/Tech
        train_split="train",
        test_split="test",
        max_train_samples=50000,
        max_test_samples=7600
    ),
    DatasetName.COLA: DatasetConfig(
        name="CoLA",
        hf_name="glue",
        hf_subset="cola",
        text_field="sentence",
        label_field="label",
        num_classes=2,  # Acceptable / Not acceptable
        train_split="train",
        test_split="validation"  # Test set has no labels
    ),
    DatasetName.MRPC: DatasetConfig(
        name="MRPC",
        hf_name="glue",
        hf_subset="mrpc",
        text_field="sentence1",  # Note: needs special handling for sentence pairs
        label_field="label",
        num_classes=2,  # Equivalent / Not equivalent
        train_split="train",
        test_split="validation"
    ),
    DatasetName.MNLI: DatasetConfig(
        name="MNLI",
        hf_name="glue",
        hf_subset="mnli",
        text_field="premise",  # Note: needs special handling for sentence pairs
        label_field="label",
        num_classes=3,  # Entailment, Neutral, Contradiction
        train_split="train",
        test_split="validation_matched",
        max_train_samples=50000,  # Subsample for efficiency
        max_test_samples=9815
    ),
    DatasetName.QNLI: DatasetConfig(
        name="QNLI",
        hf_name="glue",
        hf_subset="qnli",
        text_field="question",  # Note: needs special handling for sentence pairs
        label_field="label",
        num_classes=2,  # Entailment / Not entailment
        train_split="train",
        test_split="validation",
        max_train_samples=50000,
        max_test_samples=5463
    )
}


class SentimentDataset(Dataset):
    """Generic text classification dataset."""
    
    def __init__(
        self,
        config: DatasetConfig,
        split: str = "train",
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 256,
        subset_size: Optional[int] = None
    ):
        self.config = config
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Determine which split to load
        hf_split = config.train_split if split == "train" else config.test_split
        
        # Load dataset
        print(f"Loading {config.name} ({hf_split} split)...")
        if config.hf_subset:
            dataset = load_dataset(config.hf_name, config.hf_subset, split=hf_split)
        else:
            dataset = load_dataset(config.hf_name, split=hf_split)
        
        # Apply max samples limit
        max_samples = config.max_train_samples if split == "train" else config.max_test_samples
        if max_samples and len(dataset) > max_samples:
            dataset = dataset.shuffle(seed=42).select(range(max_samples))
        
        if subset_size:
            dataset = dataset.shuffle(seed=42).select(range(min(subset_size, len(dataset))))
        
        # Handle sentence pairs (MRPC, MNLI, QNLI) vs single sentences
        sentence_pair_datasets = ["MRPC", "MNLI", "QNLI"]
        is_sentence_pair = (config.name in sentence_pair_datasets)
        
        if is_sentence_pair:
            if config.name == "MRPC":
                self.texts = [f"{row['sentence1']} [SEP] {row['sentence2']}" for row in dataset]
            elif config.name == "MNLI":
                self.texts = [f"{row['premise']} [SEP] {row['hypothesis']}" for row in dataset]
            elif config.name == "QNLI":
                self.texts = [f"{row['question']} [SEP] {row['sentence']}" for row in dataset]
        else:
            self.texts = list(dataset[config.text_field])
        
        self.labels = list(dataset[config.label_field])
        
        # Filter out any None or empty texts
        valid_indices = [i for i, t in enumerate(self.texts) if t and len(str(t).strip()) > 0]
        self.texts = [self.texts[i] for i in valid_indices]
        self.labels = [self.labels[i] for i in valid_indices]
        
        print(f"  Loaded {len(self.texts)} samples")
        
        # Tokenize
        self.encodings = self.tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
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


class MultiDatasetLoader:
    """Load multiple datasets for comprehensive evaluation."""
    
    def __init__(
        self,
        datasets: List[DatasetName],
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 256,
        batch_size: int = 16,
        num_workers: int = 4,
        train_subset: Optional[int] = None,
        test_subset: Optional[int] = None
    ):
        self.datasets = datasets
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_subset = train_subset
        self.test_subset = test_subset
        
        self._loaded_datasets: Dict[DatasetName, Dict[str, DataLoader]] = {}
    
    def load_dataset(self, dataset_name: DatasetName) -> Dict[str, DataLoader]:
        """Load a single dataset and return train/test loaders."""
        if dataset_name in self._loaded_datasets:
            return self._loaded_datasets[dataset_name]
        
        config = DATASET_CONFIGS[dataset_name]
        
        train_ds = SentimentDataset(
            config=config,
            split="train",
            tokenizer_name=self.tokenizer_name,
            max_length=self.max_length,
            subset_size=self.train_subset
        )
        
        test_ds = SentimentDataset(
            config=config,
            split="test",
            tokenizer_name=self.tokenizer_name,
            max_length=self.max_length,
            subset_size=self.test_subset
        )
        
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        self._loaded_datasets[dataset_name] = {
            "train": train_loader,
            "test": test_loader,
            "config": config,
            "num_classes": config.num_classes
        }
        
        return self._loaded_datasets[dataset_name]
    
    def load_all(self) -> Dict[DatasetName, Dict[str, DataLoader]]:
        """Load all specified datasets."""
        for ds_name in self.datasets:
            self.load_dataset(ds_name)
        return self._loaded_datasets
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get information about all loaded datasets."""
        info = {}
        for ds_name, data in self._loaded_datasets.items():
            info[data['config'].name] = {
                'train_samples': len(data['train'].dataset),
                'test_samples': len(data['test'].dataset),
                'num_classes': data['num_classes'],
                'train_batches': len(data['train']),
                'test_batches': len(data['test'])
            }
        return info


def get_binary_sentiment_datasets() -> List[DatasetName]:
    """Get list of binary sentiment datasets (for consistent comparison)."""
    return [
        DatasetName.IMDB,
        DatasetName.SST2,
        DatasetName.YELP,
        DatasetName.AMAZON,
        DatasetName.ROTTEN_TOMATOES
    ]


def get_all_sentiment_datasets() -> List[DatasetName]:
    """Get list of all sentiment datasets."""
    return list(DatasetName)


if __name__ == "__main__":
    # Test loading multiple datasets
    print("=" * 60)
    print("Multi-Dataset Loader Test")
    print("=" * 60)
    
    # Test with subsets for speed
    loader = MultiDatasetLoader(
        datasets=[DatasetName.IMDB, DatasetName.SST2, DatasetName.ROTTEN_TOMATOES],
        batch_size=16,
        train_subset=1000,
        test_subset=500
    )
    
    all_data = loader.load_all()
    info = loader.get_dataset_info()
    
    print("\nLoaded Datasets:")
    for name, stats in info.items():
        print(f"\n{name}:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    # Test a batch
    print("\nTesting batch from IMDB:")
    batch = next(iter(all_data[DatasetName.IMDB]['test']))
    print(f"  Input IDs shape: {batch['input_ids'].shape}")
    print(f"  Attention mask shape: {batch['attention_mask'].shape}")
    print(f"  Labels shape: {batch['labels'].shape}")

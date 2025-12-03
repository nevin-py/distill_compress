"""
Baseline Models for Distillation Comparison.

Implements standard distillation baselines:
1. DistilBERT (66M params) - HuggingFace's pretrained distilled BERT
2. TinyBERT (14.5M params) - 4-layer BERT with layer mapping
3. MobileBERT (25M params) - Bottleneck architecture
4. BERT-PKD (Patient Knowledge Distillation)
5. Simple Distillation (no intermediate layer matching)

These baselines provide fair comparison for our KAN-based approach.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    DistilBertModel, 
    DistilBertForSequenceClassification,
    BertModel,
    BertConfig,
    AutoModel,
    AutoConfig
)
from typing import Optional, Dict, Tuple, List
import math


class DistilBERTBaseline(nn.Module):
    """
    DistilBERT baseline (66M parameters).
    
    This is HuggingFace's pre-trained distilled BERT model.
    We fine-tune it for comparison.
    
    Paper: Sanh et al., "DistilBERT, a distilled version of BERT"
    """
    
    def __init__(self, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)
        self.hidden_proj = nn.Identity()  # Already 768
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ):
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_hidden_states
        )
        
        # Use CLS token
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        if return_hidden_states:
            # Return hidden states for layer alignment
            return logits, pooled, outputs.hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TinyBERTStudent(nn.Module):
    """
    TinyBERT-style student (4-layer, 312 hidden).
    
    Implements layer-wise distillation following the TinyBERT paper.
    Uses 4 transformer layers with hidden size 312.
    
    Paper: Jiao et al., "TinyBERT: Distilling BERT for Natural Language Understanding"
    """
    
    def __init__(
        self, 
        num_classes: int = 2,
        num_layers: int = 4,
        hidden_size: int = 312,
        intermediate_size: int = 1200,
        num_attention_heads: int = 12,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.teacher_hidden_size = 768
        
        # Create small BERT config
        config = BertConfig(
            vocab_size=30522,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        
        self.bert = BertModel(config)
        
        # Initialize from pretrained embeddings
        pretrained = BertModel.from_pretrained('bert-base-uncased')
        
        # Copy word embeddings (with dimension reduction via projection)
        self.embed_proj = nn.Linear(768, hidden_size, bias=False)
        with torch.no_grad():
            self.bert.embeddings.word_embeddings.weight.data = \
                self.embed_proj(pretrained.embeddings.word_embeddings.weight.data)
        del pretrained
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
        # For distillation: project to teacher hidden size
        self.hidden_proj = nn.Linear(hidden_size, self.teacher_hidden_size)
        
        # Layer mapping for distillation (student layer -> teacher layer)
        # TinyBERT: [1, 4, 7, 10] for 4-layer student with 12-layer teacher
        self.layer_mapping = {0: 3, 1: 6, 2: 9, 3: 12}
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_hidden_states
        )
        
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        if return_hidden_states:
            projected = self.hidden_proj(pooled)
            return logits, projected, outputs.hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MobileBERTStudent(nn.Module):
    """
    MobileBERT-style student with bottleneck architecture.
    
    Uses inverted bottleneck blocks for efficiency.
    
    Paper: Sun et al., "MobileBERT: a Compact Task-Agnostic BERT"
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        num_layers: int = 4,
        hidden_size: int = 128,  # Bottleneck size
        inter_size: int = 512,   # Expanded size
        num_attention_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.num_layers = num_layers
        
        # Load pretrained BERT embeddings and project
        bert = BertModel.from_pretrained('bert-base-uncased')
        self.embeddings = bert.embeddings
        for param in self.embeddings.parameters():
            param.requires_grad = False
        del bert
        
        # Project from BERT embedding to bottleneck
        self.input_proj = nn.Linear(768, hidden_size)
        
        # Bottleneck transformer layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(BottleneckBlock(
                hidden_size=hidden_size,
                inter_size=inter_size,
                num_attention_heads=num_attention_heads,
                dropout=dropout
            ))
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
        # Project back to teacher size for distillation
        self.hidden_proj = nn.Linear(hidden_size, 768)
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ):
        # Get embeddings
        with torch.no_grad():
            embeddings = self.embeddings(input_ids)
        
        # Project to bottleneck
        hidden = self.input_proj(embeddings)
        
        hidden_states = [hidden]
        
        # Process through bottleneck layers
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
            hidden_states.append(hidden)
        
        # Pool using CLS token
        pooled = hidden[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        if return_hidden_states:
            projected = self.hidden_proj(pooled)
            return logits, projected, hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BottleneckBlock(nn.Module):
    """Inverted bottleneck block for MobileBERT."""
    
    def __init__(
        self,
        hidden_size: int,
        inter_size: int,
        num_attention_heads: int,
        dropout: float
    ):
        super().__init__()
        
        # Expand to inter_size for attention
        self.expand = nn.Linear(hidden_size, inter_size)
        
        # Multi-head self-attention at expanded size
        self.attention = nn.MultiheadAttention(
            embed_dim=inter_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # FFN at expanded size
        self.ffn = nn.Sequential(
            nn.Linear(inter_size, inter_size * 4),
            nn.GELU(),
            nn.Linear(inter_size * 4, inter_size),
            nn.Dropout(dropout)
        )
        
        # Compress back to hidden_size
        self.compress = nn.Linear(inter_size, hidden_size)
        
        self.norm1 = nn.LayerNorm(inter_size)
        self.norm2 = nn.LayerNorm(inter_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        # Expand
        expanded = self.expand(x)
        
        # Self-attention
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = None
            
        attn_out, _ = self.attention(
            expanded, expanded, expanded,
            key_padding_mask=key_padding_mask
        )
        expanded = self.norm1(expanded + self.dropout(attn_out))
        
        # FFN
        ffn_out = self.ffn(expanded)
        expanded = self.norm2(expanded + ffn_out)
        
        # Compress
        return self.compress(expanded)


class BERTPKDStudent(nn.Module):
    """
    BERT-PKD: Patient Knowledge Distillation.
    
    Uses intermediate layer distillation with patient teacher.
    
    Paper: Sun et al., "Patient Knowledge Distillation for BERT Model Compression"
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        num_layers: int = 6,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        # Create smaller BERT
        config = BertConfig(
            vocab_size=30522,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=3072,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        
        # Initialize from first N layers of pretrained BERT
        self.bert = BertModel(config)
        pretrained = BertModel.from_pretrained('bert-base-uncased')
        
        # Copy embeddings
        self.bert.embeddings = pretrained.embeddings
        
        # Copy first num_layers transformer layers
        for i in range(num_layers):
            self.bert.encoder.layer[i].load_state_dict(
                pretrained.encoder.layer[i].state_dict()
            )
        del pretrained
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.hidden_proj = nn.Identity()  # Already 768
        
        # PKD layer mapping: every 2nd teacher layer
        self.layer_mapping = {i: (i + 1) * 2 for i in range(num_layers)}
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_hidden_states
        )
        
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        if return_hidden_states:
            return logits, pooled, outputs.hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleMLPStudent(nn.Module):
    """
    Simple MLP baseline (no transformer architecture).
    
    Uses frozen BERT embeddings + mean pooling + MLP.
    This is the simplest possible distillation baseline.
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        hidden_dims: List[int] = [512, 256],
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Frozen BERT embeddings
        bert = BertModel.from_pretrained('bert-base-uncased')
        self.embeddings = bert.embeddings
        for param in self.embeddings.parameters():
            param.requires_grad = False
        del bert
        
        # MLP layers
        layers = []
        in_dim = 768
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)
        self.hidden_proj = nn.Linear(hidden_dims[-1], 768)
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False
    ):
        with torch.no_grad():
            embeddings = self.embeddings(input_ids)
        
        # Mean pooling with attention mask
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1)
        else:
            pooled = embeddings.mean(dim=1)
        
        hidden = self.mlp(pooled)
        logits = self.classifier(hidden)
        
        if return_hidden_states:
            projected = self.hidden_proj(hidden)
            return logits, projected, [hidden]
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Model registry for easy access
BASELINE_MODELS = {
    'distilbert': DistilBERTBaseline,
    'tinybert': TinyBERTStudent,
    'mobilebert': MobileBERTStudent,
    'bert-pkd': BERTPKDStudent,
    'simple-mlp': SimpleMLPStudent
}


def get_baseline_model(name: str, num_classes: int = 2, **kwargs) -> nn.Module:
    """Get a baseline model by name."""
    if name not in BASELINE_MODELS:
        raise ValueError(f"Unknown baseline model: {name}. Available: {list(BASELINE_MODELS.keys())}")
    return BASELINE_MODELS[name](num_classes=num_classes, **kwargs)


def get_model_info() -> Dict[str, Dict]:
    """Get information about all baseline models."""
    info = {}
    
    # Instantiate each model to get param counts
    for name, model_cls in BASELINE_MODELS.items():
        model = model_cls(num_classes=2)
        params = model.count_trainable_parameters()
        info[name] = {
            'trainable_params': params,
            'compression_vs_bert': 109_483_778 / params
        }
        del model
    
    return info


if __name__ == "__main__":
    print("=" * 60)
    print("Baseline Models for Distillation Comparison")
    print("=" * 60)
    
    # BERT teacher reference
    print(f"\nReference: BERT-base = 109,483,778 parameters")
    print("-" * 60)
    
    # Test each baseline
    for name, model_cls in BASELINE_MODELS.items():
        print(f"\n{name.upper()}:")
        model = model_cls(num_classes=2)
        params = model.count_trainable_parameters()
        compression = 109_483_778 / params
        print(f"  Trainable params: {params:,}")
        print(f"  Compression: {compression:.1f}x")
        
        # Test forward pass
        batch = torch.randint(0, 30000, (2, 128))
        mask = torch.ones(2, 128, dtype=torch.long)
        
        with torch.no_grad():
            out = model(batch, mask)
            if isinstance(out, tuple):
                logits = out[0]
            else:
                logits = out
        
        print(f"  Output shape: {logits.shape}")
        del model
    
    print("\n" + "=" * 60)

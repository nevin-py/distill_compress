"""
Enhanced TinyMLP Student with Attention Pooling
Uses learnable attention pooling instead of simple mean pooling for better retention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from typing import Dict, Optional
import os


class AttentionPooling(nn.Module):
    """
    Learnable attention pooling that weights token embeddings.
    Much simpler than full self-attention but captures which tokens matter.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
    
    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_length, input_dim]
            attention_mask: [batch_size, seq_length]
        Returns:
            Pooled output [batch_size, input_dim]
        """
        # Compute attention scores
        scores = self.attention(x).squeeze(-1)  # [batch_size, seq_length]
        
        # Mask padding tokens (use -1e4 for fp16 compatibility)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        
        # Softmax to get weights
        weights = F.softmax(scores, dim=1)  # [batch_size, seq_length]
        
        # Weighted sum
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # [batch_size, input_dim]
        
        return pooled


class MultiPoolingEmbedder(nn.Module):
    """
    Combines multiple pooling strategies:
    1. CLS token embedding
    2. Mean pooling
    3. Max pooling  
    4. Attention pooling
    
    Concatenates them for richer representation.
    """
    
    def __init__(
        self,
        vocab_size: int = 30522,
        embedding_dim: int = 768,
        projection_dim: int = 128,
        use_pretrained: bool = True,
        pooling_modes: tuple = ("mean", "attention")  # Can be: cls, mean, max, attention
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.pooling_modes = pooling_modes
        
        # Token embeddings
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Attention pooling if needed
        if "attention" in pooling_modes:
            self.attention_pool = AttentionPooling(embedding_dim, hidden_dim=128)
        
        # Calculate combined dimension
        combined_dim = embedding_dim * len(pooling_modes)
        
        # Project combined representation to smaller dimension
        self.projection = nn.Sequential(
            nn.Linear(combined_dim, projection_dim * 2),
            nn.LayerNorm(projection_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(projection_dim * 2, projection_dim)
        )
        
        if use_pretrained:
            self._load_pretrained_embeddings()
    
    def _load_pretrained_embeddings(self):
        """Load pre-trained BERT embeddings."""
        try:
            bert = AutoModel.from_pretrained("bert-base-uncased")
            self.embeddings.weight.data = bert.embeddings.word_embeddings.weight.data.clone()
            self.embeddings.weight.requires_grad = False
            print("Loaded pre-trained BERT embeddings (frozen)")
        except Exception as e:
            print(f"Could not load pre-trained embeddings: {e}")
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length]
        Returns:
            Projected embeddings [batch_size, projection_dim]
        """
        # Get embeddings [batch_size, seq_length, embedding_dim]
        embeddings = self.embeddings(input_ids)
        
        pooled_outputs = []
        
        for mode in self.pooling_modes:
            if mode == "cls":
                # CLS token (first token)
                pooled = embeddings[:, 0, :]
                
            elif mode == "mean":
                # Mean pooling
                mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_embeddings = (embeddings * mask_expanded).sum(dim=1)
                sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
                pooled = sum_embeddings / sum_mask
                
            elif mode == "max":
                # Max pooling (mask padding with -inf)
                mask_expanded = attention_mask.unsqueeze(-1).float()
                embeddings_masked = embeddings.masked_fill(mask_expanded == 0, -1e9)
                pooled = embeddings_masked.max(dim=1)[0]
                
            elif mode == "attention":
                # Learnable attention pooling
                pooled = self.attention_pool(embeddings, attention_mask)
            
            pooled_outputs.append(pooled)
        
        # Concatenate all pooled representations
        combined = torch.cat(pooled_outputs, dim=-1)  # [batch_size, embedding_dim * num_modes]
        
        # Project to smaller dimension
        projected = self.projection(combined)  # [batch_size, projection_dim]
        
        return projected


class GLULayer(nn.Module):
    """Gated Linear Unit - better gradient flow than ReLU."""
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim * 2)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm
        normed = self.layer_norm(x)
        # GLU: split and gate
        out = self.linear(normed)
        a, b = out.chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return x + self.dropout(gated)  # Residual


class TinyMLPWithPooling(nn.Module):
    """
    Enhanced TinyMLP with attention pooling and GLU layers.
    
    Improvements over base TinyMLP:
    1. Multi-pooling (mean + attention) captures more token information
    2. GLU layers for better gradient flow
    3. Deeper projection network
    """
    
    def __init__(
        self,
        vocab_size: int = 30522,
        embedding_dim: int = 768,
        hidden_dim: int = 256,  # Larger hidden dim
        num_labels: int = 2,
        dropout_prob: float = 0.1,
        use_pretrained_embeddings: bool = True,
        num_intermediate_layers: int = 4,
        pooling_modes: tuple = ("mean", "attention")
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_labels = num_labels
        self.num_intermediate_layers = num_intermediate_layers
        
        # Enhanced embedder with multi-pooling
        self.embedder = MultiPoolingEmbedder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            projection_dim=hidden_dim,
            use_pretrained=use_pretrained_embeddings,
            pooling_modes=pooling_modes
        )
        
        # GLU layers instead of simple MLP
        self.layers = nn.ModuleList([
            GLULayer(hidden_dim, dropout_prob) 
            for _ in range(num_intermediate_layers)
        ])
        
        # Distillation projectors
        self.distillation_projectors = nn.ModuleList([
            nn.Linear(hidden_dim, 768) for _ in range(num_intermediate_layers)
        ])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim // 2, num_labels)
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden_states: bool = False,
        return_projected_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        # Get pooled embeddings
        x = self.embedder(input_ids, attention_mask)
        
        hidden_states = []
        projected_states = []
        
        # Pass through GLU layers
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            if return_hidden_states:
                hidden_states.append(x)
            
            if return_projected_states:
                projected = self.distillation_projectors[i](x)
                projected_states.append(projected)
        
        # Classification
        logits = self.classifier(x)
        
        result = {"logits": logits}
        
        if return_hidden_states:
            result["hidden_states"] = hidden_states
        if return_projected_states:
            result["projected_states"] = projected_states
        
        return result
    
    def get_model_size(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def get_inference_model_size(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        projector_params = sum(
            p.numel() for proj in self.distillation_projectors for p in proj.parameters()
        )
        return total - projector_params
    
    def get_model_size_mb(self) -> float:
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        return param_size / (1024 * 1024)


if __name__ == "__main__":
    print("Testing TinyMLP with Attention Pooling...")
    
    model = TinyMLPWithPooling(
        hidden_dim=256,
        use_pretrained_embeddings=False
    )
    
    print(f"\nModel Statistics:")
    print(f"  Total Parameters: {model.get_model_size():,}")
    print(f"  Inference Parameters: {model.get_inference_model_size():,}")
    print(f"  Size: {model.get_model_size_mb():.2f} MB")
    
    # Test forward
    batch_size = 2
    seq_length = 128
    dummy_ids = torch.randint(0, 30000, (batch_size, seq_length))
    dummy_mask = torch.ones(batch_size, seq_length)
    
    outputs = model(dummy_ids, dummy_mask, return_projected_states=True)
    
    print(f"\nOutput shapes:")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Projected states: {len(outputs['projected_states'])} layers")
    
    # Compare sizes
    bert_params = 110_000_000
    compression = bert_params / model.get_inference_model_size()
    print(f"\nCompression ratio: {compression:.1f}x")

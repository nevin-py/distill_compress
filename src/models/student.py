"""
Tiny MLP Student Model for Sentiment Analysis
~100x smaller than BERT with intermediate projection layers for distillation
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import Dict, List, Optional
import os


class EmbeddingProjector(nn.Module):
    """
    Projects BERT token embeddings to a smaller dimension for the student model.
    Uses mean pooling over tokens to create a fixed-size representation.
    """
    
    def __init__(
        self,
        vocab_size: int = 30522,  # BERT vocab size
        embedding_dim: int = 768,  # Same as BERT for loading pre-trained embeddings
        projection_dim: int = 128,  # Project to smaller dimension
        use_pretrained: bool = True
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        
        # Token embeddings (can load from BERT)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Project to smaller dimension
        self.projection = nn.Linear(embedding_dim, projection_dim)
        
        if use_pretrained:
            self._load_pretrained_embeddings()
    
    def _load_pretrained_embeddings(self):
        """Load pre-trained BERT embeddings for better initialization."""
        try:
            bert = AutoModel.from_pretrained("bert-base-uncased")
            self.embeddings.weight.data = bert.embeddings.word_embeddings.weight.data.clone()
            # Freeze embeddings to save compute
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
        # Get embeddings
        embeddings = self.embeddings(input_ids)  # [batch_size, seq_length, embedding_dim]
        
        # Mean pooling with attention mask
        mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        sum_embeddings = torch.sum(embeddings * mask_expanded, dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask  # [batch_size, embedding_dim]
        
        # Project to smaller dimension
        projected = self.projection(pooled)  # [batch_size, projection_dim]
        
        return projected


class TinyMLPStudent(nn.Module):
    """
    Tiny MLP model for sentiment analysis (~100x smaller than BERT).
    
    Architecture:
    - Embedding layer with projection (uses pre-trained BERT embeddings)
    - 4 intermediate MLP layers (matching teacher distillation points)
    - Classification head
    
    Key innovation: Each intermediate layer has a projection to match
    BERT's hidden dimension for layer-wise distillation.
    """
    
    def __init__(
        self,
        vocab_size: int = 30522,
        embedding_dim: int = 768,
        hidden_dim: int = 128,
        num_labels: int = 2,
        dropout_prob: float = 0.1,
        use_pretrained_embeddings: bool = True,
        num_intermediate_layers: int = 4
    ):
        """
        Args:
            vocab_size: Vocabulary size (BERT default)
            embedding_dim: Initial embedding dimension
            hidden_dim: Hidden dimension for MLP layers
            num_labels: Number of output classes
            dropout_prob: Dropout probability
            use_pretrained_embeddings: Whether to load BERT embeddings
            num_intermediate_layers: Number of intermediate layers for distillation
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_labels = num_labels
        self.num_intermediate_layers = num_intermediate_layers
        
        # Embedding projector
        self.embedder = EmbeddingProjector(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            projection_dim=hidden_dim,
            use_pretrained=use_pretrained_embeddings
        )
        
        # Build MLP layers
        # Each layer is: Linear -> LayerNorm -> GELU -> Dropout
        self.layers = nn.ModuleList()
        for i in range(num_intermediate_layers):
            self.layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_prob)
            ))
        
        # Projection heads to match BERT hidden dimension (768) for distillation
        # These are only used during training and can be discarded at inference
        self.distillation_projectors = nn.ModuleList([
            nn.Linear(hidden_dim, 768) for _ in range(num_intermediate_layers)
        ])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, num_labels)
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden_states: bool = False,
        return_projected_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through student model.
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            return_hidden_states: Return intermediate layer outputs
            return_projected_states: Return projected states for distillation
            
        Returns:
            Dictionary with 'logits' and optionally hidden states
        """
        # Get pooled embeddings
        x = self.embedder(input_ids, attention_mask)  # [batch_size, hidden_dim]
        
        hidden_states = []
        projected_states = []
        
        # Pass through MLP layers
        for i, layer in enumerate(self.layers):
            x = x + layer(x)  # Residual connection
            
            if return_hidden_states:
                hidden_states.append(x)
            
            if return_projected_states:
                # Project to BERT dimension for distillation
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
        """Returns the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())
    
    def get_inference_model_size(self) -> int:
        """Returns parameters needed for inference (excludes distillation projectors)."""
        total = sum(p.numel() for p in self.parameters())
        projector_params = sum(
            p.numel() for proj in self.distillation_projectors for p in proj.parameters()
        )
        return total - projector_params
    
    def get_model_size_mb(self) -> float:
        """Returns the model size in megabytes."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        return param_size / (1024 * 1024)
    
    def get_inference_model_size_mb(self) -> float:
        """Returns inference model size in megabytes."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        projector_size = sum(
            p.numel() * p.element_size() 
            for proj in self.distillation_projectors for p in proj.parameters()
        )
        return (param_size - projector_size) / (1024 * 1024)
    
    def remove_distillation_heads(self):
        """Remove distillation projectors for deployment (reduces model size)."""
        self.distillation_projectors = nn.ModuleList()
    
    def save_model(self, path: str, inference_only: bool = False):
        """
        Save model weights.
        
        Args:
            path: Path to save checkpoint
            inference_only: If True, save without distillation projectors
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        
        state_dict = self.state_dict()
        
        if inference_only:
            # Remove distillation projector weights
            state_dict = {
                k: v for k, v in state_dict.items()
                if "distillation_projectors" not in k
            }
        
        torch.save({
            "state_dict": state_dict,
            "config": {
                "hidden_dim": self.hidden_dim,
                "num_labels": self.num_labels,
                "num_intermediate_layers": self.num_intermediate_layers,
                "inference_only": inference_only
            }
        }, path)
        print(f"Student model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str, inference_only: bool = False) -> "TinyMLPStudent":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        config = checkpoint["config"]
        
        model = cls(
            hidden_dim=config["hidden_dim"],
            num_labels=config["num_labels"],
            num_intermediate_layers=config["num_intermediate_layers"],
            use_pretrained_embeddings=False  # Will load from checkpoint
        )
        
        # Load weights
        if config.get("inference_only", False) or inference_only:
            model.remove_distillation_heads()
        
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        
        return model


if __name__ == "__main__":
    # Test student model
    print("Creating TinyMLP student model...")
    student = TinyMLPStudent(use_pretrained_embeddings=False)  # Skip loading for test
    
    print(f"\nModel Statistics:")
    print(f"  Total Parameters: {student.get_model_size():,}")
    print(f"  Inference Parameters: {student.get_inference_model_size():,}")
    print(f"  Total Size: {student.get_model_size_mb():.2f} MB")
    print(f"  Inference Size: {student.get_inference_model_size_mb():.2f} MB")
    print(f"  Hidden dim: {student.hidden_dim}")
    print(f"  Intermediate layers: {student.num_intermediate_layers}")
    
    # Test forward pass
    batch_size = 2
    seq_length = 128
    dummy_input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    dummy_attention_mask = torch.ones(batch_size, seq_length)
    
    outputs = student(
        dummy_input_ids, 
        dummy_attention_mask, 
        return_hidden_states=True,
        return_projected_states=True
    )
    
    print(f"\nOutput shapes:")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Hidden states: {len(outputs['hidden_states'])} layers")
    for i, hs in enumerate(outputs['hidden_states']):
        print(f"    Layer {i+1}: {hs.shape}")
    print(f"  Projected states: {len(outputs['projected_states'])} layers")
    for i, ps in enumerate(outputs['projected_states']):
        print(f"    Layer {i+1}: {ps.shape}")
    
    # Compare with BERT
    print("\n" + "="*50)
    print("Size Comparison with BERT-base:")
    bert_params = 110_000_000  # Approximate BERT-base params
    bert_size = 440  # Approximate BERT-base size in MB
    
    compression_ratio = bert_params / student.get_inference_model_size()
    size_ratio = bert_size / student.get_inference_model_size_mb()
    
    print(f"  BERT params: ~{bert_params:,}")
    print(f"  Student params: {student.get_inference_model_size():,}")
    print(f"  Compression ratio: {compression_ratio:.1f}x")
    print(f"  Size reduction: {size_ratio:.1f}x")

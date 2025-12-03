"""
KAN (Kolmogorov-Arnold Network) Student Model for Extreme Compression.

KANs replace fixed activation functions with learnable spline-based functions,
allowing for much more compact representations while maintaining expressivity.

Target: 100x compression (109M -> ~1M params) with 95%+ retention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import BertModel


class BSplineBasis(nn.Module):
    """B-spline basis functions for KAN layers."""
    
    def __init__(self, num_knots: int = 8, degree: int = 3):
        super().__init__()
        self.num_knots = num_knots
        self.degree = degree
        self.num_basis = num_knots + degree - 1
        
        # Learnable knot positions (will be sorted during forward)
        # Initialize uniformly in [-1, 1]
        knots = torch.linspace(-1, 1, num_knots)
        self.register_buffer('base_knots', knots)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis functions.
        
        Args:
            x: Input tensor of shape (..., features)
            
        Returns:
            Basis values of shape (..., features, num_basis)
        """
        # Normalize input to [-1, 1] range
        x = torch.tanh(x)
        
        # Extended knot vector for B-spline
        knots = self.base_knots
        
        # Add boundary knots for degree
        left_knots = knots[0].expand(self.degree)
        right_knots = knots[-1].expand(self.degree)
        extended_knots = torch.cat([left_knots, knots, right_knots])
        
        # Compute B-spline basis using Cox-de Boor recursion (simplified)
        # For efficiency, we use a simpler RBF-like approximation
        centers = torch.linspace(-1, 1, self.num_basis, device=x.device)
        width = 2.0 / (self.num_basis - 1) * 1.5  # Overlapping basis
        
        # Shape: (..., features, num_basis)
        x_expanded = x.unsqueeze(-1)  # (..., features, 1)
        centers_expanded = centers.view(1, 1, -1)  # (1, 1, num_basis)
        
        # Gaussian-like basis (approximates B-spline behavior)
        basis = torch.exp(-0.5 * ((x_expanded - centers_expanded) / width) ** 2)
        
        return basis


class KANLinear(nn.Module):
    """
    KAN Linear Layer: Replaces traditional linear + activation with
    learnable spline-based transformations on each edge.
    
    Much more parameter-efficient than MLP for complex functions.
    """
    
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        num_basis: int = 8,
        degree: int = 3
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_basis = num_basis
        
        # B-spline basis
        self.basis = BSplineBasis(num_knots=num_basis, degree=degree)
        actual_num_basis = num_basis + degree - 1
        
        # Learnable coefficients for each input-output pair
        # Shape: (out_features, in_features, num_basis)
        self.coefficients = nn.Parameter(
            torch.randn(out_features, in_features, actual_num_basis) * 0.1
        )
        
        # Residual connection weight (SiLU base)
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features))
        )
        
        # Scaling factors
        self.spline_scale = nn.Parameter(torch.ones(out_features, in_features) * 0.5)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, in_features)
            
        Returns:
            Output tensor of shape (batch, out_features)
        """
        batch_size = x.shape[0]
        
        # Base function (SiLU-weighted linear, like in original KAN)
        base_output = F.linear(F.silu(x), self.base_weight)
        
        # Spline function
        # Get basis values: (batch, in_features, num_basis)
        basis_values = self.basis(x)
        
        # Compute spline output for each input-output pair
        # coefficients: (out, in, basis)
        # basis_values: (batch, in, basis)
        # Result should be: (batch, out)
        
        # Einsum: batch input basis, output input basis -> batch output input
        spline_output = torch.einsum('bik,oik->boi', basis_values, self.coefficients)
        
        # Scale and sum over input dimension
        spline_output = (spline_output * self.spline_scale.unsqueeze(0)).sum(dim=-1)
        
        return base_output + spline_output


class EfficientKANLinear(nn.Module):
    """
    More efficient KAN layer using grouped operations.
    Reduces parameters while maintaining expressivity.
    """
    
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        num_basis: int = 5,
        groups: int = 1
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_basis = num_basis
        self.groups = groups
        
        # Basis centers and widths (shared across all connections)
        self.register_buffer(
            'centers', 
            torch.linspace(-2, 2, num_basis)
        )
        self.width = nn.Parameter(torch.ones(1) * 0.5)
        
        # Coefficient matrix: much smaller than full KAN
        # Use low-rank factorization for extreme compression
        rank = min(32, in_features // 4, out_features // 4)
        self.coef_left = nn.Parameter(
            torch.randn(out_features, rank) * 0.1
        )
        self.coef_right = nn.Parameter(
            torch.randn(rank, in_features * num_basis) * 0.1
        )
        
        # Base linear (for residual)
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features) * (0.5 / math.sqrt(in_features))
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        
        # Compute basis values: (batch, in_features, num_basis)
        x_expanded = x.unsqueeze(-1)  # (batch, in, 1)
        centers = self.centers.view(1, 1, -1)  # (1, 1, num_basis)
        basis = torch.exp(-((x_expanded - centers) / self.width.abs().clamp(min=0.1)) ** 2)
        
        # Flatten basis: (batch, in_features * num_basis)
        basis_flat = basis.view(batch_size, -1)
        
        # Low-rank spline computation
        # (batch, in*basis) @ (in*basis, rank).T @ (rank, out).T
        spline_out = F.linear(F.linear(basis_flat, self.coef_right), self.coef_left)
        
        # Base output
        base_out = F.linear(F.silu(x), self.base_weight, self.bias)
        
        return base_out + spline_out


class TinyKAN(nn.Module):
    """
    Tiny KAN model for extreme compression (100x target).
    
    Uses learnable spline activations to achieve high expressivity
    with minimal parameters.
    
    Architecture:
    - Frozen BERT embeddings (not counted in student params)
    - Attention pooling over sequence
    - 2-3 KAN layers
    - Classification head
    
    Target: ~1M parameters for 100x compression
    """
    
    def __init__(
        self,
        hidden_dim: int = 64,  # Much smaller than MLP
        num_basis: int = 5,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bert_dim = 768
        
        # Load frozen BERT embeddings
        bert = BertModel.from_pretrained('bert-base-uncased')
        self.embeddings = bert.embeddings
        for param in self.embeddings.parameters():
            param.requires_grad = False
        print("Loaded pre-trained BERT embeddings (frozen)")
        
        # Attention pooling over sequence
        self.attention_pool = nn.Sequential(
            nn.Linear(self.bert_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Input projection (from BERT dim to hidden)
        self.input_proj = nn.Linear(self.bert_dim, hidden_dim)
        
        # KAN layers
        self.kan_layers = nn.ModuleList()
        for i in range(num_layers):
            self.kan_layers.append(
                EfficientKANLinear(hidden_dim, hidden_dim, num_basis=num_basis)
            )
        
        # Layer norms
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
        # For distillation: project to match teacher hidden size
        self.hidden_proj = nn.Linear(hidden_dim, self.bert_dim)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in [self.input_proj, self.classifier, self.hidden_proj]:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        return_hidden_states: bool = False
    ):
        # Get BERT embeddings (frozen)
        with torch.no_grad():
            embeddings = self.embeddings(input_ids)  # (batch, seq, 768)
        
        # Attention pooling
        if attention_mask is not None:
            # Compute attention scores
            attn_scores = self.attention_pool(embeddings).squeeze(-1)  # (batch, seq)
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
            attn_weights = F.softmax(attn_scores, dim=-1)
            pooled = torch.bmm(attn_weights.unsqueeze(1), embeddings).squeeze(1)
        else:
            # Mean pooling fallback
            pooled = embeddings.mean(dim=1)
        
        # Project to hidden dim
        hidden = self.input_proj(pooled)  # (batch, hidden_dim)
        hidden = self.dropout(hidden)
        
        hidden_states = [hidden]
        
        # KAN layers with residual connections
        for kan_layer, ln in zip(self.kan_layers, self.layer_norms):
            residual = hidden
            hidden = kan_layer(hidden)
            hidden = ln(hidden + residual)  # Residual + LayerNorm
            hidden = self.dropout(hidden)
            hidden_states.append(hidden)
        
        # Classification
        logits = self.classifier(hidden)
        
        if return_hidden_states:
            # Project final hidden to BERT dim for distillation
            projected_hidden = self.hidden_proj(hidden)
            return logits, projected_hidden, hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        """Count trainable parameters (excluding frozen BERT embeddings)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TinyKANv2(nn.Module):
    """
    Even more compressed KAN using additional tricks:
    - Shared basis functions across layers
    - Extreme low-rank factorization
    - Quantization-friendly design
    
    Target: < 500K trainable parameters
    """
    
    def __init__(
        self,
        hidden_dim: int = 48,
        num_basis: int = 4,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bert_dim = 768
        self.num_basis = num_basis
        
        # Load frozen BERT embeddings
        bert = BertModel.from_pretrained('bert-base-uncased')
        self.embeddings = bert.embeddings
        for param in self.embeddings.parameters():
            param.requires_grad = False
        print("Loaded pre-trained BERT embeddings (frozen)")
        
        # Simple attention pooling
        self.pool_query = nn.Parameter(torch.randn(1, 1, 64) * 0.1)
        self.pool_key = nn.Linear(self.bert_dim, 64)
        self.pool_value = nn.Linear(self.bert_dim, hidden_dim)
        
        # Shared basis (very parameter efficient)
        self.register_buffer(
            'basis_centers',
            torch.linspace(-2, 2, num_basis)
        )
        self.basis_width = nn.Parameter(torch.ones(1) * 0.5)
        
        # KAN layers with shared basis
        self.kan_weights = nn.ParameterList()
        self.kan_biases = nn.ParameterList()
        
        for _ in range(num_layers):
            # Low-rank weight: (hidden, hidden) via (hidden, rank) @ (rank, hidden*basis)
            rank = 16
            self.kan_weights.append(nn.ParameterList([
                nn.Parameter(torch.randn(hidden_dim, rank) * 0.1),
                nn.Parameter(torch.randn(rank, hidden_dim * num_basis) * 0.1),
                nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1 / math.sqrt(hidden_dim))  # base
            ]))
            self.kan_biases.append(nn.Parameter(torch.zeros(hidden_dim)))
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.hidden_proj = nn.Linear(hidden_dim, self.bert_dim)
        
    def _compute_basis(self, x: torch.Tensor) -> torch.Tensor:
        """Compute shared basis functions."""
        x_exp = x.unsqueeze(-1)  # (batch, hidden, 1)
        centers = self.basis_centers.view(1, 1, -1)
        width = self.basis_width.abs().clamp(min=0.1)
        return torch.exp(-((x_exp - centers) / width) ** 2)
    
    def _kan_forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Forward through a single KAN layer."""
        W_left, W_right, W_base = self.kan_weights[layer_idx]
        bias = self.kan_biases[layer_idx]
        
        # Spline path
        basis = self._compute_basis(x)  # (batch, hidden, num_basis)
        basis_flat = basis.view(x.shape[0], -1)  # (batch, hidden * num_basis)
        spline_out = F.linear(F.linear(basis_flat, W_right), W_left)
        
        # Base path
        base_out = F.linear(F.silu(x), W_base)
        
        return spline_out + base_out + bias
        
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        return_hidden_states: bool = False
    ):
        # Get BERT embeddings (frozen)
        with torch.no_grad():
            embeddings = self.embeddings(input_ids)
        
        # Attention pooling
        keys = self.pool_key(embeddings)  # (batch, seq, 64)
        values = self.pool_value(embeddings)  # (batch, seq, hidden)
        
        attn_scores = torch.bmm(self.pool_query.expand(embeddings.size(0), -1, -1), 
                                 keys.transpose(1, 2)).squeeze(1)  # (batch, seq)
        
        if attention_mask is not None:
            attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        hidden = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)
        
        hidden_states = [hidden]
        
        # KAN layers
        for i in range(len(self.kan_weights)):
            residual = hidden
            hidden = self._kan_forward(hidden, i)
            hidden = self.layer_norms[i](hidden + residual)
            hidden = self.dropout(hidden)
            hidden_states.append(hidden)
        
        logits = self.classifier(hidden)
        
        if return_hidden_states:
            projected_hidden = self.hidden_proj(hidden)
            return logits, projected_hidden, hidden_states
        
        return logits
    
    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test both models
    print("=" * 60)
    print("KAN Student Models for 100x Compression")
    print("=" * 60)
    
    # Test TinyKAN
    print("\n1. TinyKAN (hidden=64, basis=5, layers=2)")
    model1 = TinyKAN(hidden_dim=64, num_basis=5, num_layers=2)
    params1 = model1.count_trainable_parameters()
    print(f"   Trainable parameters: {params1:,}")
    print(f"   Compression vs 109M: {109_483_778 / params1:.1f}x")
    
    # Test TinyKANv2
    print("\n2. TinyKANv2 (hidden=48, basis=4, layers=2)")
    model2 = TinyKANv2(hidden_dim=48, num_basis=4, num_layers=2)
    params2 = model2.count_trainable_parameters()
    print(f"   Trainable parameters: {params2:,}")
    print(f"   Compression vs 109M: {109_483_778 / params2:.1f}x")
    
    # Test forward pass
    print("\n3. Testing forward pass...")
    batch = torch.randint(0, 30000, (2, 128))
    mask = torch.ones(2, 128)
    
    with torch.no_grad():
        out1 = model1(batch, mask)
        out2 = model2(batch, mask)
    
    print(f"   TinyKAN output shape: {out1.shape}")
    print(f"   TinyKANv2 output shape: {out2.shape}")
    
    print("\n" + "=" * 60)
    print("Target: 109M / 100 = ~1.1M params for 100x compression")
    print(f"TinyKAN: {params1:,} params = {109_483_778 / params1:.1f}x compression")
    print(f"TinyKANv2: {params2:,} params = {109_483_778 / params2:.1f}x compression")
    print("=" * 60)

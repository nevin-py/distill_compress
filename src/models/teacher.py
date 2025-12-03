"""
BERT Teacher Model for Sentiment Analysis
Fine-tunes BERT-base for binary sentiment classification with intermediate layer access
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel, BertConfig
from typing import Dict, List, Tuple, Optional
import os


class BERTTeacher(nn.Module):
    """
    BERT-based teacher model for sentiment analysis.
    Exposes intermediate layer representations for layer-wise distillation.
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        dropout_prob: float = 0.1
    ):
        """
        Args:
            model_name: Pre-trained BERT model name
            num_labels: Number of output classes (2 for binary sentiment)
            dropout_prob: Dropout probability for classifier
        """
        super().__init__()
        
        self.bert = BertModel.from_pretrained(
            model_name,
            output_hidden_states=True  # Enable intermediate layer outputs
        )
        self.config = self.bert.config
        self.hidden_size = self.config.hidden_size  # 768 for bert-base
        self.num_hidden_layers = self.config.num_hidden_layers  # 12 for bert-base
        
        # Classification head
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
        # Layers to use for distillation (evenly spaced through network)
        # Use layers 3, 6, 9, 12 for 4 distillation points
        self.distillation_layers = [3, 6, 9, 12]
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_hidden_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through BERT teacher.
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            return_hidden_states: Whether to return intermediate representations
            
        Returns:
            Dictionary with 'logits' and optionally 'hidden_states'
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation for classification
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)  # [batch_size, num_labels]
        
        result = {"logits": logits}
        
        if return_hidden_states:
            # Get hidden states from selected distillation layers
            # outputs.hidden_states[0] is embedding, [1] is layer 1, etc.
            all_hidden_states = outputs.hidden_states
            
            distill_hidden_states = []
            for layer_idx in self.distillation_layers:
                # Get [CLS] token representation from this layer
                layer_output = all_hidden_states[layer_idx][:, 0, :]  # [batch_size, hidden_size]
                distill_hidden_states.append(layer_output)
            
            result["hidden_states"] = distill_hidden_states
        
        return result
    
    def get_model_size(self) -> int:
        """Returns the number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())
    
    def get_model_size_mb(self) -> float:
        """Returns the model size in megabytes."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        return param_size / (1024 * 1024)
    
    def save_model(self, path: str):
        """Save model weights and config."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "hidden_size": self.hidden_size,
                "num_hidden_layers": self.num_hidden_layers,
                "distillation_layers": self.distillation_layers
            }
        }, path)
        print(f"Teacher model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str, model_name: str = "bert-base-uncased") -> "BERTTeacher":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(model_name=model_name)
        model.load_state_dict(checkpoint["state_dict"])
        return model


def train_teacher(
    model: BERTTeacher,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    device: str = "cuda",
    save_path: Optional[str] = None
) -> Dict[str, List[float]]:
    """
    Fine-tune BERT teacher on sentiment analysis task.
    
    Args:
        model: BERT teacher model
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        learning_rate: Learning rate for AdamW optimizer
        device: Device to train on
        save_path: Path to save best model
        
    Returns:
        Dictionary with training history
    """
    from tqdm import tqdm
    
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            logits = outputs["logits"]
            
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({"loss": loss.item(), "acc": train_correct / train_total})
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(input_ids, attention_mask)
                logits = outputs["logits"]
                
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc and save_path:
            best_val_acc = val_acc
            model.save_model(save_path)
            print(f"  New best model saved! (Val Acc: {val_acc:.4f})")
    
    return history


if __name__ == "__main__":
    # Test teacher model
    print("Creating BERT teacher model...")
    teacher = BERTTeacher()
    
    print(f"\nModel Statistics:")
    print(f"  Parameters: {teacher.get_model_size():,}")
    print(f"  Size: {teacher.get_model_size_mb():.2f} MB")
    print(f"  Hidden size: {teacher.hidden_size}")
    print(f"  Num layers: {teacher.num_hidden_layers}")
    print(f"  Distillation layers: {teacher.distillation_layers}")
    
    # Test forward pass
    batch_size = 2
    seq_length = 128
    dummy_input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    dummy_attention_mask = torch.ones(batch_size, seq_length)
    
    outputs = teacher(dummy_input_ids, dummy_attention_mask, return_hidden_states=True)
    
    print(f"\nOutput shapes:")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Hidden states: {len(outputs['hidden_states'])} layers")
    for i, hs in enumerate(outputs['hidden_states']):
        print(f"    Layer {teacher.distillation_layers[i]}: {hs.shape}")

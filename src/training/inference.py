"""Inference utilities for AFL-SNN."""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Union


class AFL_SNN_Predictor:
    """Wrapper for inference with AFL-SNN models."""
    
    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = 'cpu',
        checkpoint_path: Optional[Path] = None,
    ):
        """
        Initialize predictor.
        
        Args:
            model: AFL-SNN model instance.
            device: Computation device.
            checkpoint_path: Path to saved model weights. If provided, will load.
        """
        self.device = torch.device(device) if isinstance(device, str) else device
        self.model = model.to(self.device)
        
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)
    
    def load_checkpoint(self, path: Path):
        """Load model weights from checkpoint."""
        state_dict = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state_dict)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions on input features.
        
        Args:
            x: Input tensor of shape [B, T, F].
        
        Returns:
            Logits of shape [B, num_classes].
        """
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            logits = self.model(x)
        return logits.cpu()
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input tensor of shape [B, T, F].
        
        Returns:
            Probabilities of shape [B, num_classes].
        """
        logits = self.predict(x)
        return torch.softmax(logits, dim=1)
    
    def predict_class(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predicted class labels.
        
        Args:
            x: Input tensor of shape [B, T, F].
        
        Returns:
            Class indices of shape [B].
        """
        logits = self.predict(x)
        return torch.argmax(logits, dim=1)

"""Batch prediction utilities for AFL-SNN."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, List
import numpy as np


class BatchPredictor:
    """Batch prediction on large datasets."""
    
    def __init__(self, model: nn.Module, device: torch.device = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def predict_on_dataloader(
        self,
        dataloader: DataLoader,
        return_targets: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make predictions on entire dataloader.
        
        Returns:
            (logits, probabilities, predictions) or (logits, probabilities, predictions, targets)
        """
        all_logits = []
        all_targets = [] if return_targets else None
        
        with torch.no_grad():
            for batch in dataloader:
                if return_targets:
                    x, y = batch
                    all_targets.append(y.cpu().numpy())
                else:
                    x = batch
                
                x = x.to(self.device)
                logits = self.model(x)
                all_logits.append(logits.cpu().numpy())
        
        logits = np.concatenate(all_logits, axis=0)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        preds = np.argmax(logits, axis=1)
        
        if return_targets:
            targets = np.concatenate(all_targets, axis=0)
            return logits, probs, preds, targets
        
        return logits, probs, preds
    
    def predict_batch(self, x: torch.Tensor) -> dict:
        """Make prediction on single batch."""
        x = x.to(self.device)
        with torch.no_grad():
            logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        
        return {
            'logits': logits.cpu(),
            'probabilities': probs.cpu(),
            'predictions': preds.cpu(),
        }


class RollingAverageTracker:
    """Track exponential moving average of metrics."""
    
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.value = 0.0
        self.initialized = False
    
    def update(self, x: float):
        """Update with new value."""
        if not self.initialized:
            self.value = x
            self.initialized = True
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
    
    def get(self) -> float:
        """Get current value."""
        return self.value
    
    def reset(self):
        """Reset tracker."""
        self.value = 0.0
        self.initialized = False


class ConfusionMatrixTracker:
    """Track confusion matrix for multi-class classification."""
    
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.matrix = np.zeros((num_classes, num_classes))
    
    def update(self, preds: np.ndarray, targets: np.ndarray):
        """Update confusion matrix."""
        assert len(preds) == len(targets)
        for pred, target in zip(preds, targets):
            self.matrix[target, pred] += 1
    
    def get_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        return self.matrix.copy()
    
    def get_metrics(self) -> dict:
        """Compute metrics from confusion matrix."""
        cm = self.matrix
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        tn = cm.sum() - (tp + fp + fn)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': tp.sum() / cm.sum() if cm.sum() > 0 else 0.0,
        }
    
    def reset(self):
        """Reset confusion matrix."""
        self.matrix = np.zeros((self.num_classes, self.num_classes))

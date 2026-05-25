"""Evaluation utilities for AFL-SNN."""

import torch
import torch.nn as nn
from typing import Tuple


def evaluate_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    criterion: nn.Module = None,
) -> Tuple[float, float]:
    """
    Evaluate model on test data.
    
    Args:
        model: Neural network model to evaluate.
        data_loader: DataLoader for evaluation data.
        device: Computation device (cpu or cuda).
        criterion: Loss function. If None, uses CrossEntropyLoss.
    
    Returns:
        Tuple of (average_loss, accuracy).
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            
            logits = model(x)
            loss = criterion(logits, y)
            
            preds = torch.argmax(logits, dim=1)
            correct = (preds == y).float().sum().item()
            
            total_loss += loss.item() * x.size(0)
            total_correct += correct
            total_samples += x.size(0)
    
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    
    return avg_loss, accuracy

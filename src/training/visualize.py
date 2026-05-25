"""Visualization utilities for AFL-SNN."""

import torch
import numpy as np
from typing import List, Optional


class ModelVisualizer:
    """Utilities for model analysis and visualization."""
    
    @staticmethod
    def count_parameters(model) -> dict:
        """
        Count trainable and non-trainable parameters.
        
        Args:
            model: PyTorch model.
        
        Returns:
            Dict with parameter counts.
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable = total_params - trainable
        
        return {
            'total': total_params,
            'trainable': trainable,
            'non_trainable': non_trainable,
        }
    
    @staticmethod
    def get_layer_info(model) -> List[dict]:
        """
        Get detailed layer information.
        
        Args:
            model: PyTorch model.
        
        Returns:
            List of layer info dicts.
        """
        layers = []
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:
                layer_info = {
                    'name': name,
                    'type': module.__class__.__name__,
                    'params': sum(p.numel() for p in module.parameters()),
                }
                layers.append(layer_info)
        return layers
    
    @staticmethod
    def print_model_summary(model):
        """Print model architecture summary."""
        print('=' * 60)
        print(f'Model: {model.__class__.__name__}')
        print('=' * 60)
        
        params = ModelVisualizer.count_parameters(model)
        print(f'Total parameters:      {params["total"]:,}')
        print(f'Trainable parameters:  {params["trainable"]:,}')
        print(f'Non-trainable:         {params["non_trainable"]:,}')
        print('=' * 60)
        print()
        print(model)
        print('=' * 60)


class TrainingVisualizer:
    """Utilities for tracking training progress."""
    
    def __init__(self):
        """Initialize tracker."""
        self.history = {
            'round': [],
            'client_id': [],
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'global_val_loss': [],
            'global_val_acc': [],
        }
    
    def log_client_round(
        self,
        round_num: int,
        client_id: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
    ):
        """Log client training statistics."""
        self.history['round'].append(round_num)
        self.history['client_id'].append(client_id)
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
    
    def log_global_round(
        self,
        round_num: int,
        global_val_loss: float,
        global_val_acc: float,
    ):
        """Log global model statistics."""
        self.history['global_val_loss'].append(global_val_loss)
        self.history['global_val_acc'].append(global_val_acc)
    
    def get_history(self) -> dict:
        """Get full training history."""
        return self.history
    
    def summary(self):
        """Print training summary."""
        if not self.history['train_loss']:
            print('No training history available')
            return
        
        print('\nTraining Summary:')
        print(f"  Rounds:             {len(self.history['global_val_loss'])}")
        print(f"  Best global val acc: {max(self.history['global_val_acc']):.4f}")
        print(f"  Final global val acc:{self.history['global_val_acc'][-1]:.4f}")

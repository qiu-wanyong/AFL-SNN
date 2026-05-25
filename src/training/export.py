"""Model export utilities for AFL-SNN."""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any


class ModelExporter:
    """Export models to different formats."""
    
    @staticmethod
    def save_checkpoint(
        model: nn.Module,
        optimizer: torch.optim.Optimizer = None,
        config: Dict[str, Any] = None,
        path: Path = None,
        epoch: int = 0,
    ):
        """
        Save checkpoint with model state, optimizer, and config.
        
        Args:
            model: Model to save.
            optimizer: Optional optimizer state.
            config: Optional configuration dict.
            path: Save path.
            epoch: Current epoch number.
        """
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if config is not None:
            checkpoint['config'] = config
        
        path = Path(path) if path is not None else Path('checkpoint.pth')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        return path
    
    @staticmethod
    def load_checkpoint(model: nn.Module, path: Path, device: torch.device = 'cpu'):
        """Load checkpoint into model."""
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        info = {
            'epoch': checkpoint.get('epoch', 0),
            'config': checkpoint.get('config', None),
        }
        return model, info
    
    @staticmethod
    def export_onnx(
        model: nn.Module,
        input_shape: tuple,
        path: Path = None,
        opset_version: int = 11,
    ):
        """
        Export model to ONNX format.
        
        Args:
            model: Model to export.
            input_shape: Input tensor shape (e.g., (1, 32, 40)).
            path: Export path.
            opset_version: ONNX opset version.
        """
        path = Path(path) if path is not None else Path('model.onnx')
        dummy_input = torch.randn(1, *input_shape)
        torch.onnx.export(
            model,
            dummy_input,
            path,
            opset_version=opset_version,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        )
        return path
    
    @staticmethod
    def export_jit(model: nn.Module, path: Path = None) -> Path:
        """Export model as torchscript."""
        path = Path(path) if path is not None else Path('model.pt')
        traced = torch.jit.script(model)
        traced.save(path)
        return path


class DistributedTrainingHelper:
    """Utilities for distributed training setup."""
    
    @staticmethod
    def is_distributed() -> bool:
        """Check if running in distributed mode."""
        return torch.distributed.is_available() and torch.distributed.is_initialized()
    
    @staticmethod
    def get_rank() -> int:
        """Get current process rank."""
        if DistributedTrainingHelper.is_distributed():
            return torch.distributed.get_rank()
        return 0
    
    @staticmethod
    def get_world_size() -> int:
        """Get total number of processes."""
        if DistributedTrainingHelper.is_distributed():
            return torch.distributed.get_world_size()
        return 1
    
    @staticmethod
    def should_log() -> bool:
        """Check if current process should log."""
        return DistributedTrainingHelper.get_rank() == 0

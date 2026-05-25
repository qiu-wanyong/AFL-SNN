"""Data augmentation utilities for AFL-SNN."""

import torch
import torch.nn as nn


class AudioAugmentation:
    """Time-series audio feature augmentation."""
    
    @staticmethod
    def time_shift(x: torch.Tensor, shift_range: int = 2) -> torch.Tensor:
        """
        Random time shift augmentation.
        
        Args:
            x: Input tensor of shape [T, F].
            shift_range: Maximum shift in timesteps.
        
        Returns:
            Shifted tensor.
        """
        if shift_range == 0:
            return x
        shift = torch.randint(-shift_range, shift_range + 1, (1,)).item()
        if shift > 0:
            return torch.cat([torch.zeros(shift, x.shape[1]), x[:-shift]], dim=0)
        elif shift < 0:
            return torch.cat([x[-shift:], torch.zeros(-shift, x.shape[1])], dim=0)
        return x
    
    @staticmethod
    def gaussian_noise(x: torch.Tensor, std: float = 0.01) -> torch.Tensor:
        """
        Add Gaussian noise augmentation.
        
        Args:
            x: Input tensor of shape [T, F].
            std: Standard deviation of noise.
        
        Returns:
            Noisy tensor.
        """
        noise = torch.randn_like(x) * std
        return x + noise
    
    @staticmethod
    def time_mask(x: torch.Tensor, mask_width: int = 3) -> torch.Tensor:
        """
        Random time masking augmentation.
        
        Args:
            x: Input tensor of shape [T, F].
            mask_width: Width of mask in timesteps.
        
        Returns:
            Masked tensor.
        """
        x = x.clone()
        if mask_width > 0 and x.shape[0] > mask_width:
            start = torch.randint(0, x.shape[0] - mask_width + 1, (1,)).item()
            x[start:start + mask_width] = 0
        return x
    
    @staticmethod
    def feature_mask(x: torch.Tensor, mask_width: int = 2) -> torch.Tensor:
        """
        Random feature masking augmentation.
        
        Args:
            x: Input tensor of shape [T, F].
            mask_width: Width of mask in features.
        
        Returns:
            Masked tensor.
        """
        x = x.clone()
        if mask_width > 0 and x.shape[1] > mask_width:
            start = torch.randint(0, x.shape[1] - mask_width + 1, (1,)).item()
            x[:, start:start + mask_width] = 0
        return x


class AugmentationPipeline:
    """Chained augmentations."""
    
    def __init__(self, augmentations=None, p: float = 0.5):
        """
        Initialize pipeline.
        
        Args:
            augmentations: List of augmentation functions.
            p: Probability of applying each augmentation.
        """
        self.augmentations = augmentations or []
        self.p = p
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pipeline."""
        for aug in self.augmentations:
            if torch.rand(1).item() < self.p:
                x = aug(x)
        return x

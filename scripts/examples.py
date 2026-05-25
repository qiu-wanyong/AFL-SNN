#!/usr/bin/env python
"""Example script demonstrating key AFL-SNN features."""

import torch
from pathlib import Path

from src.models.snn import AFL_SNN
from src.data.dataset import HeartSoundDataset
from src.data.augmentation import AudioAugmentation, AugmentationPipeline
from src.training.trainer import FederatedTrainer
from src.training.utils import set_seed
from src.training.inference import AFL_SNN_Predictor
from src.training.visualize import ModelVisualizer
from src.training.metrics import BatchPredictor, ConfusionMatrixTracker


def example_1_basic_model():
    """Example 1: Create and use basic model."""
    print('\n' + '='*60)
    print('Example 1: Basic Model')
    print('='*60)
    
    model = AFL_SNN(
        input_channels=1,
        time_steps=32,
        features=40,
        hidden_channels=32,
        num_classes=2,
    )
    
    # Model summary
    ModelVisualizer.print_model_summary(model)
    
    # Forward pass
    x = torch.randn(4, 32, 40)
    y = model(x)
    print(f'Output shape: {y.shape}')


def example_2_data_augmentation():
    """Example 2: Data augmentation."""
    print('\n' + '='*60)
    print('Example 2: Data Augmentation')
    print('='*60)
    
    # Create sample data
    x = torch.randn(32, 40)
    print(f'Original shape: {x.shape}')
    
    # Apply augmentations
    x_shifted = AudioAugmentation.time_shift(x, shift_range=2)
    x_noisy = AudioAugmentation.gaussian_noise(x, std=0.01)
    x_masked = AudioAugmentation.time_mask(x, mask_width=3)
    
    print('Applied augmentations:')
    print('  ✓ Time shift')
    print('  ✓ Gaussian noise')
    print('  ✓ Time mask')
    
    # Pipeline
    pipeline = AugmentationPipeline(
        augmentations=[
            lambda x: AudioAugmentation.time_shift(x, 1),
            lambda x: AudioAugmentation.gaussian_noise(x, 0.01),
        ],
        p=0.8,
    )
    x_augmented = pipeline(x)
    print(f'Pipeline output shape: {x_augmented.shape}')


def example_3_federated_training():
    """Example 3: Federated training."""
    print('\n' + '='*60)
    print('Example 3: Federated Training')
    print('='*60)
    
    device = torch.device('cpu')
    set_seed(42)
    
    config = {
        'model': {
            'input_channels': 1,
            'time_steps': 32,
            'features': 40,
            'hidden_channels': 16,
            'num_classes': 2,
            'threshold': 1.0,
            'decay': 0.25,
            'adaptive_threshold': True,
        },
        'federated': {
            'rounds': 2,
            'clients': 2,
            'local_epochs': 1,
            'batch_size': 16,
            'lr': 0.001,
            'momentum': 0.9,
            'weight_decay': 1e-4,
            'adapter_alpha': 0.5,
        },
        'training': {
            'seed': 42,
            'validation_split': 0.2,
            'synthetic_samples_per_client': 64,
        }
    }
    
    # Create datasets
    client_datasets = []
    for i in range(config['federated']['clients']):
        ds = HeartSoundDataset(
            num_samples=config['training']['synthetic_samples_per_client'],
            time_steps=config['model']['time_steps'],
            features=config['model']['features'],
            synthetic=True,
            seed=42 + i,
        )
        client_datasets.append(ds)
    
    # Train
    trainer = FederatedTrainer(config=config, device=device)
    print('Training...')
    trainer.fit(client_datasets)


def example_4_inference():
    """Example 4: Model inference."""
    print('\n' + '='*60)
    print('Example 4: Inference')
    print('='*60)
    
    # Create and initialize model
    model = AFL_SNN(hidden_channels=16, num_classes=2)
    predictor = AFL_SNN_Predictor(model=model, device='cpu')
    
    # Sample data
    x = torch.randn(8, 32, 40)
    
    # Predictions
    logits = predictor.predict(x)
    probs = predictor.predict_proba(x)
    classes = predictor.predict_class(x)
    
    print(f'Input shape:         {x.shape}')
    print(f'Logits shape:        {logits.shape}')
    print(f'Probabilities shape: {probs.shape}')
    print(f'Classes shape:       {classes.shape}')
    print(f'Sample predictions:  {classes.tolist()}')


def example_5_metrics():
    """Example 5: Metrics and tracking."""
    print('\n' + '='*60)
    print('Example 5: Metrics Tracking')
    print('='*60)
    
    from torch.utils.data import DataLoader
    
    # Create model and data
    model = AFL_SNN(hidden_channels=16)
    dataset = HeartSoundDataset(num_samples=32, synthetic=True)
    loader = DataLoader(dataset, batch_size=8)
    
    # Batch predictor
    predictor = BatchPredictor(model, device='cpu')
    logits, probs, preds, targets = predictor.predict_on_dataloader(loader)
    
    print(f'Total predictions:   {len(preds)}')
    print(f'Accuracy:            {(preds == targets).mean():.4f}')
    
    # Confusion matrix
    cm_tracker = ConfusionMatrixTracker(num_classes=2)
    cm_tracker.update(preds, targets)
    
    metrics = cm_tracker.get_metrics()
    print(f'Precision:           {metrics["precision"].mean():.4f}')
    print(f'Recall:              {metrics["recall"].mean():.4f}')
    print(f'F1 Score:            {metrics["f1"].mean():.4f}')


if __name__ == '__main__':
    print('AFL-SNN Examples')
    print('=' * 60)
    
    example_1_basic_model()
    example_2_data_augmentation()
    example_3_federated_training()
    example_4_inference()
    example_5_metrics()
    
    print('\n' + '='*60)
    print('All examples completed!')
    print('='*60)

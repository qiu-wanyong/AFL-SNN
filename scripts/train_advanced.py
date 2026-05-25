#!/usr/bin/env python
"""Advanced training script with full feature support."""

import argparse
import torch
from pathlib import Path

from src.training.trainer import FederatedTrainer
from src.training.utils import set_seed
from src.training.visualize import TrainingVisualizer, ModelVisualizer
from src.training.config import ConfigBuilder
from src.data.dataset import HeartSoundDataset


def main():
    parser = argparse.ArgumentParser(description='Advanced AFL-SNN training')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='outputs')
    parser.add_argument('--no-save', action='store_true', help='Do not save model')
    args = parser.parse_args()

    # Setup
    device = torch.device(args.device)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Load config
    try:
        cfg = ConfigBuilder.load_config(args.config)
    except FileNotFoundError:
        print(f'Config file not found: {args.config}')
        print('Using default configuration...')
        cfg = ConfigBuilder.create_default_config()

    print('=' * 70)
    print('AFL-SNN Federated Training')
    print('=' * 70)
    print(f'Device:     {device}')
    print(f'Rounds:     {cfg["federated"]["rounds"]}')
    print(f'Clients:    {cfg["federated"]["clients"]}')
    print(f'Batch size: {cfg["federated"]["batch_size"]}')
    print('=' * 70)

    # Create synthetic datasets
    client_datasets = []
    for i in range(cfg['federated']['clients']):
        dataset = HeartSoundDataset(
            num_samples=cfg['training']['synthetic_samples_per_client'],
            time_steps=cfg['model']['time_steps'],
            features=cfg['model']['features'],
            synthetic=True,
            seed=args.seed + i,
        )
        client_datasets.append(dataset)

    # Create trainer
    trainer = FederatedTrainer(config=cfg, device=device)
    
    # Print model summary
    print()
    ModelVisualizer.print_model_summary(trainer.global_model)
    print()

    # Train
    print('Starting federated training...')
    trainer.fit(client_datasets)

    # Save model
    if not args.no_save:
        save_path = output_dir / cfg['training']['save_model_path']
        trainer.save_global_model(save_path)
        print(f'Model saved to: {save_path}')

    print()
    print('=' * 70)
    print('Training Complete!')
    print('=' * 70)


if __name__ == '__main__':
    main()

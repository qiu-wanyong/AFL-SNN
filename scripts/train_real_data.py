#!/usr/bin/env python
"""Training script for real heart sound datasets."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from src.training.trainer import FederatedTrainer
from src.training.utils import set_seed
from src.training.visualize import ModelVisualizer
from src.training.config import ConfigBuilder
from src.data.dataset import HeartSoundDataset
from src.data.real_dataset import RealHeartSoundDatasetBuilder


def main():
    parser = argparse.ArgumentParser(description='Train AFL-SNN on real heart sound data')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='outputs')
    parser.add_argument('--dataset-root', type=str, default='datasets')
    parser.add_argument('--rounds', type=int, default=None, help='Override number of federated rounds')
    parser.add_argument('--local-epochs', type=int, default=None, help='Override number of local epochs')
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
    
    # Update config for real dataset
    cfg['training']['synthetic_clients'] = False
    if args.rounds is not None:
        cfg['federated']['rounds'] = args.rounds
    if args.local_epochs is not None:
        cfg['federated']['local_epochs'] = args.local_epochs

    print('=' * 70)
    print('AFL-SNN Federated Training - Real Heart Sound Data')
    print('=' * 70)
    print(f'Device:     {device}')
    print(f'Dataset:    {args.dataset_root}')
    print(f'Rounds:     {cfg["federated"]["rounds"]}')
    print(f'Clients:    {cfg["federated"]["clients"]}')
    print(f'Batch size: {cfg["federated"]["batch_size"]}')
    print('=' * 70)

    # Build datasets
    print('\nBuilding dataset from WAV files...')
    builder = RealHeartSoundDatasetBuilder(args.dataset_root)
    
    # Print dataset info
    info = builder.save_dataset_info(output_dir / 'dataset_info.json')
    print('\nDataset Information:')
    for dataset_name, dataset_info in info['datasets'].items():
        print(f'  {dataset_name}: {dataset_info["num_samples"]} samples')
    print(f'Total samples: {info["total_samples"]}')
    
    print('\nClass Distribution:')
    for dataset_name, class_info in info['class_distribution'].items():
        counts = class_info.get('labels', {})
        print(
            f'  {dataset_name}: total={class_info["count"]}, '
            f'positive=0({counts.get(0, 0)}), negative=1({counts.get(1, 0)})'
        )

    # Create federated datasets
    client_data, test_data = builder.build_federated_datasets(test_split=0.2)
    
    print(f'\nCreated {len(client_data)} federated clients')

    # Create dataset objects for each client
    client_datasets = []
    for client_id, (file_paths, labels) in enumerate(client_data):
        print(f'  Client {client_id}: {len(file_paths)} training samples')
        dataset = HeartSoundDataset(
            data_paths=file_paths,
            labels=labels,
            time_steps=cfg['model']['time_steps'],
            features=cfg['model']['features'],
            synthetic=False,
            seed=args.seed + client_id,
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

    # Evaluate on test set
    print('\n' + '='*70)
    print('Testing on held-out test set...')
    print('='*70)
    
    test_dataset = HeartSoundDataset(
        data_paths=test_data[0],
        labels=test_data[1],
        time_steps=cfg['model']['time_steps'],
        features=cfg['model']['features'],
        synthetic=False,
    )
    
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_dataset, batch_size=cfg['federated']['batch_size'])
    
    from src.training.metrics import BatchPredictor, ConfusionMatrixTracker
    predictor = BatchPredictor(trainer.global_model, device=device)
    logits, probs, preds, targets = predictor.predict_on_dataloader(test_loader)
    
    cm = ConfusionMatrixTracker(num_classes=2)
    cm.update(preds, targets)
    metrics = cm.get_metrics()
    
    print(f'\nTest Set Results:')
    print(f'  Accuracy:  {metrics["accuracy"]:.4f}')
    print(f'  Precision: {metrics["precision"].mean():.4f}')
    print(f'  Recall:    {metrics["recall"].mean():.4f}')
    print(f'  F1-Score:  {metrics["f1"].mean():.4f}')

    # Save results
    results = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision'].mean()),
        'recall': float(metrics['recall'].mean()),
        'f1': float(metrics['f1'].mean()),
        'precision_per_class': metrics['precision'].tolist(),
        'recall_per_class': metrics['recall'].tolist(),
        'f1_per_class': metrics['f1'].tolist(),
    }
    
    import json
    with open(output_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save model
    if not args.no_save:
        save_path = output_dir / cfg['training']['save_model_path']
        trainer.save_global_model(save_path)
        print(f'\nModel saved to: {save_path}')

    print('\n' + '='*70)
    print('Training Complete!')
    print('='*70)


if __name__ == '__main__':
    main()

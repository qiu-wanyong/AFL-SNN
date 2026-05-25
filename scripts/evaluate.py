#!/usr/bin/env python
"""Quick evaluation script for AFL-SNN models."""

import argparse
import torch
from pathlib import Path

from src.models.snn import AFL_SNN
from src.data.dataset import HeartSoundDataset
from src.training.evaluate import evaluate_model


def main():
    parser = argparse.ArgumentParser(description='Evaluate AFL-SNN model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data-path', type=str, help='Path to evaluation data')
    parser.add_argument('--num-samples', type=int, default=128, help='Number of synthetic samples')
    parser.add_argument('--time-steps', type=int, default=32, help='Time steps')
    parser.add_argument('--features', type=int, default=40, help='Feature dimension')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--device', type=str, default='cpu', help='Device: cpu or cuda')
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    # Load model
    model = AFL_SNN(
        input_channels=1,
        time_steps=args.time_steps,
        features=args.features,
        hidden_channels=32,
        num_classes=2,
        threshold=1.0,
        decay=0.25,
        adaptive_threshold=True,
    ).to(device)
    
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    
    # Create or load dataset
    if args.data_path:
        raise NotImplementedError('File-based evaluation not yet implemented')
    else:
        dataset = HeartSoundDataset(
            num_samples=args.num_samples,
            time_steps=args.time_steps,
            features=args.features,
            synthetic=True,
        )
    
    # Create dataloader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    # Evaluate
    avg_loss, accuracy = evaluate_model(model, loader, device)
    print(f'Evaluation Results:')
    print(f'  Loss:     {avg_loss:.4f}')
    print(f'  Accuracy: {accuracy:.4f}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Quick inference script for AFL-SNN models."""

import argparse
import torch
from pathlib import Path

from src.models.snn import AFL_SNN
from src.training.inference import AFL_SNN_Predictor


def main():
    parser = argparse.ArgumentParser(description='Run inference with AFL-SNN model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--time-steps', type=int, default=32, help='Time steps')
    parser.add_argument('--features', type=int, default=40, help='Feature dimension')
    parser.add_argument('--device', type=str, default='cpu', help='Device: cpu or cuda')
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    # Create model
    model = AFL_SNN(
        input_channels=1,
        time_steps=args.time_steps,
        features=args.features,
        hidden_channels=32,
        num_classes=2,
        threshold=1.0,
        decay=0.25,
        adaptive_threshold=True,
    )
    
    # Create predictor
    predictor = AFL_SNN_Predictor(
        model=model,
        device=device,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
    )
    
    # Example inference: random input
    x = torch.randn(2, args.time_steps, args.features)
    
    logits = predictor.predict(x)
    probs = predictor.predict_proba(x)
    classes = predictor.predict_class(x)
    
    print('Inference Results:')
    print(f'  Logits shape:        {logits.shape}')
    print(f'  Probabilities shape: {probs.shape}')
    print(f'  Predicted classes:   {classes.tolist()}')
    print(f'  Sample probabilities:\n{probs[0]}')


if __name__ == '__main__':
    main()

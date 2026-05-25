# AFL-SNN

**Adaptive Federated Spiking Neural Networks (AFL-SNN)** for Abnormal Heart Sound Detection

This is a complete PyTorch implementation of AFL-SNN, a novel federated learning approach combining adaptive threshold spiking neural networks with federated averaging for distributed heart sound classification. The implementation includes:

- **Adaptive LIF Neurons**: Spiking neural units with learnable, adaptive firing thresholds
- **Surrogate Gradient Method**: Efficient backpropagation through spike functions using smooth approximations
- **Federated Learning**: Multi-client collaborative training with server-side aggregation
- **Adaptive Aggregation Strategy**: Client prioritization based on validation loss and dataset size

## Features

✅ Modular architecture following best practices  
✅ Complete federated learning pipeline (server + client)  
✅ Synthetic data generation for quick testing  
✅ Flexible configuration via YAML  
✅ Model checkpointing and inference utilities  
✅ Comprehensive training visualization  

## Project Structure

```
AFL-SNN/
├── src/
│   ├── data/                 # Dataset loading and augmentation
│   │   ├── dataset.py        # HeartSoundDataset class
│   │   └── augmentation.py   # Data augmentation utilities
│   ├── models/
│   │   └── snn.py           # AFL_SNN core architecture
│   ├── federated/           # Federated learning components
│   │   ├── client.py        # FedClient training
│   │   ├── server.py        # FederatedServer aggregation
│   │   └── strategy.py      # AdaptiveFedAvg aggregation strategy
│   └── training/            # Training orchestration
│       ├── trainer.py       # FederatedTrainer main loop
│       ├── config.py        # Configuration utilities
│       ├── utils.py         # Helper functions
│       ├── evaluate.py      # Evaluation utilities
│       ├── inference.py     # Inference wrapper
│       └── visualize.py     # Training visualization
├── scripts/
│   ├── train.py            # Main training script
│   ├── evaluate.py         # Model evaluation
│   └── inference.py        # Inference example
├── configs/
│   └── default.yaml        # Default hyperparameters
├── tests/
│   └── test_project.py     # Basic unit tests
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

```bash
# Clone and enter directory
cd AFL-SNN

# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\activate

# Or activate (Linux/Mac)
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Training with Default Config

```bash
python scripts/train.py --config configs/default.yaml
```

This trains on synthetic data (2 clients, 5 federated rounds) and saves the model to `model_checkpoint.pth`.

### 2. Custom Configuration

Create `my_config.yaml`:

```yaml
model:
  hidden_channels: 64
  num_classes: 2
  adaptive_threshold: true

federated:
  rounds: 10
  clients: 5
  local_epochs: 3
  lr: 0.001
  adapter_alpha: 0.5

training:
  synthetic_samples_per_client: 512
```

Run:

```bash
python scripts/train.py --config my_config.yaml
```

### 3. Model Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint model_checkpoint.pth \
    --batch-size 32
```

### 4. Inference

```bash
python scripts/inference.py --checkpoint model_checkpoint.pth
```

## Usage Examples

### Basic Model Usage

```python
import torch
from src.models.snn import AFL_SNN

# Create model
model = AFL_SNN(
    input_channels=1,
    time_steps=32,
    features=40,
    hidden_channels=32,
    num_classes=2,
    threshold=1.0,
    decay=0.25,
    adaptive_threshold=True,
)

# Forward pass
x = torch.randn(8, 32, 40)  # [batch, time_steps, features]
logits = model(x)            # [batch, num_classes]
print(logits.shape)          # torch.Size([8, 2])
```

### Federated Training

```python
from src.training.trainer import FederatedTrainer
from src.data.dataset import HeartSoundDataset
from src.training.utils import set_seed
import torch

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
set_seed(42)

config = {
    'model': {
        'input_channels': 1,
        'time_steps': 32,
        'features': 40,
        'hidden_channels': 32,
        'num_classes': 2,
        'threshold': 1.0,
        'decay': 0.25,
        'adaptive_threshold': True,
    },
    'federated': {
        'rounds': 5,
        'clients': 3,
        'local_epochs': 2,
        'batch_size': 32,
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'adapter_alpha': 0.5,
    },
    'training': {
        'seed': 42,
        'validation_split': 0.2,
        'synthetic_samples_per_client': 256,
    }
}

# Create client datasets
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
trainer.fit(client_datasets)

# Save
from pathlib import Path
trainer.save_global_model(Path('my_model.pth'))
```

### Custom Inference

```python
from src.training.inference import AFL_SNN_Predictor
from src.models.snn import AFL_SNN
import torch
from pathlib import Path

model = AFL_SNN(...)
predictor = AFL_SNN_Predictor(
    model=model,
    device='cpu',
    checkpoint_path=Path('model_checkpoint.pth')
)

# Make predictions
x = torch.randn(4, 32, 40)
logits = predictor.predict(x)           # [4, 2]
probs = predictor.predict_proba(x)      # [4, 2] (softmax)
classes = predictor.predict_class(x)    # [4] (class indices)
```

## Model Architecture

### Spiking Neural Network (SNN)

The AFL_SNN combines:

1. **CNN Backbone**: 2-layer convolutional feature extractor
2. **Adaptive LIF Layer**: Leaky Integrate-and-Fire neurons with dynamically adjusted thresholds
3. **Classifier**: 2-layer MLP for final classification

### LIF Neuron Dynamics

$$V(t+1) = V(t) \cdot \tau + I(t)$$
$$S(t) = \begin{cases} 1 & \text{if } V(t) > \theta(t) \\ 0 & \text{otherwise} \end{cases}$$
$$\theta(t) = \theta_0 + \alpha \cdot \text{mean}(S(t))$$

Where:
- $V(t)$: membrane potential
- $\tau$: decay rate (default 0.25)
- $I(t)$: input current
- $\theta(t)$: adaptive threshold
- $S(t)$: spike output
- $\alpha$: adaptation rate

### Surrogate Gradient

Spike function uses smooth surrogate during backpropagation:

$$\frac{dS}{dV} = \text{slope} \cdot e^{-\text{slope} \cdot |V|}$$

## Federated Learning Strategy

### Adaptive FedAvg

Server-side aggregation prioritizes clients based on:

1. **Validation Loss**: Lower loss indicates better model fit
2. **Dataset Size**: Larger contributions have higher weight
3. **Weighting**: $w_i = \alpha \cdot P_{\text{loss}}(i) + (1-\alpha) \cdot P_{\text{size}}(i)$

Where $\alpha = 0.5$ (configurable via `adapter_alpha`).

## Using Real Data

Replace the synthetic dataset with your own:

```python
from src.data.dataset import HeartSoundDataset

# Point to your feature files (npy, npz, pt, or pth)
dataset = HeartSoundDataset(
    data_paths=[
        'features/patient_001.npy',
        'features/patient_002.npy',
        # ...
    ],
    labels=[0, 1, ...],  # abnormal=1, normal=0
    time_steps=32,
    features=40,
    synthetic=False,
)
```

## Configuration Guide

### Model Hyperparameters

- `input_channels`: 1 for mono audio features
- `time_steps`: Temporal length of feature sequence
- `features`: Feature dimension (e.g., 40 for MFCC)
- `hidden_channels`: Intermediate channel dimensions
- `threshold`: Initial LIF firing threshold
- `decay`: Membrane potential decay rate (0.0-1.0)
- `adaptive_threshold`: Enable dynamic threshold adjustment

### Federated Parameters

- `rounds`: Number of federated training rounds
- `clients`: Number of participating clients
- `local_epochs`: Local training epochs per client
- `batch_size`: Client batch size
- `lr`: Learning rate
- `momentum`: SGD momentum (0.9 typical)
- `weight_decay`: L2 regularization
- `adapter_alpha`: Adaptive aggregation weight for loss-based prioritization (0.5 = balanced)

## Testing

Run basic unit tests:

```bash
python tests/test_project.py
```

## License

MIT License - See LICENSE file

## Citation

If you use this code in your research, please cite:

```bibtex
@article{afl-snn-2026,
  title={AFL-SNN: Adaptive Federated Spiking Neural Networks for Abnormal Heart Sound Detection},
  author={...},
  journal={...},
  year={2026}
}
```

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Troubleshooting

### CUDA out of memory

- Reduce `batch_size` or `hidden_channels`
- Reduce `time_steps` if possible
- Set `device: 'cpu'`

### NaN loss

- Reduce learning rate
- Check input data range (normalize if needed)
- Enable gradient clipping

### Poor convergence

- Increase `local_epochs`
- Tune `adapter_alpha` (0.3-0.7)
- Increase dataset size
- Adjust learning rate schedule

## References

The implementation builds upon:

- Spiking Neural Networks: Gerstner & Kistler (2002)
- Federated Learning: McMahan et al. (2017)
- Surrogate Gradients: Zenke & Vogels (2021)

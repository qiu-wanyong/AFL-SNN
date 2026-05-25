# AFL-SNN Project Structure Guide

## Directory Organization

```
AFL-SNN/
├── src/                          # Main source code
│   ├── __init__.py
│   ├── data/                     # Data loading & processing
│   │   ├── __init__.py
│   │   ├── dataset.py            # HeartSoundDataset - flexible dataset loader
│   │   └── augmentation.py       # AudioAugmentation - data augmentation utilities
│   ├── models/                   # Neural network models
│   │   ├── __init__.py
│   │   └── snn.py                # AFL_SNN - main model architecture
│   │       ├── SurrogateSpike    # Custom autograd function for spike gradients
│   │       ├── surrogate_spike() # Wrapper for spike function
│   │       ├── AdaptiveLIF       # Adaptive LIF neuron layer
│   │       └── AFL_SNN           # Complete model
│   ├── federated/                # Federated learning framework
│   │   ├── __init__.py
│   │   ├── client.py             # FedClient - local client training
│   │   ├── server.py             # FederatedServer - global aggregation
│   │   └── strategy.py           # AdaptiveFedAvg - aggregation algorithm
│   └── training/                 # Training & evaluation utilities
│       ├── __init__.py
│       ├── trainer.py            # FederatedTrainer - main training loop
│       ├── utils.py              # Utility functions (set_seed, accuracy)
│       ├── evaluate.py           # Model evaluation
│       ├── inference.py          # AFL_SNN_Predictor - inference wrapper
│       ├── config.py             # ConfigBuilder - config management
│       ├── visualize.py          # Visualization & monitoring tools
│       ├── export.py             # Model export (checkpoint, ONNX, JIT)
│       └── metrics.py            # Advanced metrics & batch prediction
├── scripts/                      # Executable scripts
│   ├── train.py                  # Standard training script
│   ├── train_advanced.py         # Advanced training with logging
│   ├── evaluate.py               # Model evaluation script
│   ├── inference.py              # Inference example
│   └── examples.py               # Comprehensive feature examples
├── configs/                      # Configuration files
│   └── default.yaml              # Default hyperparameters
├── tests/                        # Unit tests
│   └── test_project.py           # Basic functionality tests
├── requirements.txt              # Python dependencies
├── .gitignore
├── LICENSE                       # MIT License
└── README.md                     # Main documentation
```

## Module Descriptions

### `src/data/`
- **HeartSoundDataset**: Flexible dataset for both synthetic and real data
  - Synthetic generation for testing
  - File-backed loading (.npy, .pth formats)
  - Configurable time steps and features
  
- **AudioAugmentation**: Data augmentation techniques
  - Time shift
  - Gaussian noise injection
  - Time masking
  - Feature masking
  
- **AugmentationPipeline**: Chainable augmentations

### `src/models/`
- **SurrogateSpike**: Custom autograd function
  - Forward: Heaviside step
  - Backward: Smooth exponential surrogate
  
- **AdaptiveLIF**: Leaky Integrate-and-Fire neuron
  - Membrane potential dynamics
  - Adaptive threshold adjustment
  - Spike generation with surrogate gradients
  
- **AFL_SNN**: Complete neural network
  - 2-layer CNN backbone
  - Adaptive spiking layer
  - 2-layer MLP classifier

### `src/federated/`
- **FedClient**: Local client training
  - Data splitting (train/val)
  - Local SGD optimization
  - Model evaluation
  
- **FederatedServer**: Global model aggregation
  - State management
  - Aggregation coordination
  
- **AdaptiveFedAvg**: Aggregation strategy
  - Loss-based priority weighting
  - Size-based weighting
  - Adaptive combination (weight $\alpha$)

### `src/training/`
- **FederatedTrainer**: Main orchestrator
  - Multi-round training loop
  - Client initialization
  - Global evaluation
  - Model checkpointing
  
- **Utilities**:
  - `set_seed()`: Reproducibility
  - `accuracy()`: Classification metrics
  
- **Evaluation**: Model testing framework
- **Inference**: Batch prediction wrapper
- **Config**: YAML configuration handling
- **Visualization**: Model summaries, training tracking
- **Export**: Model saving/loading (checkpoint, ONNX, TorchScript)
- **Metrics**: Batch prediction, confusion matrix, rolling averages

## Key Concepts

### Spiking Neural Network (SNN)
The model simulates neuronal dynamics:
- Neurons integrate input over time
- Spikes occur when potential exceeds threshold
- Adaptive thresholds improve learning

### Federated Learning
Distributed training across multiple clients:
1. Server initializes global model
2. Each round:
   - Distribute model to clients
   - Clients train locally
   - Server aggregates updates
3. Repeat for N rounds

### Adaptive Aggregation
Client contribution weighted by:
- Performance (validation loss)
- Data volume (dataset size)
- Adaptive parameter (α) balances both

## Configuration Format

All hyperparameters in YAML:

```yaml
model:
  input_channels: 1
  time_steps: 32
  features: 40
  hidden_channels: 32
  num_classes: 2
  threshold: 1.0
  decay: 0.25
  adaptive_threshold: true

federated:
  rounds: 10
  clients: 5
  local_epochs: 5
  batch_size: 32
  lr: 0.001
  momentum: 0.9
  weight_decay: 1e-4
  adapter_alpha: 0.5

training:
  seed: 42
  validation_split: 0.2
  synthetic_samples_per_client: 256
```

## Common Workflows

### 1. Quick Testing
```bash
python scripts/train.py --config configs/default.yaml
```

### 2. Custom Configuration
Create config, run:
```bash
python scripts/train_advanced.py --config my_config.yaml
```

### 3. Model Evaluation
```bash
python scripts/evaluate.py --checkpoint model_checkpoint.pth
```

### 4. Batch Inference
Use `src.training.metrics.BatchPredictor` for predictions on DataLoaders

### 5. Model Export
```python
from src.training.export import ModelExporter
ModelExporter.save_checkpoint(model, optimizer, config, path)
ModelExporter.export_onnx(model, input_shape=(32, 40))
```

## Performance Considerations

- **Memory**: Reduce `hidden_channels` or batch size if OOM
- **Speed**: CNN backbone is bottleneck; optimize Conv layers
- **Convergence**: Tune `lr`, `local_epochs`, and `adapter_alpha`

## Extending the Framework

### Add New Augmentation
```python
# In src/data/augmentation.py
@staticmethod
def custom_aug(x: torch.Tensor) -> torch.Tensor:
    # Your augmentation logic
    return x
```

### Add New Aggregation Strategy
```python
# In src/federated/strategy.py
class CustomAggregate:
    def aggregate(self, global_state, client_states, ...):
        # Your aggregation logic
        return aggregated_state
```

### Custom Loss Function
```python
# In training loop
criterion = torch.nn.focal_loss_or_custom()
```

## Testing

All components tested, incl.:
- Model forward pass
- Data dataset loading
- Client training/evaluation
- Server aggregation
- End-to-end federated learning
- Inference pipeline

Run tests:
```bash
python tests/test_project.py
```

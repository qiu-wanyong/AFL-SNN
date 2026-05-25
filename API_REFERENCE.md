# AFL-SNN API Reference

## Core Models

### `AFL_SNN` - Main Model
```python
from src.models.snn import AFL_SNN

model = AFL_SNN(
    input_channels: int = 1,        # Number of input channels
    time_steps: int = 32,           # Temporal dimension
    features: int = 40,             # Feature dimension
    hidden_channels: int = 32,      # Intermediate channel count
    num_classes: int = 2,           # Output classes
    threshold: float = 1.0,         # LIF firing threshold
    decay: float = 0.25,            # Membrane decay rate
    adaptive_threshold: bool = True # Enable adaptive thresholds
)

# Forward pass
logits = model(x)  # x: [batch, time_steps, features] -> [batch, num_classes]
```

### `AdaptiveLIF` - Spiking Layer
```python
from src.models.snn import AdaptiveLIF

layer = AdaptiveLIF(
    hidden_size: int,           # Number of neurons
    threshold: float = 1.0,     # Initial threshold
    decay: float = 0.25,        # Decay rate
    adaptive: bool = True,      # Enable adaptation
    alpha: float = 0.1          # Adaptation strength
)

spikes = layer(x)  # x: [B, T, C] -> [B, T, C] spikes
```

## Data Loading

### `HeartSoundDataset`
```python
from src.data.dataset import HeartSoundDataset

# Synthetic data
dataset = HeartSoundDataset(
    num_samples: int = 256,
    time_steps: int = 32,
    features: int = 40,
    synthetic: bool = True,
    seed: int = 0
)

# Real data files
dataset = HeartSoundDataset(
    data_paths: List[str] = [...],  # Paths to .npy/.pth files
    labels: List[int] = [...],      # Class labels
    time_steps: int = 32,
    features: int = 40,
    synthetic: bool = False
)

x, y = dataset[idx]  # x: [T, F], y: int
```

## Data Augmentation

### `AudioAugmentation` - Static Methods
```python
from src.data.augmentation import AudioAugmentation

x_shifted = AudioAugmentation.time_shift(x, shift_range=2)
x_noisy = AudioAugmentation.gaussian_noise(x, std=0.01)
x_masked_t = AudioAugmentation.time_mask(x, mask_width=3)
x_masked_f = AudioAugmentation.feature_mask(x, mask_width=2)
```

### `AugmentationPipeline` - Chained Augmentations
```python
from src.data.augmentation import AugmentationPipeline

pipeline = AugmentationPipeline(
    augmentations: List[Callable] = [...],
    p: float = 0.5  # Apply probability
)

x_aug = pipeline(x)
```

## Federated Learning

### `FedClient` - Local Training
```python
from src.federated.client import FedClient

client = FedClient(
    client_id: int,
    dataset,                  # Dataset instance
    model_factory: Callable,  # Function returning model
    device: torch.device,
    config: dict              # Configuration
)

# Training
stats = client.train()  # -> {'train_loss': float, 'train_acc': float}

# Evaluation
loss, acc = client.evaluate(split='val')  # -> (float, float)

# Update global weights
client.set_global_weights(state_dict)

# Get local weights
local_state = client.get_state()
n_samples = client.get_sample_count()
```

### `FederatedServer` - Aggregation
```python
from src.federated.server import FederatedServer

server = FederatedServer(
    global_model: nn.Module,
    config: dict,
    strategy: AdaptiveFedAvg = None
)

# Get current weights
state = server.get_global_state()

# Aggregate client updates
server.aggregate(
    client_states: List[dict],
    client_losses: List[float],
    client_sizes: List[int]
)
```

### `FederatedTrainer` - Main Loop
```python
from src.training.trainer import FederatedTrainer

trainer = FederatedTrainer(
    config: dict,          # Configuration dict
    device: torch.device
)

# Train
trainer.fit(client_datasets: List)

# Save
from pathlib import Path
trainer.save_global_model(Path('model.pth'))
```

## Training Utilities

### Configuration Management
```python
from src.training.config import ConfigBuilder

# Load YAML config
config = ConfigBuilder.load_config('configs/default.yaml')

# Save config
ConfigBuilder.save_config(config, 'my_config.yaml')

# Merge configs
merged = ConfigBuilder.merge_configs(base_config, override_config)

# Default config
default = ConfigBuilder.create_default_config()
```

### Utilities
```python
from src.training.utils import set_seed, accuracy

set_seed(42)  # Reproducibility
acc = accuracy(logits, targets)  # Classification accuracy
```

## Inference

### `AFL_SNN_Predictor` - Inference Wrapper
```python
from src.training.inference import AFL_SNN_Predictor

predictor = AFL_SNN_Predictor(
    model: nn.Module,
    device: torch.device = 'cpu',
    checkpoint_path: Optional[Path] = None
)

# Predictions
logits = predictor.predict(x)              # [B, C]
probs = predictor.predict_proba(x)        # [B, C] (softmax)
classes = predictor.predict_class(x)      # [B] (argmax)

# Load new checkpoint
predictor.load_checkpoint(Path('model.pth'))
```

## Evaluation

### Model Evaluation
```python
from src.training.evaluate import evaluate_model
import torch.nn as nn

avg_loss, accuracy = evaluate_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    criterion: nn.Module = None
)
```

### Batch Prediction
```python
from src.training.metrics import BatchPredictor

predictor = BatchPredictor(model, device='cpu')

# Full dataloader
logits, probs, preds, targets = predictor.predict_on_dataloader(loader)

# Single batch
result = predictor.predict_batch(x)
# result: {'logits': T, 'probabilities': T, 'predictions': T}
```

### Confusion Matrix
```python
from src.training.metrics import ConfusionMatrixTracker

tracker = ConfusionMatrixTracker(num_classes=2)
tracker.update(predictions, targets)

matrix = tracker.get_matrix()          # [N, N]
metrics = tracker.get_metrics()        # Dict with precision, recall, f1
tracker.reset()                        # Clear matrix
```

### Rolling Average
```python
from src.training.metrics import RollingAverageTracker

tracker = RollingAverageTracker(alpha=0.1)
tracker.update(value)
avg_value = tracker.get()
tracker.reset()
```

## Visualization

### Model Information
```python
from src.training.visualize import ModelVisualizer

params = ModelVisualizer.count_parameters(model)
# {'total': int, 'trainable': int, 'non_trainable': int}

layers = ModelVisualizer.get_layer_info(model)
# [{'name': str, 'type': str, 'params': int}, ...]

ModelVisualizer.print_model_summary(model)
```

### Training Tracking
```python
from src.training.visualize import TrainingVisualizer

viz = TrainingVisualizer()

# Log per-client metrics
viz.log_client_round(
    round_num: int,
    client_id: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float
)

# Log global metrics
viz.log_global_round(
    round_num: int,
    global_val_loss: float,
    global_val_acc: float
)

# Get history
history = viz.get_history()
viz.summary()  # Print summary
```

## Export

### Model Checkpoints
```python
from src.training.export import ModelExporter

# Save checkpoint
ModelExporter.save_checkpoint(
    model, 
    optimizer,
    config,
    Path('checkpoint.pth'),
    epoch=10
)

# Load checkpoint
model, info = ModelExporter.load_checkpoint(model, Path('checkpoint.pth'))
# info: {'epoch': int, 'config': dict}
```

### ONNX Export
```python
# Export to ONNX
ModelExporter.export_onnx(
    model,
    input_shape=(32, 40),
    path=Path('model.onnx')
)
```

### TorchScript Export
```python
# Export as TorchScript
path = ModelExporter.export_jit(model, Path('model.pt'))
```

## Distributed Training (Stubs)
```python
from src.training.export import DistributedTrainingHelper

is_dist = DistributedTrainingHelper.is_distributed()
rank = DistributedTrainingHelper.get_rank()
world_size = DistributedTrainingHelper.get_world_size()
should_log = DistributedTrainingHelper.should_log()
```

## Example Workflows

### Complete Training Pipeline
```python
import torch
from src.training.trainer import FederatedTrainer
from src.data.dataset import HeartSoundDataset
from src.training.utils import set_seed

set_seed(42)
config = {'federated': {...}, 'model': {...}, 'training': {...}}

datasets = [HeartSoundDataset(...) for _ in range(3)]
trainer = FederatedTrainer(config, device=torch.device('cuda'))
trainer.fit(datasets)
trainer.save_global_model('final_model.pth')
```

### Batch Inference
```python
from torch.utils.data import DataLoader
from src.training.metrics import BatchPredictor

model = AFL_SNN(...)
loader = DataLoader(test_dataset, batch_size=32)

predictor = BatchPredictor(model)
logits, probs, preds, targets = predictor.predict_on_dataloader(loader)

accuracy = (preds == targets).mean()
```

### Custom Aggregation
```python
from src.federated.strategy import AdaptiveFedAvg

strategy = AdaptiveFedAvg(alpha=0.3)  # More size-based
aggregated = strategy.aggregate(
    global_state,
    client_states,
    client_losses,
    client_sizes
)
```

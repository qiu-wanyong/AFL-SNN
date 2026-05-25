import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.audio import AudioPreprocessor


class HeartSoundDataset(Dataset):
    """Synthetic or file-backed heart sound dataset for AFL-SNN training."""

    def __init__(
        self,
        data_paths: Optional[List[str]] = None,
        labels: Optional[List[int]] = None,
        num_samples: int = 256,
        time_steps: int = 32,
        features: int = 40,
        synthetic: bool = True,
        seed: int = 0,
        precompute: bool = False,
    ):
        self.synthetic = synthetic
        self.num_samples = num_samples
        self.time_steps = time_steps
        self.features = features
        self.data_paths = data_paths or []
        self._rng = np.random.RandomState(seed)
        self.audio_preprocessor = AudioPreprocessor(n_mfcc=features) if not synthetic else None
        self._feature_cache = {}
        self.precompute_features = False

        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)
            self.num_samples = len(labels)
        else:
            self.labels = torch.randint(0, 2, (self.num_samples,), dtype=torch.long)

        if self.synthetic and len(self.data_paths) > 0:
            self.synthetic = False

        if precompute and not self.synthetic:
            self.precompute_features = True
            self._precompute_all_features()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        label = int(self.labels[idx])
        if self.synthetic or idx >= len(self.data_paths):
            features = self._rng.normal(loc=0.0, scale=1.0, size=(self.time_steps, self.features))
            x = torch.tensor(features, dtype=torch.float32)
        else:
            path = self.data_paths[idx]
            x = self._load_feature(path)
        return x, label

    def _load_feature(self, path: str) -> torch.Tensor:
        path_obj = Path(path)
        
        # Check cache first
        if str(path_obj) in self._feature_cache:
            return torch.tensor(self._feature_cache[str(path_obj)], dtype=torch.float32)
        
        if not path_obj.exists():
            raise FileNotFoundError(f'Feature file not found: {path}')

        # Handle audio files
        if path_obj.suffix in {'.wav', '.mp3', '.flac'}:
            if self.audio_preprocessor is None:
                self.audio_preprocessor = AudioPreprocessor(n_mfcc=self.features)
            x_np = self.audio_preprocessor.extract_and_pad(str(path_obj), self.time_steps)
            self._feature_cache[str(path_obj)] = x_np
            return torch.tensor(x_np, dtype=torch.float32)
        
        # Handle numpy files
        elif path_obj.suffix in {'.npy', '.npz'}:
            data = np.load(path_obj)
            if isinstance(data, np.lib.npyio.NpzFile):
                data = data[list(data.files)[0]]
            x = torch.tensor(data, dtype=torch.float32)
        
        # Handle PyTorch files
        elif path_obj.suffix in {'.pt', '.pth'}:
            x = torch.load(path_obj)
            if not torch.is_tensor(x):
                x = torch.tensor(x, dtype=torch.float32)
        else:
            raise ValueError('Unsupported feature file type: ' + path_obj.suffix)

        if x.dim() == 2:
            if x.shape[0] != self.time_steps or x.shape[1] != self.features:
                # Transpose if needed
                if x.shape[1] == self.time_steps and x.shape[0] == self.features:
                    x = x.T
                else:
                    x = x.reshape(self.time_steps, self.features)
        else:
            x = x.view(self.time_steps, self.features)

        return x

    def _precompute_all_features(self):
        if not self.data_paths:
            return
        for path in self.data_paths:
            self._load_feature(path)

"""Real dataset loader for heart sound data."""

import csv
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import json


class RealHeartSoundDatasetBuilder:
    """Build datasets from real WAV files."""
    
    def __init__(self, dataset_root: str = "datasets"):
        """
        Initialize dataset builder.
        
        Args:
            dataset_root: Root directory containing training-a, training-b, etc.
        """
        self.dataset_root = Path(dataset_root)
        self.dataset_folders = sorted([
            d for d in self.dataset_root.iterdir() 
            if d.is_dir() and d.name.startswith('training-')
        ])
    
    def get_dataset_info(self) -> Dict:
        """Get information about available datasets."""
        info = {}
        for folder in self.dataset_folders:
            wav_files = list(folder.glob('*.wav'))
            info[folder.name] = {
                'path': str(folder),
                'num_samples': len(wav_files),
            }
        return info
    
    def build_federated_datasets(
        self,
        test_split: float = 0.2,
    ) -> Tuple[List[Tuple[List[str], List[int]]], Tuple[List[str], List[int]]]:
        """
        Build federated datasets where each training-x folder is a client.
        
        Args:
            test_split: Fraction to use for testing (same for all clients)
        
        Returns:
            Tuple of (client_datasets, test_dataset)
            where each element is (file_paths, labels)
        """
        client_datasets = []
        test_paths = []
        test_labels = []
        
        for dataset_idx, folder in enumerate(self.dataset_folders):
            wav_files = sorted(folder.glob('*.wav'))
            
            if not wav_files:
                continue
            
            file_paths = [str(f) for f in wav_files]
            labels = self._load_or_infer_labels(folder, len(file_paths))
            
            # Split into train/test
            split_idx = int(len(file_paths) * (1 - test_split))
            
            client_train_paths = file_paths[:split_idx]
            client_train_labels = labels[:split_idx]
            
            client_test_paths = file_paths[split_idx:]
            client_test_labels = labels[split_idx:]
            
            client_datasets.append((client_train_paths, client_train_labels))
            
            test_paths.extend(client_test_paths)
            test_labels.extend(client_test_labels)
        
        return client_datasets, (test_paths, test_labels)
    
    def build_centralized_dataset(
        self,
        train_split: float = 0.6,
        val_split: float = 0.2,
    ) -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
        """
        Build centralized datasets (train, val, test) from all data.
        
        Args:
            train_split: Fraction for training
            val_split: Fraction for validation (rest goes to test)
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        all_paths = []
        all_labels = []
        
        for folder in self.dataset_folders:
            wav_files = sorted(folder.glob('*.wav'))
            file_paths = [str(f) for f in wav_files]
            labels = self._load_or_infer_labels(folder, len(file_paths))
            
            all_paths.extend(file_paths)
            all_labels.extend(labels)
        
        # Shuffle
        rng = np.random.RandomState(42)
        indices = np.arange(len(all_paths))
        rng.shuffle(indices)
        
        all_paths = [all_paths[i] for i in indices]
        all_labels = [all_labels[i] for i in indices]
        
        # Split
        total = len(all_paths)
        train_idx = int(total * train_split)
        val_idx = train_idx + int(total * val_split)
        
        train_data = (all_paths[:train_idx], all_labels[:train_idx])
        val_data = (all_paths[train_idx:val_idx], all_labels[train_idx:val_idx])
        test_data = (all_paths[val_idx:], all_labels[val_idx:])
        
        return train_data, val_data, test_data
    
    def get_class_distribution(self) -> Dict:
        """Get class distribution in datasets."""
        distribution = {}
        
        for folder in self.dataset_folders:
            wav_files = list(folder.glob('*.wav'))
            labels = self._load_or_infer_labels(folder, len(wav_files))
            counts = {0: 0, 1: 0}
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
            
            distribution[folder.name] = {
                'count': len(wav_files),
                'labels': counts,
            }
        
        return distribution
    
    def save_dataset_info(self, output_path: str = "dataset_info.json"):
        """Save dataset information to JSON."""
        info = {
            'datasets': self.get_dataset_info(),
            'class_distribution': self.get_class_distribution(),
            'total_samples': sum(d['count'] for d in self.get_class_distribution().values()),
        }
        
        with open(output_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        return info

    def _load_or_infer_labels(self, folder: Path, count: int) -> List[int]:
        """Load labels from CSV if available, otherwise infer by dataset name."""
        label_path = self._label_csv_for_folder(folder)
        if label_path and label_path.exists():
            labels = self._load_labels_from_csv(label_path)
            if len(labels) == count:
                return labels
            return self._infer_labels_by_folder(folder, count)
        return self._infer_labels_by_folder(folder, count)

    def _label_csv_for_folder(self, folder: Path) -> Optional[Path]:
        dataset_letter = folder.name.split('-')[-1]
        label_file = f'label_{dataset_letter}.csv'
        return self.dataset_root / label_file

    def _load_labels_from_csv(self, path: Path) -> List[int]:
        labels = []
        with open(path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                labels.append(int(row.get('y', row.get('label', 0))))
        return labels

    def _infer_labels_by_folder(self, folder: Path, count: int) -> List[int]:
        class_label = 0 if folder.name in ['training-a', 'training-b'] else 1
        return [class_label] * count

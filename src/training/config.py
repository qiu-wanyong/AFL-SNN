"""Hyperparameter utilities for AFL-SNN."""

from typing import Dict, Any
import yaml


class ConfigBuilder:
    """Helper for building configurations."""
    
    @staticmethod
    def create_default_config() -> Dict[str, Any]:
        """Create default configuration."""
        return {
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
                'rounds': 10,
                'clients': 5,
                'local_epochs': 5,
                'batch_size': 32,
                'lr': 0.001,
                'momentum': 0.9,
                'weight_decay': 1e-4,
                'adapter_alpha': 0.5,
                'client_selection': 'all',
            },
            'training': {
                'seed': 42,
                'validation_split': 0.2,
                'synthetic_clients': False,
                'synthetic_samples_per_client': 256,
                'save_model_path': 'model_checkpoint.pth',
            }
        }
    
    @staticmethod
    def load_config(path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def save_config(config: Dict[str, Any], path: str):
        """Save configuration to YAML file."""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)
    
    @staticmethod
    def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge override config into base config."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = ConfigBuilder.merge_configs(result[key], value)
            else:
                result[key] = value
        return result

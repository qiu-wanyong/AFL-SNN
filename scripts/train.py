import argparse
import yaml
from pathlib import Path
import torch

from src.training.trainer import FederatedTrainer
from src.training.utils import set_seed
from src.data.dataset import HeartSoundDataset


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_synthetic_clients(cfg):
    clients = []
    num_clients = cfg['federated']['clients']
    samples = cfg['training']['synthetic_samples_per_client']
    for client_id in range(num_clients):
        dataset = HeartSoundDataset(
            num_samples=samples,
            time_steps=cfg['model']['time_steps'],
            features=cfg['model']['features'],
            synthetic=True,
        )
        clients.append(dataset)
    return clients


def main():
    parser = argparse.ArgumentParser(description='Train AFL-SNN federated model')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg['training']['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    client_datasets = build_synthetic_clients(cfg)
    trainer = FederatedTrainer(config=cfg, device=device)
    trainer.fit(client_datasets)
    trainer.save_global_model(Path(cfg['training']['save_model_path']))

    print('Training complete. Global model saved to', cfg['training']['save_model_path'])


if __name__ == '__main__':
    main()

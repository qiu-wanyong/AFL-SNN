from pathlib import Path
from typing import List

import torch
import torch.nn as nn

from src.federated.client import FedClient
from src.federated.server import FederatedServer
from src.models.snn import AFL_SNN


class FederatedTrainer:
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.global_model = self._build_global_model()
        self.server = FederatedServer(self.global_model, config)

    def _build_global_model(self) -> nn.Module:
        return AFL_SNN(
            input_channels=self.config['model']['input_channels'],
            time_steps=self.config['model']['time_steps'],
            features=self.config['model']['features'],
            hidden_channels=self.config['model']['hidden_channels'],
            num_classes=self.config['model']['num_classes'],
            threshold=self.config['model']['threshold'],
            decay=self.config['model']['decay'],
            adaptive_threshold=self.config['model']['adaptive_threshold'],
        ).to(self.device)

    def _build_client(self, client_id: int, dataset):
        return FedClient(
            client_id=client_id,
            dataset=dataset,
            model_factory=self._build_global_model,
            device=self.device,
            config=self.config,
        )

    def fit(self, client_datasets: List):
        clients = [self._build_client(i, dataset) for i, dataset in enumerate(client_datasets)]

        for rnd in range(1, self.config['federated']['rounds'] + 1):
            print(f"=== Federated round {rnd}/{self.config['federated']['rounds']} ===")
            client_states = []
            client_losses = []
            client_sizes = []

            global_state = self.server.get_global_state()
            for client in clients:
                client.set_global_weights(global_state)
                train_stats = client.train()
                val_loss, val_acc = client.evaluate(split='val')
                print(
                    f'Client {client.client_id}: train_loss={train_stats["train_loss"]:.4f}, '
                    f'train_acc={train_stats["train_acc"]:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}'
                )
                client_states.append(client.get_state())
                client_losses.append(val_loss)
                client_sizes.append(client.get_sample_count())

            self.server.aggregate(client_states, client_losses, client_sizes)
            global_val = self.evaluate_global(clients)
            print(
                f'Global model after round {rnd}: avg_val_loss={global_val[0]:.4f}, '
                f'avg_val_acc={global_val[1]:.4f}\n'
            )

    def evaluate_global(self, clients: List[FedClient]) -> tuple:
        total_loss = 0.0
        total_acc = 0.0
        total_samples = 0
        criterion = nn.CrossEntropyLoss()
        self.global_model.eval()
        with torch.no_grad():
            for client in clients:
                for x, y in client.val_loader:
                    x = x.to(self.device)
                    y = y.to(self.device)
                    logits = self.global_model(x)
                    loss = criterion(logits, y)
                    total_loss += loss.item() * x.size(0)
                    total_acc += float((logits.argmax(dim=1) == y).float().sum().item())
                    total_samples += x.size(0)
        if total_samples == 0:
            return 0.0, 0.0
        return total_loss / total_samples, total_acc / total_samples

    def save_global_model(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.global_model.state_dict(), path)

from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.training.utils import accuracy


class FedClient:
    def __init__(
        self,
        client_id: int,
        dataset,
        model_factory,
        device: torch.device,
        config: dict,
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.model_factory = model_factory
        self.device = device
        self.config = config
        self._build_data()
        self._build_model()

    def _build_data(self):
        total = len(self.dataset)
        val_size = int(total * self.config['training']['validation_split'])
        train_size = total - val_size
        self.train_dataset, self.val_dataset = random_split(self.dataset, [train_size, val_size])
        batch_size = int(self.config['federated']['batch_size'])
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )

    def _build_model(self):
        self.model = self.model_factory().to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(self.config['federated']['lr']),
            momentum=float(self.config['federated']['momentum']),
            weight_decay=float(self.config['federated']['weight_decay']),
        )

    def set_global_weights(self, state_dict):
        self.model.load_state_dict(state_dict)

    def train(self) -> dict:
        self.model.train()
        for epoch in range(self.config['federated']['local_epochs']):
            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                self.optimizer.step()
        return {'train_loss': float(loss.detach().cpu()), 'train_acc': self.evaluate(split='train')[1]}

    def evaluate(self, split: str = 'val') -> tuple:
        dataset = self.val_loader if split == 'val' else self.train_loader
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        count = 0
        with torch.no_grad():
            for x, y in dataset:
                x = x.to(self.device)
                y = y.to(self.device)
                logits = self.model(x)
                loss = self.criterion(logits, y)
                total_loss += loss.item() * x.size(0)
                total_acc += accuracy(logits, y) * x.size(0)
                count += x.size(0)
        if count == 0:
            return 0.0, 0.0
        return total_loss / count, total_acc / count

    def get_state(self):
        return self.model.state_dict()

    def get_sample_count(self) -> int:
        return len(self.train_dataset)
